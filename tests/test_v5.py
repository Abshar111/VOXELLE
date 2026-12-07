"""Run with: pytest -v test_v5.py   (popups, sensitivity, flash, movement test, LLM path, never-blank HRV)"""
import json, os, tempfile, time
os.environ["AURALOOP_DB"] = os.path.join(tempfile.mkdtemp(), "t5.db")
os.environ["HUB_VOICE"] = "0"
for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ.pop(k, None)
from fastapi.testclient import TestClient
import core as C
import llm as LLM
import server

PROFILE = {"name": "Demo", "age": "22", "sex": "Female", "activity": "moderate",
           "answers": [{"q": "", "a": "Music"}, {"q": "", "a": "My dog"}, {"q": "", "a": ""}, {"q": "", "a": ""}, {"q": "", "a": ""}]}


def feed(c, values, gap=0.0):
    for v in values:
        c.post("/api/bpm", json={"bpm": v})
        if gap:
            time.sleep(gap)


def test_popup_flow_sensitivity_flash_and_relief():
    with TestClient(server.app) as c:
        c.post("/api/sim", json={"mode": "off"})
        c.post("/api/profile", json=PROFILE)
        g = C.ENG["general"]
        feed(c, [74, 75, 73, 74, 75, 74, 73, 74, 75, 74, 74])    # warm-up: 10 readings, learning only
        mu = g.mu
        th = g.thresholds()
        assert abs(th["high"] - mu - 10) < 1e-6                              # spike at baseline + 10
        assert th["low"] == max(50, mu - max(C.DROP_DELTA, 2 * th["spread"]))  # drop 15 below baseline, never under 50
        feed(c, [round(mu + 11)])
        assert g.phase == "monitoring"                                       # 1 reading is not enough
        feed(c, [round(mu + 11)])
        assert g.phase == "checkin" and g.episode["kind"] == "spike"          # popup 1 after 2 readings
        assert not g.critical                                                # +11 is below the 90 flash line
        feed(c, [95])
        assert not g.critical                                                # 95 no longer flashes
        feed(c, [101])
        assert g.critical and g.crit_kind == "high"                          # red flash at >= 100
        c.post("/api/say", json={"text": "I'm stressed about my exam", "engine": "general"})
        assert g.phase == "suggest" and len(g.sugg) == 3                     # popup 2 with 3 options
        n0 = len(g.agent.exercises)
        c.post("/api/relief", json={"text": "watching cricket highlights", "engine": "general"})
        assert len(g.agent.exercises) == n0 + 1 and g.phase == "running"     # new personal option, started
        new = g.session["ex"]
        assert any(x["name"] == new for x in g.plan["custom"])               # persisted in the plan
        assert "watching cricket highlights" in g.memory.likes
        feed(c, [80, 78, 76])
        c.post("/api/finish", json={"felt": 8, "engine": "general"})
        assert g.agent.log[-1]["exercise"] == new
        snap = C.snapshot()
        assert snap["general"]["toasts"] or g.phase in ("suggest", "monitoring")
        c.post("/api/dismiss", json={"engine": "general"})
        assert g.phase == "monitoring"
        g.last_alert = 0
        g.memory.snooze_until = 0
        feed(c, [round(g.mu - 12), round(g.mu - 12)])
        assert g.phase == "monitoring"                                       # -12 is no longer a drop
        feed(c, [49, 49])
        assert g.phase == "checkin" and g.episode["kind"] == "drop"           # drop popup at <= 50
        assert g.critical and g.crit_kind == "low"                           # and the low flash
        rows = C.convergence_rows(g)
        assert rows[0][2] == "P(stress)" and len(rows) >= 3


def test_hrv_values_never_blank_with_sparse_readings():
    with TestClient(server.app) as c:
        c.post("/api/sim", json={"mode": "off"})
        c.post("/api/profile", json=PROFILE)
        C.STREAM["pts"].clear()
        feed(c, [72])
        m = C.snapshot()["m"]
        for k in ("rmssd", "sdnn", "si", "lf", "hf", "vlf", "lfhf", "sampen", "rsa", "sd1", "sd2", "slope", "accel"):
            assert m.get(k) is not None, k
        assert "rmssd" in m["est"] and "lf" in m["est"]                       # labelled as estimates
        s = C.snapshot()
        assert s["spec"]["ready"] and s["spec_est"] and len(s["poin"]) >= 10


def test_movement_test_moves_on_by_time_and_personalises():
    stages = list(C.TRAIN_STAGES)
    C.TRAIN_STAGES[:] = [(n, i, 3) for n, i, _ in stages]                    # 3 s per stage for the test
    try:
        with TestClient(server.app) as c:
            c.post("/api/sim", json={"mode": "off"})
            c.post("/api/profile", json=PROFILE)
            g = C.ENG["general"]
            c.post("/api/training/start", json={"minutes": 1})
            seen = []
            for target in (70, 95, 125, 80):                                 # rest, walk, run, recover
                t_end = time.time() + 3.05
                while time.time() < t_end:
                    feed(c, [target])
                    seen.append(g.training_stage_name())
                    time.sleep(0.25)
            assert {"rest", "walk", "run", "recover"} <= set(seen)          # it never got stuck on "stay still"
            assert g.training["protocol_done"] and g.fitness
            assert g.fitness["walk_delta"] > 10 and g.fitness["run_delta"] > 30
            assert g.memory.walk_amp > 10 and g.memory.ex_tau
            assert not g.critical                                            # no flash during the run stage
            c.post("/api/training/stop", json={})
    finally:
        C.TRAIN_STAGES[:] = stages


def test_llm_understands_any_wording(monkeypatch):
    fake = {"scores": {"stress": 2, "caffeine": 9, "sleep_debt": 6, "dehydration": 1},
            "facts": [{"type": "caffeine", "mg": 160, "minutes_ago": 10}, {"type": "sleep", "hours": 4}],
            "denied_causes": ["stress"], "is_physical_activity": False, "dislikes": ["music"],
            "relief_idea": None, "relief_option": None, "emergency": False,
            "summary": "Had a Monster after a short night", "reply": "Thanks, that helps me understand."}
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(LLM, "complete", lambda system, user, max_tokens=600: json.dumps(fake))
    with TestClient(server.app) as c:
        c.post("/api/sim", json={"mode": "off"})
        c.post("/api/profile", json=PROFILE)
        g = C.ENG["general"]
        feed(c, [74] * 11)
        feed(c, [round(g.mu + 15)] * 2)
        assert g.phase == "checkin"
        c.post("/api/say", json={"text": "downed a monster after pulling an all nighter", "engine": "general"})
        cafs = [e for e in g.memory.events if e["type"] == "caffeine"]
        assert cafs and cafs[-1]["mg"] == 160                               # no keyword rule knows "monster"
        assert g.memory.sleep_hours == 4 and "stress" in g.memory.denied and "music" in g.memory.blocked
        assert g.agent.top()[0] == "caffeine"
        assert g.msgs[-1]["text"].startswith("Thanks, that helps me understand.")
        assert "music" not in [x["id"] for x in g.sugg]


def test_llm_output_is_validated():
    out = LLM.validate({"scores": {"stress": 99, "caffeine": "x"}, "facts": [{"type": "rm -rf"}, {"type": "caffeine", "mg": 5000}],
                        "denied_causes": ["aliens"], "dislikes": ["nope"], "relief_option": "hack", "reply": "x" * 999},
                       option_ids=["music"])
    assert out["scores"]["stress"] == 10 and out["scores"]["caffeine"] == 1
    assert out["facts"] == [{"type": "caffeine", "minutes_ago": 0, "mg": 1000}]
    assert out["denied_causes"] == [] and out["dislikes"] == [] and out["relief_option"] is None
    assert len(out["reply"]) <= 220


def test_free_providers_and_model_discovery(monkeypatch):
    import io, urllib.error
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY",
              "LLM_PROVIDER", "GEMINI_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(k, raising=False)
    LLM._MODEL.clear()
    assert LLM.provider() is None
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setenv("OPENAI_API_KEY", "o")
    assert LLM.provider() == "gemini"                       # free providers are preferred
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    assert LLM.provider() == "openai"
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    calls = []

    def fake_post(url, body, headers):
        calls.append((url, body["model"], "response_format" in body))
        if body["model"] == "gemini-flash-latest":            # pretend the default name is gone
            raise urllib.error.HTTPError(url, 404, "nf", {}, io.BytesIO(b'{"error":"model not found"}'))
        if "response_format" in body:                          # pretend JSON mode is unsupported
            raise urllib.error.HTTPError(url, 400, "bad", {}, io.BytesIO(b'{"error":"response_format unsupported"}'))
        return {"choices": [{"message": {"content": '{"scores":{"stress":7}}'}}]}

    monkeypatch.setattr(LLM, "_post", fake_post)
    monkeypatch.setattr(LLM, "_get", lambda url, headers: {"data": [{"id": "models/text-embedding-004"},
                                                                     {"id": "models/gemini-9.1-flash"},
                                                                     {"id": "models/gemini-9.1-pro"}]})
    out = LLM.complete("sys", "user")
    assert "stress" in out
    assert calls[0][0] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert calls[-1][1] == "gemini-9.1-flash" and calls[-1][2] is False   # discovered model, plain-text retry
    assert LLM.status()["free"] is True and LLM.status()["model"] == "gemini-9.1-flash"
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert LLM.provider() == "ollama" and LLM.PRESETS["ollama"][0] == "http://localhost:11434/v1"


def test_reward_follows_how_the_person_felt():
    import auraloop as A
    worse = A.reward("activating", 0.95, 2)        # heart rate recovered well, but felt 2/10
    better = A.reward("calming", -0.03, 9)         # heart rate rose a little, but felt 9/10
    assert worse <= 0.45 < 0.5 < 0.55 <= better      # loss vs win for Thompson sampling
    assert A.reward_parts("calming", 0.10, 5)["rule"].startswith("felt 5-6")


def test_no_exertion_offered_for_a_spike():
    with TestClient(server.app) as c:
        c.post("/api/sim", json={"mode": "off"})
        c.post("/api/profile", json=PROFILE)
        g = C.ENG["general"]
        feed(c, [74] * 11)
        for _ in range(5):
            g.last_alert = 0
            feed(c, [74] * 4)
            feed(c, [round(g.mu + 15)] * 2)
            assert g.phase == "checkin"
            c.post("/api/say", json={"text": "I'm stressed", "engine": "general"})
            assert all(g.agent.exercises[x["id"]]["type"] != "activating" for x in g.sugg)
            c.post("/api/dismiss", json={"engine": "general", "reason": "later"})
            g.memory.snooze_until = 0
