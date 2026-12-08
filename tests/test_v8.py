"""v8: demo scenarios end by themselves; test/demo readings don't move the learned baseline once a band is used."""
import time, json
import core as C
import features as F


def _engine():
    C.reset_all() if hasattr(C, "reset_all") else None
    return C.active()


def test_auto_calm_constants():
    assert "veryhigh" in C.SIM_AUTO_CALM and C.SIM_AUTO_SECS > 0


def test_phone_reading_ends_demo_scenario():
    C.STREAM["sim"] = "veryhigh"
    C.ingest(75, source="phone")
    assert C.STREAM["sim"] == "calm"
    assert C.STREAM["learn"] is True


def test_test_and_demo_readings_flagged_not_learned():
    C.ingest(150, source="test")
    assert C.STREAM["learn"] is False
    C.STREAM["ext_ever"] = True
    C.ingest(110, source="demo")
    assert C.STREAM["learn"] is False
    C.ingest(76, source="phone")
    assert C.STREAM["learn"] is True


def test_baseline_unmoved_by_test_readings():
    from fastapi.testclient import TestClient
    import server
    from tests.test_v7 import PROFILE
    with TestClient(server.app) as c:
        c.post("/api/reset", json={})
        c.post("/api/profile", json=PROFILE)
    e = C.active()
    assert e.ready
    mu0 = e.mu
    for _ in range(5):
        C.ingest(160, source="test")
    assert abs(e.mu - mu0) < 1e-9


# ---------------------------------------------------------------- v8 (two dashboards, privacy, companion)
import os
import pytest
from fastapi.testclient import TestClient
import server
import llm as LLM
import assistant as AS
from tests.test_v7 import PROFILE


def _ready(c):
    c.post("/api/reset", json={"engine": "general"})
    c.post("/api/profile", json=PROFILE)
    g = C.ENG["general"]
    g.last_alert, g.memory.snooze_until = 0, 0
    return g


def _feed(c, vals):
    for v in vals:
        c.post("/api/bpm", json={"bpm": v})


def test_tests_never_touch_the_real_app_folder():
    assert os.path.abspath(C.DATA) != os.path.abspath(C.HERE)


def test_profile_setup_is_instant_and_never_calls_the_llm(monkeypatch):
    monkeypatch.setattr(C, "plan_llm", lambda: (_ for _ in ()).throw(AssertionError("LLM called during setup")))
    with TestClient(server.app) as c:
        t0 = time.time()
        g = _ready(c)
        assert g.ready and g.name() == "Riya" and time.time() - t0 < 2


@pytest.mark.parametrize("text", ["i feel like ending it all", "i wanna die", "everyone would be better off without me",
                                  "I am suicidal", "i want to end my life"])
def test_more_crisis_phrases_without_any_api_key(text):
    assert AS.classify(text)["risk"] == "crisis"


def test_typed_im_fine_closes_checkin_honestly():
    with TestClient(server.app) as c:
        g = _ready(c)
        _feed(c, [74] * 11)
        _feed(c, [round(g.mu + 15)] * 2)
        assert g.phase == "checkin"
        mu0 = g.mu
        c.post("/api/say", json={"text": "im fine", "engine": "general"})
        assert g.phase == "monitoring" and abs(g.mu - mu0) < 1e-6
        last = g.msgs[-1]["text"].lower()
        assert "not changing" in last and "baseline has been updated" not in last


def test_companion_llm_reply_is_used_when_a_key_is_set(monkeypatch):
    seen = {}

    def fake(text, hist, ctx):
        seen.update(text=text, ctx=ctx)
        return "That sounds really lonely, Riya. I'm here with you. What's been the hardest part?"
    monkeypatch.setattr(C, "HAS_LLM", lambda: True)
    monkeypatch.setattr(LLM, "analyze", lambda text, ctx=None: None)
    monkeypatch.setattr(LLM, "companion", fake)
    with TestClient(server.app) as c:
        g = _ready(c)
        c.post("/api/say", json={"text": "hello", "engine": "general"})
        assert g.msgs[-1]["text"].startswith("That sounds really lonely")
        assert "Riya" in seen["ctx"]


def test_companion_falls_back_to_built_in_reply(monkeypatch):
    monkeypatch.setattr(C, "HAS_LLM", lambda: True)
    monkeypatch.setattr(LLM, "analyze", lambda text, ctx=None: None)
    monkeypatch.setattr(LLM, "companion", lambda *a: (_ for _ in ()).throw(RuntimeError("offline")))
    with TestClient(server.app) as c:
        g = _ready(c)
        c.post("/api/say", json={"text": "hi", "engine": "general"})
        assert g.msgs[-1]["role"] == "agent" and len(g.msgs[-1]["text"]) > 10


def test_doctor_dashboard_needs_pin_and_hides_conversations():
    with TestClient(server.app) as c:
        g = _ready(c)
        _feed(c, [74, 75, 73] * 5)
        c.post("/api/say", json={"text": "I feel so lonely and I argued with my sister", "engine": "general"})
        c.post("/api/say", json={"text": "i want to end my life", "engine": "general"})
        assert c.get("/api/doctor/data").status_code == 401
        assert c.post("/api/doctor/login", json={"pin": "wrong"}).status_code == 401
        tok = c.post("/api/doctor/login", json={"pin": server.DOCTOR_PIN}).json()["token"]
        h = {"x-doctor-token": tok}
        d = c.get("/api/doctor/data", headers=h).json()
        blob = json.dumps(d).lower()
        assert d["shared"] and d["patient"]["name"] == "Riya"
        for secret in ("lonely", "sister", "end my life", "msgs", "memory"):
            assert secret not in blob
        assert d["safety"]["support_shown_30d"] >= 1
        assert all(e["type"] in ("spike", "drop") for e in d["episodes_7d"])
        assert set(F.MACRO_KEYS) <= set((d["macro_60min"] or {k: 0 for k in F.MACRO_KEYS}))
        # conversations can never be exported
        assert c.get("/api/export?table=messages").status_code == 403
        assert c.get("/api/doctor/export?table=messages", headers=h).status_code == 403
        assert c.get("/api/doctor/export?table=readings", headers=h).status_code == 200
        # the patient switches sharing off
        c.post("/api/prefs", json={"share_doctor": False})
        assert c.get("/api/doctor/data", headers=h).json() == {"ready": True, "shared": False, "name": "Riya"}
        c.post("/api/prefs", json={"share_doctor": True, "theme": "ocean"})
        assert g.profile["theme"] == "ocean" and g.shares()


def test_snapshot_tells_the_app_when_the_watch_was_ever_connected():
    with TestClient(server.app) as c:
        _ready(c)
        C.STREAM["ext_ever"] = False
        assert C.snapshot()["ext_ever"] is False
        c.post("/biometrics", json={"hr": 76})
        assert C.snapshot()["ext_ever"] is True


@pytest.mark.parametrize("text,risk", [("im going to jump", "ask"), ("i cant go on", "crisis"), ("i will jump off the terrace", "crisis"), ("i hate my life", "ask"),
                                       ("i am going to take all my pills", "crisis"), ("going to jump rope", "none"),
                                       ("doing jumping jacks now", "none")])
def test_ambiguous_words_get_a_direct_safety_question(text, risk):
    assert AS.classify(text)["risk"] == risk


def test_yes_to_the_safety_question_opens_full_crisis_support():
    with TestClient(server.app) as c:
        g = _ready(c)
        c.post("/api/say", json={"text": "im going to jump", "engine": "general"})
        assert "hurting yourself or ending your life" in g.msgs[-1]["text"]
        assert any(k["type"] == "helplines" for k in g.cards) and not g.crisis
        c.post("/api/say", json={"text": "yes", "engine": "general"})
        assert g.crisis and "14416" in g.msgs[-1]["text"]


def test_drop_of_15_below_baseline_now_opens_a_checkin_and_status_explains_alerts():
    with TestClient(server.app) as c:
        g = _ready(c)
        assert g.alert_status()["on"] is False                 # still learning
        _feed(c, [76] * 11)
        st = g.alert_status()
        assert st["on"] and "below" in st["text"]
        _feed(c, [round(g.mu - 18)] * 3)
        assert g.phase == "checkin" and g.episode["kind"] == "drop"


def test_status_says_when_alerts_are_paused_after_support():
    with TestClient(server.app) as c:
        g = _ready(c)
        _feed(c, [76] * 11)
        c.post("/api/say", json={"text": "i want to end my life", "engine": "general"})
        st = g.alert_status()
        assert st["on"] is False and "paused" in st["text"]


# ---------------------------------------------------------------- v8.3: typed activities
import activity as ACT


def test_activity_rules_and_safe_ai_answers():
    b = ACT.profile_activity("badminton doubles")
    assert b["source"] == "rules" and b["pattern"] == "intermittent" and b["target_zones"] == [2, 4]
    y = ACT.profile_activity("morning yoga")
    assert y["category"] == "mind_body" and y["target_zones"][1] <= 2
    unknown = ACT.profile_activity("xyzzy")
    assert 1 <= unknown["target_zones"][0] <= unknown["target_zones"][1] <= 5
    crazy = '{"name":"Garba","category":"dance","met":99,"target_zones":[0,9],"pattern":"wild","tips":["Sip water"],"caution":""}'
    g = ACT.profile_activity("garba", lambda s, u: "Sure! " + crazy)
    assert g["source"] == "ai" and g["met"] == 14.0 and g["target_zones"] == [1, 5] and g["pattern"] in ("steady", "intermittent")
    assert ACT.profile_activity("garba", lambda s, u: 1 / 0)["source"] == "rules"     # LLM failure -> table


def test_custom_workout_coaches_to_activity_zones_and_counts_calories():
    with TestClient(server.app) as c:
        g = _ready(c)
        _feed(c, [74] * 11)
        r = c.post("/api/sport/start", json={"activity": "Other", "custom": "yoga", "goal": "free", "weight": 60}).json()
        assert r["custom"]["category"] == "mind_body"
        w = g.workout
        assert w.activity.lower() == "yoga" and w.target_zones() == (1, 2) and g.profile["weight"] == 60
        t0 = time.time()
        for i in range(8):
            w.add(t0 + 20 * i, 175)
        live = w.live(t0 + 160, [], g.mu)
        assert live["kcal"] and live["kcal"] > 0 and live["target"][2:] == [1, 2]
        assert w.drift() is None or w.custom["pattern"] == "steady"
        import sports as SP
        live["elapsed"] = 200
        live["quality"] = {"score": 90, "label": "good"}
        key, msg = SP.coach(live) or (None, "")
        assert key in ("c_above", "z5", "approach5") and msg


# ---------------------------------------------------------------- v8.4: presenter demo
import presenter as PRES


def test_presenter_demo_runs_the_whole_loop_without_touching_the_baseline(monkeypatch):
    monkeypatch.setattr(PRES, "SPEED", 0.02)
    monkeypatch.setattr(C, "HAS_LLM", lambda: False)
    with TestClient(server.app) as c:
        g = _ready(c)
        _feed(c, [74] * 11)
        mu0, n0 = g.mu, sum(r["n"] for r in g.snap()["prio"])
        assert c.post("/api/presenter", json={"action": "start"}).json()["ok"]
        steps = set()
        t_end = time.time() + 40
        while time.time() < t_end and PRES.STATE["active"]:
            steps.add(PRES.STATE["step"])
            c.post("/biometrics", json={"hr": 140})          # band data is paused during the demo
            time.sleep(0.05)
        assert not PRES.STATE["active"] and PRES.STATE["error"] is None, PRES.STATE
        assert {"spike", "calming", "doctor"} <= steps
        assert sum(r["n"] for r in g.snap()["prio"]) > n0       # an option was tried and learned from
        assert abs(g.mu - mu0) < 1.0 and g.phase == "monitoring"
        assert all(h["bpm"] < 130 for h in list(C.STREAM["hist"])[-40:])   # the 140s never got in
