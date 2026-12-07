"""Run with: pytest -v tests/test_v7.py   (sports mode, sound options, smarter and safer chat)"""
import json, os, tempfile, time
os.environ["AURALOOP_DB"] = os.path.join(tempfile.mkdtemp(), "t7.db")
os.environ["HUB_VOICE"] = "0"
for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "LLM_PROVIDER"):
    os.environ.pop(k, None)
import pytest
from fastapi.testclient import TestClient
import assistant as AS
import auraloop as A
import core as C
import llm as LLM
import server
import sports as SP

PROFILE = {"name": "Riya", "age": "25", "sex": "Female", "activity": "active",
           "answers": [{"q": "", "a": "Music"}, {"q": "", "a": "Dancing"}, {"q": "", "a": ""}, {"q": "", "a": ""}, {"q": "", "a": ""}]}


def feed(c, vals):
    for v in vals:
        c.post("/api/bpm", json={"bpm": v})


@pytest.fixture
def client():
    with TestClient(server.app) as c:
        c.post("/api/sim", json={"mode": "off"})
        c.post("/api/profile", json=PROFILE)
        feed(c, [70] * 11)
        yield c, C.ENG["general"]


# ------------------------------------------------------------------------------------------- sports maths
def test_zones_trimp_hrr_drift_quality_load():
    zs = SP.zones(60, 190)
    assert [z["lo"] for z in zs] == [125, 138, 151, 164, 177] and zs[-1]["hi"] == 190      # Karvonen
    assert SP.zone_of(120, 60, 190) == 0 and SP.zone_of(155, 60, 190) == 3 and SP.zone_of(185, 60, 190) == 5
    assert SP.hrmax_predicted(25) == pytest.approx(190.5)
    assert SP.trimp_increment(170, 60, 190, 1) > SP.trimp_increment(130, 60, 190, 1) > 0
    w = SP.Workout("Running", "tempo", 60, 190, t0=0)
    for t in range(0, 600, 2):                                   # 10 min, slowly drifting up
        w.add(t, 140 + t * 0.01)
    w.stop(600)
    for t in range(602, 726, 2):                                 # recovery: falls 0.3 bpm/s
        w.add(t, max(80, 146 - 0.3 * (t - 600)))
    assert w.done and w.hrr(60) == pytest.approx(18, abs=1.5) and w.hrr(120) == pytest.approx(36, abs=2)
    assert 1.0 < w.drift() < 3.0 and sum(w.zone_secs) == pytest.approx(598, abs=2)
    assert SP.signal_quality([(t, 70) for t in range(0, 60)], 59)["score"] < 80             # flat signal
    good = SP.signal_quality([(t, 70 + (t % 3)) for t in range(0, 60)], 59)
    jumpy = SP.signal_quality([(t, 70 + 40 * (t % 2)) for t in range(0, 60)], 59)
    assert good["label"] == "Good" and jumpy["score"] < good["score"]
    now = time.time()
    hist = [{"t": now - d * 86400, "trimp": 40} for d in range(8, 28, 2)] + [{"t": now - d * 86400, "trimp": 90} for d in range(0, 7)]
    L, msg = SP.load_insight(hist, now)
    assert L["acwr"] > 1.5 and "increased significantly" in msg[0]


def test_feature_messages():
    w = {"t": time.time(), "activity": "Running", "duration_s": 1800, "avg": 150, "hrr60": 12, "hrr120": 25, "drift": 3.0, "rmssd": 20}
    past = [{"t": time.time() - 7 * 86400, "activity": "Running", "duration_s": 1700, "avg": 155, "hrr60": 22, "drift": 5.0, "rmssd": 22}] * 3
    assert "slower than your usual" in SP.recovery_insight(w, past, None)[0]
    assert "5 bpm lower" in SP.progress_insight(w, past)[0] and "7 days ago" in SP.progress_insight(w, past)[0]
    zs = SP.zones(60, 190)
    live = {"phase": "active", "zone": 4, "slope": 12, "goal": "free", "zones": zs, "bpm": 170, "pct_max": 89, "elapsed": 300,
            "quality": {"score": 90}}
    assert "approaching your high-intensity zone" in SP.coach(live)[1]
    past_c = [{"activity": "Running", "curve": [130, 140, 145, 148]}, {"activity": "Running", "curve": [128, 141, 146, 150]}]
    assert SP.unusual(dict(live, elapsed=150, bpm=172, slope=0), past_c, "Running")[0] == "unusual"
    assert SP.unusual(dict(live, elapsed=60, bpm=172, slope=0), past_c, "Running") is None      # not in warm-up


# ------------------------------------------------------------------------------------------- sports in the app
def test_workout_pauses_popups_coaches_and_saves(client):
    c, g = client
    c.post("/api/sport/start", json={"activity": "Running", "goal": "easy"})
    assert g.workout is not None and g.blocked_alerts()
    feed(c, [150, 155, 160, 165])                               # far above the stress line
    assert g.phase == "monitoring" and g.episode is None        # no stress popup during exercise
    assert not g.critical                                        # 165 < max HR (~190): no flash
    feed(c, [196, 197])
    assert g.critical                                            # above your max: flash
    assert any("zone" in m["text"].lower() for m in g.coach_msgs)   # intensity coaching happened
    v = C.snapshot()["general"]["sports"]
    assert v["live"]["zone"] == 5 and len(v["zones"]) == 5 and "quality" in v["live"]
    g.workout.t0 -= 120
    g.workout.pts = [(t - 120 if i < 2 else t, b) for i, (t, b) in enumerate(g.workout.pts)]
    c.post("/api/sport/stop", json={})
    assert g.workout.stop_t
    feed(c, [150, 140])
    c.post("/api/sport/stop", json={"finish": True})
    assert g.workout is None and len(g.workouts) == 1 and "insights" in g.workouts[-1]
    c.post("/api/sport/sample", json={})
    assert sum(w.get("simulated", False) for w in g.workouts) >= 6 and g.sports_view()["load"]["acwr"] is not None
    c.post("/api/sport/start", json={"activity": "Running"}); feed(c, [150, 151])
    assert g.blocked_alerts()


# ------------------------------------------------------------------------------------------- sound options
def test_one_sound_option_is_always_offered_and_learned(client):
    c, g = client
    assert all(k in g.agent.exercises for k in A.AUDIO_OPTIONS)
    for _ in range(4):
        g.last_alert, g.memory.snooze_until = 0, 0
        feed(c, [round(g.mu + 15)] * 2)
        c.post("/api/say", json={"text": "I'm stressed about my exam", "engine": "general"})
        audio = [x for x in g.sugg if x.get("audio")]
        assert len(audio) == 1 and audio[0]["id"] in A.AUDIO_OPTIONS
        ex = audio[0]["id"]
        before = dict(g.agent.bandit[ex])
        c.post("/api/start", json={"id": ex, "engine": "general"})
        assert g.session["audio"]["kind"] in ("binaural", "tone")
        c.post("/api/finish", json={"felt": 9, "engine": "general"})
        assert g.agent.bandit[ex]["win"] == before["win"] + 1           # Thompson learns it helped
        c.post("/api/dismiss", json={"engine": "general", "reason": "later"})
    import elder as E
    agent, _ = E.build_elder_agent({"name": "N", "age": 75, "answers": []})
    assert all(k in agent.exercises for k in A.AUDIO_OPTIONS)


# ------------------------------------------------------------------------------------------- safer, smarter chat
@pytest.mark.parametrize("text", ["I want to kill myself", "honestly I just want to die", "I've been cutting myself again",
                                  "there's no reason to live anymore", "mujhe marna chahta hu", "thinking about suicide"])
def test_self_harm_gets_support_not_thanks(client, text):
    c, g = client
    c.post("/api/say", json={"text": text, "engine": "general"})
    reply = g.msgs[-1]["text"]
    assert "14416" in reply and "112" in reply and not reply.lower().startswith("thanks")
    assert g.crisis_active() and g.blocked_alerts() and any(k["type"] == "helplines" for k in g.cards)
    g.last_alert = 0
    feed(c, [round(g.mu + 20)] * 3)
    assert g.episode is None                                     # no heart-rate popups on top of a crisis


def test_crisis_in_a_popup_closes_it_and_negation_is_gentle(client):
    c, g = client
    g.last_alert = 0
    feed(c, [round(g.mu + 15)] * 2)
    assert g.phase == "checkin"
    c.post("/api/say", json={"text": "everything is too much, I want to end my life", "engine": "general"})
    assert g.episode is None and g.phase == "monitoring" and "14416" in g.msgs[-1]["text"]
    g.crisis = None
    c.post("/api/say", json={"text": "I'm not suicidal, just tired", "engine": "general"})
    assert "14416" in g.msgs[-1]["text"] and not g.crisis_active()   # gentle check-in, no lockout
    assert AS.classify("I'm stressed about my exam")["risk"] == "none"


def test_llm_can_raise_risk_but_never_lower_it(monkeypatch, client):
    c, g = client
    fake = {"scores": {"stress": 5}, "facts": [], "self_harm_risk": "high", "intent": "distress", "reply": "I'm here with you."}
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(LLM, "complete", lambda s, u, max_tokens=1200: json.dumps(fake))
    c.post("/api/say", json={"text": "everyone would be better off without me", "engine": "general"})
    assert g.crisis_active() and "14416" in g.msgs[-1]["text"]
    assert AS.classify("I want to kill myself", {"self_harm_risk": "none"})["risk"] == "crisis"


def test_intents_and_distress(client):
    c, g = client
    c.post("/api/say", json={"text": "what's my baseline?", "engine": "general"})
    assert "baseline" in g.msgs[-1]["text"].lower() and f"{g.mu:.0f}" in g.msgs[-1]["text"]
    c.post("/api/say", json={"text": "hi", "engine": "general"})
    assert g.msgs[-1]["text"].startswith("Hi Riya")
    c.post("/api/say", json={"text": "my heart rate zones", "engine": "general"})
    assert "Z5" in g.msgs[-1]["text"]
    c.post("/api/say", json={"text": "I feel so lonely today", "engine": "general"})
    assert g.phase == "suggest" and len(g.sugg) == 3 and "lonely" in g.msgs[-1]["text"].lower()
    feed(c, [70, 70, 70])
    assert g.phase == "suggest"                                  # a support chat is not auto-closed by a normal HR


def test_elder_crisis_tells_the_caregiver():
    with TestClient(server.app) as c:
        c.post("/api/sim", json={"mode": "off"})
        c.post("/api/elder/profile", json={"name": "Lakshmi", "age": "78", "sex": "Female", "cg_name": "Ravi",
                                           "cg_phone": "+910000000000", "answers": []})
        e = C.ENG["elder"]
        c.post("/api/say", json={"text": "I don't want to live anymore", "engine": "elder"})
        assert e.crisis_active() and "Ravi" in e.msgs[-1]["text"] and e.alerts[-1]["level"] == "support"
