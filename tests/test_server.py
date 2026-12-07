"""Run with: pytest -v test_server.py   (checks the FastAPI backend end to end, using a temporary database)"""
import os, tempfile, time
os.environ["AURALOOP_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["HUB_VOICE"] = "0"
from fastapi.testclient import TestClient
import core as C
import server


def test_full_backend_flow():
    for f in ("user_data.json", "elder_data.json", "mode.json"):
        C.ENG["general"].reset()
    with TestClient(server.app) as c:
        c.post("/api/sim", json={"mode": "off"})
        r = c.post("/profile", json={"name": "Test", "activity_level": "moderate", "relaxers": ["music"], "happy_triggers": ["my dog"]})
        assert r.json()["status"] == "profile_applied"
        for i in range(30):
            assert c.post("/biometrics", json={"hr": 72 + i % 3, "timestamp": int(time.time() * 1000)}).json()["status"] == "ok"
        c.post("/api/say", json={"text": "I just finished 2 coffees", "engine": "general"})
        assert any("Caffeine" in m for m in C.ENG["general"].memory.summary())
        for i in range(5):
            c.post("/api/bpm", json={"bpm": 100 + i})
        assert C.ENG["general"].phase == "checkin"
        assert "belief" in c.post("/checkin", json={"text": "I'm stressed about my exam"}).json()
        ex = c.post("/exercise/start").json()["exercise"]
        assert ex in C.ENG["general"].agent.exercises
        out = c.post("/exercise/complete", json={"felt_score": 8}).json()
        assert "outcome" in out and 0 <= out["reward"] <= 1
        st = c.get("/state").json()
        assert st["log"] and st["history"]
        assert c.get("/api/trace").status_code == 403          # trace is doctor-only now (and never includes chat)
        kinds = {e["kind"] for e in C.TRACE}
        assert {"input", "episode", "bayes", "suggest", "session"} <= kinds
        c.post("/api/training/start", json={"minutes": 1, "calib_min": 0.5})
        assert C.ENG["general"].training is not None
        c.post("/api/training/stop", json={})
        assert C.ENG["general"].last_training["stopped early"] is True
        time.sleep(1.2)                              # let the writer thread flush
        assert C.STORE.counts()["readings"] >= 35
        assert c.get("/api/export?table=messages").status_code == 403   # conversations are never exported
        assert c.get("/").status_code == 200
        assert c.get("/api/ping").json()["ok"] is True
