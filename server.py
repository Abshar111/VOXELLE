"""
AuraLoop backend (FastAPI) - serves the pink web interface and the live API.

Run (either):
    python server.py
    uvicorn server:app --host 0.0.0.0 --port 8000

Open http://<laptop-ip>:8000 on the phone (same Wi-Fi).  The terminal running this file prints every
reading, every typed input and every calculation step (also saved to logs/auraloop.log and auraloop.db).

Endpoints
  Interface           GET  /                      the web app (index.html)
                      GET  /events                live updates (Server-Sent Events)
  Phone app test      GET  /api/ping              (does not store anything)
  Heart rate          POST /api/bpm  {"bpm": 78, "ts": optional}     GET /api/bpm?bpm=78
                      POST /biometrics {"hr": 78, "timestamp": ...}   (original Galaxy S24 format, unchanged)
  Conversation        POST /api/say {"text": "...", "engine": "general"|"elder"}
  Training            POST /api/training/start {"minutes": 20, "calib_min": 3}    POST /api/training/stop
  Sports mode         POST /api/sport/start {"activity": "Running", "goal": "tempo"}   /api/sport/stop   /api/sport/sample
  Learning / data     POST /api/learn
  Doctor (PIN)        GET /doctor  POST /api/doctor/login  GET /api/doctor/data  GET /api/doctor/export?table=readings|sessions
  Patient settings    POST /api/prefs {theme, share_doctor}
  Original API        POST /profile  POST /checkin  POST /exercise/start  POST /exercise/complete  GET /state
"""
import asyncio
import os, secrets
import queue
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import core as C
import activity as AC
import presenter as PR
import clinic as CL
import personalize as P

# ---------------------------------------------------------------- doctor access
# The doctor dashboard (/doctor) needs a PIN. Set DOCTOR_PIN in .env to choose it; otherwise a new random
# 6-digit PIN is made each time the server starts and printed in this terminal (only the laptop owner sees it).
DOCTOR_PIN = (os.environ.get("DOCTOR_PIN") or "").strip() or f"{secrets.randbelow(10**6):06d}"
DOCTOR_TOKENS = {}                       # token -> expiry time
DOCTOR_TTL = 12 * 3600
_FAILS = {"n": 0, "until": 0.0}


def doctor_ok(request: Request):
    tok = request.headers.get("x-doctor-token") or request.query_params.get("token") or ""
    exp = DOCTOR_TOKENS.get(tok)
    return bool(exp and exp > time.time())


@asynccontextmanager
async def lifespan(app):
    C.start()
    ch = C.N.channels()
    print(f"\n AuraLoop running.\n  Laptop : http://localhost:{C.PORT}\n  Phone  : http://{C.IP}:{C.PORT}   (same Wi-Fi)\n"
          f"  Send BPM: POST http://{C.IP}:{C.PORT}/api/bpm  {{\"bpm\": 78}}   or  /biometrics {{\"hr\": 78}}\n"
          f"  Storage : {C.DB_PATH}   log: {os.path.join(C.DATA, 'logs', 'auraloop.log')}\n"
          f"  LLM understanding : {(C.LLM.provider() or '').upper() + ' ON' if C.HAS_LLM() else 'OFF, keyword rules only (set GROQ_API_KEY, GEMINI_API_KEY or OPENAI_API_KEY)'}\n"
          f"  Alerts : popup at baseline +/- {C.SPIKE_DELTA:g} bpm ({C.CONSEC} readings), flash <= {C.FLASH_LOW:g} or >= {C.FLASH_HIGH:g} bpm"
          f"{'  [DEMO_MODE]' if C.DEMO_MODE else ''}\n"
          f"  Elder model : {C.MODEL.source}, n={C.MODEL.n}\n"
          f"  Alert channels: {', '.join(ch) if ch else 'none configured (screen + tap-to-call only)'}\n"
          f"  Patient app   : http://localhost:{C.PORT}/\n"
          f"  Doctor view   : http://localhost:{C.PORT}/doctor   PIN {DOCTOR_PIN}"
          f"{'' if os.environ.get('DOCTOR_PIN') else '  (new each start; set DOCTOR_PIN in .env to fix it)'}\n", flush=True)
    yield


app = FastAPI(title="AuraLoop", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
os.makedirs(os.path.join(C.HERE, "docs"), exist_ok=True)
app.mount("/static", StaticFiles(directory=os.path.join(C.HERE, "docs")), name="static")   # architecture + report


def ok():
    C.push()
    return {"ok": True}


def fail(ex, code=400):
    return JSONResponse({"error": str(ex)}, status_code=code)


async def body(request: Request):
    try:
        return await request.json()
    except Exception:
        return {}


# ------------------------------------------------------------------------------------------- interface
@app.get("/")
def index():
    return FileResponse(os.path.join(C.HERE, "index.html"), headers={"Cache-Control": "no-store"})


@app.get("/doctor")
def doctor_page():
    return FileResponse(os.path.join(C.HERE, "doctor.html"), headers={"Cache-Control": "no-store"})


@app.post("/api/doctor/login")
async def doctor_login(request: Request):
    d = await body(request)
    now = time.time()
    if now < _FAILS["until"]:
        return fail(f"Too many wrong PINs. Try again in {int(_FAILS['until'] - now)} s.", 429)
    if not secrets.compare_digest(str(d.get("pin", "")).strip(), DOCTOR_PIN):
        _FAILS["n"] += 1
        if _FAILS["n"] >= 5:
            _FAILS.update(n=0, until=now + 60)
        return fail("Wrong PIN", 401)
    _FAILS["n"] = 0
    tok = secrets.token_urlsafe(24)
    DOCTOR_TOKENS[tok] = now + DOCTOR_TTL
    C.trace("doctor", "privacy", "Doctor dashboard opened", {"session": "12 h"})
    return {"ok": True, "token": tok}


@app.get("/api/doctor/data")
def doctor_data(request: Request):
    if not doctor_ok(request):
        return fail("Doctor PIN needed", 401)
    return JSONResponse(C._clean(CL.doctor_view()), headers={"Cache-Control": "no-store"})


@app.get("/api/doctor/export")
def doctor_export(request: Request, table: str = "readings"):
    """Heart-rate readings or option sessions as CSV. Conversations are never exported."""
    if not doctor_ok(request):
        return fail("Doctor PIN needed", 401)
    if table not in ("readings", "sessions"):
        return fail("Only readings or sessions can be exported (conversations stay private).", 403)
    return PlainTextResponse(C.STORE.csv(table), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="auraloop_{table}.csv"'})


@app.get("/events")
async def events(request: Request):
    q = queue.Queue()
    C.CLIENTS.append(q)
    with C.L:
        first = "data: " + C.json.dumps(C.snapshot(), default=float) + "\n\n"

    async def gen():
        idle = 0.0
        try:
            yield first
            while not await request.is_disconnected():
                try:
                    msg = q.get_nowait()
                    while q.qsize() > 1:                 # skip stale frames if the phone is slow
                        msg = q.get_nowait()
                    idle = 0.0
                    yield msg
                except queue.Empty:
                    await asyncio.sleep(0.2)
                    idle += 0.2
                    if idle >= 15:
                        idle = 0.0
                        yield ": ping\n\n"
        finally:
            if q in C.CLIENTS:
                C.CLIENTS.remove(q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})


@app.get("/api/snapshot")
def snapshot_now():
    """Same data as one /events frame; the page polls this when live events don't get through (tunnels/proxies)."""
    with C.L:
        txt = C.json.dumps(C.snapshot(), default=float)
    return Response(content=txt, media_type="application/json", headers={"Cache-Control": "no-store"})


# ------------------------------------------------------------------------------------------- heart rate
@app.post("/api/bpm")
async def bpm_post(request: Request):
    d = await body(request)
    try:
        C.STREAM["ext"] = time.time()
        C.ingest(d["bpm"], d.get("ts"), source=d.get("source", "phone"))
        return {"ok": True}
    except Exception as ex:
        return fail(ex)


@app.get("/api/ping")
def ping():
    """Connection test for the phone app: proves phone -> laptop works WITHOUT storing a fake reading."""
    last = C.STREAM["last_t"]
    return {"ok": True, "server": "AuraLoop", "time": time.time(),
            "seconds_since_last_reading": None if not last else round(time.time() - last, 1),
            "profile_ready": C.active().ready, "mode": C.ACTIVE[0]}


@app.get("/api/bpm")
def bpm_get(bpm: float, ts: Optional[float] = None):
    C.STREAM["ext"] = time.time()
    C.ingest(bpm, ts, source="phone")
    return {"ok": True}


# ------------------------------------------------------------------------------------------- web app actions
def eng(d):
    return C.ENG.get(d.get("engine") or C.ACTIVE[0])


@app.post("/api/profile")
async def profile(request: Request):
    d = await body(request)
    with C.L:
        g = C.ENG["general"]
        g.reset(); g.setup(d, llm=False); C.set_mode("general"); g.save()   # instant: rule-based plan first
        g.upgrade_plan_async(g.profile)                                     # LLM personal options follow in the background
    C.push()
    return ok()


@app.post("/api/elder/profile")
async def elder_profile(request: Request):
    d = await body(request)
    with C.L:
        e = C.ENG["elder"]
        e.reset(); e.setup(d, llm=False); C.set_mode("elder"); e.save()
        e.upgrade_plan_async(e.profile)
    C.push()
    return ok()


@app.post("/api/prefs")
async def prefs(request: Request):
    """Patient preferences: colour theme and whether the doctor dashboard may see the heart data."""
    d = await body(request)
    with C.L:
        for e in C.ENG.values():
            if e.ready and (d.get("engine") in (None, e.kind)):
                e.set_privacy(share=d.get("share_doctor"),
                              theme=d.get("theme") if d.get("theme") in C.THEMES else None)
    C.push()
    return ok()


@app.post("/api/mode")
async def mode(request: Request):
    d = await body(request)
    if d.get("mode") in C.ENG:
        with C.L:
            C.set_mode(d["mode"])
    return ok()


async def companion(e):
    """If the engine queued a conversational reply, ask the compassionate LLM companion OUTSIDE the lock."""
    with C.L:
        job, e.chat_pending = e.chat_pending, None
        if not job:
            return
        hist, ctx = list(e.msgs[-12:]), e.companion_context()
    try:
        reply = await asyncio.to_thread(C.LLM.companion, job["text"], hist, ctx)
    except Exception as ex:
        C.LOG.info(f"companion LLM failed, using built-in reply: {ex}")
        reply = job["fallback"]
    with C.L:
        e.say(job.get("prefix", "") + reply)
        e.save()
    C.push()


async def understand(e, text):
    """LLM analysis OUTSIDE the lock (network call), so live readings keep flowing."""
    if not C.HAS_LLM():
        return None
    with C.L:
        ctx = e.llm_context()
    return await asyncio.to_thread(C.LLM.analyze, text, ctx)


@app.post("/api/say")
async def say(request: Request):
    """Chat box AND popup answers ('what were you doing?')."""
    d = await body(request)
    try:
        e = eng(d)
        if not e.ready:
            return fail("profile not set up")
        text = str(d["text"])[:500]
        res = await understand(e, text)
        with C.L:
            e.user_text(text, res); e.save()
        C.push()
        await companion(e)
        return ok()
    except Exception as ex:
        return fail(ex)


@app.post("/api/relief")
async def relief(request: Request):
    """Popup 'Something else helps me: ...' -> new or boosted personal option, started right away."""
    d = await body(request)
    try:
        e = eng(d)
        if not e.ready:
            return fail("profile not set up")
        text = str(d["text"])[:200]
        res = await understand(e, text)
        with C.L:
            e.user_relief(text, res)
        return ok()
    except Exception as ex:
        return fail(ex)


@app.post("/api/dismiss")
async def dismiss(request: Request):
    d = await body(request)
    with C.L:
        e = eng(d)
        if e.ready and e.phase in ("checkin", "suggest", "running"):
            e.dismiss("fine" if d.get("reason") == "fine" else "later")
    return ok()


@app.post("/api/start")
async def start_ex(request: Request):
    d = await body(request)
    try:
        with C.L:
            e = eng(d)
            if e.ready and e.phase == "suggest":
                e.start(d["id"])
        return ok()
    except Exception as ex:
        return fail(ex)


@app.post("/api/finish")
async def finish_ex(request: Request):
    d = await body(request)
    try:
        with C.L:
            e = eng(d)
            if e.ready and e.session:
                e.finish(int(d["felt"])); e.save()
        return ok()
    except Exception as ex:
        return fail(ex)


@app.post("/api/sim")
async def sim(request: Request):
    d = await body(request)
    with C.L:
        m = d.get("mode")
        if m == "shift":
            C.STREAM["simbpm"] = (C.recent_mean(1) or 72) - 30; C.STREAM["sim"] = "calm"
        elif m == "fall":
            if C.ENG["elder"].ready:
                C.ENG["elder"].event("fall")
        elif m:
            C.STREAM["sim"] = m
            C.STREAM["sim_t"] = time.time()
    return ok()


@app.post("/api/event")
async def event(request: Request):
    d = await body(request)
    with C.L:
        if C.ENG["elder"].ready:
            C.ENG["elder"].event(d.get("type", ""))
    return ok()


@app.post("/api/reset")
async def reset(request: Request):
    d = await body(request)
    with C.L:
        e = eng(d)
        e.reset()
        try:
            os.remove(e.fname())
        except OSError:
            pass
    return ok()


# ------------------------------------------------------------------------------------------- training & data
@app.post("/api/training/start")
async def training_start(request: Request):
    d = await body(request)
    with C.L:
        e = eng(d)
        if not e.ready:
            return fail("set up a profile first")
        e.start_training(d.get("minutes", 20), d.get("calib_min", 3))
    return ok()


@app.post("/api/training/stop")
async def training_stop(request: Request):
    d = await body(request)
    with C.L:
        e = eng(d)
        if e.training:
            e.finish_training(stopped=True)
    return ok()


@app.post("/api/sport/start")
async def sport_start(request: Request):
    d = await body(request)
    custom = None
    text = str(d.get("custom") or "").strip()
    if text:
        # "Other": the user typed their own activity. Ask the LLM (outside the lock) or use the built-in table.
        fn = (lambda sys_, user: C.LLM.complete(sys_, user, max_tokens=400)) if C.HAS_LLM() else None
        custom = await asyncio.to_thread(AC.profile_activity, text, fn)
    with C.L:
        e = eng(d)
        if not e.ready:
            return fail("set up a profile first")
        if e.workout is None:
            e.start_workout(d.get("activity", "Running"), d.get("goal", "free"), custom=custom, weight=d.get("weight"))
            e.save()
    C.push()
    return {"ok": True, "custom": custom}


@app.post("/api/presenter")
async def presenter(request: Request):
    """Scripted 2-minute live demo for talks: {"action": "start"|"stop"}."""
    d = await body(request)
    if d.get("action") == "stop":
        PR.stop()
        return ok()
    err = PR.start()
    return fail(err) if err else ok()


@app.post("/api/sport/preview")
async def sport_preview(request: Request):
    """Shows what AuraLoop will use for a typed activity before the workout starts."""
    d = await body(request)
    fn = (lambda sys_, user: C.LLM.complete(sys_, user, max_tokens=400)) if C.HAS_LLM() else None
    return await asyncio.to_thread(AC.profile_activity, str(d.get("custom") or ""), fn)


@app.post("/api/sport/stop")
async def sport_stop(request: Request):
    """First call: stop exercising and measure recovery. 'finish': end now and save."""
    d = await body(request)
    with C.L:
        e = eng(d)
        if e.workout is not None:
            if d.get("finish") or e.workout.stop_t:
                e.finish_workout(cancelled=bool(d.get("cancel")))
            else:
                e.stop_workout()
    return ok()


@app.post("/api/sport/sample")
async def sport_sample(request: Request):
    d = await body(request)
    with C.L:
        e = eng(d)
        if e.ready:
            e.add_sample_history()
    return ok()


@app.post("/api/support/ok")
async def support_ok(request: Request):
    """'I'm safe for now' on the support card: hides the card; helplines stay in the chat."""
    d = await body(request)
    with C.L:
        e = eng(d)
        if e.crisis:
            e.crisis["acknowledged"] = True
    return ok()


@app.post("/api/learn")
async def learn(request: Request):
    d = await body(request)
    with C.L:
        e = eng(d)
        if not e.ready:
            return fail("set up a profile first")
        out = C.learn_from_history(e)
        e.save()
    C.push()
    return C._clean(out)


@app.get("/api/export")
def export(request: Request, table: str = "readings"):
    if not doctor_ok(request) or table == "messages":
        return fail("Use the doctor dashboard to export readings or sessions; conversations are never exported.", 403)
    try:
        return PlainTextResponse(C.STORE.csv(table), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="auraloop_{table}.csv"'})
    except Exception as ex:
        return fail(ex)


@app.get("/api/convergence")
def convergence(request: Request, engine: str = ""):
    """Live performance & convergence log: belief after every check-in and session, with entropy and reward."""
    if not doctor_ok(request):
        return fail("Doctor PIN needed", 401)
    with C.L:
        e = C.ENG.get(engine or C.ACTIVE[0])
        rows = C.convergence_rows(e)
    out = C.io.StringIO()
    w = C.csv.writer(out)
    w.writerows(rows)
    return PlainTextResponse(out.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="auraloop_convergence_{e.kind}.csv"'})


@app.get("/api/trace")
def get_trace(request: Request, n: int = 200):
    if not doctor_ok(request):
        return fail("Not available", 403)
    return [x for x in list(C.TRACE)[-n:] if x.get("kind") not in ("input", "llm", "chat", "safety")]


@app.get("/api/report")
def report(request: Request, engine: str = "elder"):
    if not doctor_ok(request):
        return fail("Doctor PIN needed", 401)
    with C.L:
        e = C.ENG.get(engine)
        return C._clean({"baseline": e.mu,
                         "report": P.effectiveness_report(e.agent) if e.agent else None,
                         "alerts": getattr(e, "alerts", []), "stored_rows": C.STORE.counts()})


# ------------------------------------------------------------------------------------------- original API
# Kept so the Galaxy S24 sender and any old scripts keep working. They act on the Everyday profile.
class BiometricIn(BaseModel):
    timestamp: Optional[float] = None
    hr: float


class ProfileIn(BaseModel):
    name: str = ""
    age: int = 0
    activity_level: str = "moderate"
    relaxers: List[str] = []
    happy_triggers: List[str] = []
    health_notes: str = ""


class CheckInText(BaseModel):
    text: str


class CompleteExerciseIn(BaseModel):
    felt_score: int


@app.post("/biometrics")
def biometrics(data: BiometricIn):
    if data.hr <= 30 or data.hr >= 220:
        return {"status": "ignored_noise"}
    C.STREAM["ext"] = time.time()
    C.ingest(data.hr, data.timestamp, source="phone")
    e = C.ENG["general"] if C.ENG["general"].ready else C.active()
    return {"status": "ok", "hr": data.hr, "baseline_hr": round(e.mu, 1) if e.ready else None,
            "alert": "elevated" if e.over >= 3 else None}


@app.post("/profile")
def old_profile(prof: ProfileIn):
    with C.L:
        g = C.ENG["general"]
        g.reset(); g.setup(C.legacy_profile(prof.model_dump() if hasattr(prof, "model_dump") else prof.dict()))
        C.set_mode("general"); g.save()
    C.push()
    return C._clean({"status": "profile_applied", "plan": g.plan, "menu": list(g.agent.exercises)})


@app.post("/checkin")
async def old_checkin(body_: CheckInText):
    g = C.ENG["general"]
    if not g.ready:
        return fail("profile not set")
    res = await understand(g, body_.text)
    with C.L:
        g.user_text(body_.text, res); g.save()
    C.push()
    return C._clean({"belief": g.agent.belief, "reply": g.msgs[-1]["text"], "suggestions": g.sugg})


@app.post("/exercise/start")
def old_start():
    with C.L:
        g = C.ENG["general"]
        if not g.ready:
            return fail("profile not set")
        if g.phase != "suggest" or not g.sugg:
            g.sugg, g.phase = g.top3(), "suggest"
        g.start(g.sugg[0]["id"])
        ex = g.session["ex"]
    C.push()
    return C._clean({"exercise": ex, "spec": g.agent.exercises[ex], "baseline_hr": g.session["start_bpm"]})


@app.post("/exercise/complete")
def old_complete(body_: CompleteExerciseIn):
    with C.L:
        g = C.ENG["general"]
        if not g.session:
            return {"error": "No active exercise started"}
        g.finish(body_.felt_score); g.save()
        last = g.agent.log[-1]
        top, _ = g.agent.top()
    C.push()
    return C._clean({"outcome": last["outcome"], "reward": last["reward"], "belief": g.agent.belief,
                     "summary": g.agent.summary(), "recommendations": C.A.recommend(top) if g.agent.converged() else [],
                     "report": P.effectiveness_report(g.agent)})


@app.get("/state")
def old_state():
    with C.L:
        return C._clean(C.legacy_state())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=C.PORT, log_level="warning")
