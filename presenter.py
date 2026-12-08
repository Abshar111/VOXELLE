"""
presenter.py - a scripted ~2-minute live demo for talks and conferences.

One button (patient app: Settings -> Presenter demo, or POST /api/presenter {"action": "start"}) runs the whole
AuraLoop loop on the real engine, with captions on screen:

  1. calm         heart rate settles around the person's baseline
  2. spike        heart rate climbs; the engine itself opens the "What's going on?" check-in
  3. answer       the demo answers "exam tomorrow, really stressed" -> Bayesian cause update -> options
  4. try option   a calming option starts (shortened to 40 s) while heart rate comes down
  5. feedback     "Much better" -> reward -> Thompson sampling learns what helps
  6. doctor       captions point to the doctor view, where the episode and what helped now show

Nothing is faked in the engine: the demo only supplies heart-rate readings and the two answers a person would give.
While it runs, wristband readings are paused (not mixed in) and nothing from the demo moves the learned baseline.
"""
import random
import threading
import time

import core as C

STEPS = [("calm", "Calm: AuraLoop knows this person's own baseline"),
         ("spike", "Heart rate is rising above their personal range…"),
         ("checkin", "AuraLoop notices and asks what's going on"),
         ("answer", "The person answers: exam tomorrow, really stressed"),
         ("option", "Bayesian update → it suggests options that worked for them before"),
         ("calming", "Trying a calming option while AuraLoop watches the heart rate settle"),
         ("feedback", "\"Much better\" → the option gets credit (Thompson sampling learns)"),
         ("doctor", "Done. The doctor view now shows the episode and what helped.")]
ANSWER = "I have an exam tomorrow and I'm really stressed"
STATE = {"active": False, "step": None, "caption": "", "n": 0, "of": len(STEPS), "t0": 0.0, "error": None}
SPEED = 1.0                                   # tests run the script faster
_stop = threading.Event()
C.STREAM["presenter"] = STATE


def _set(i):
    k, cap = STEPS[i]
    STATE.update(step=k, caption=cap, n=i + 1)
    C.trace("demo", "presenter", f"Presenter step {i + 1}: {k}", {"caption": cap})
    C.push()


def _feed(bpm):
    C.ingest(round(bpm + random.gauss(0, 0.8), 1), source="presenter")


def _sleep(s):
    return _stop.wait(s * SPEED)


def _wait_phase(e, phases, timeout, bpm):
    end = time.time() + timeout
    while time.time() < end:
        if e.phase in phases:
            return True
        _feed(bpm)
        if _sleep(1.0):
            return False
    return e.phase in phases


def _run():
    try:
        with C.L:
            e = C.ENG["general"] if C.ENG["general"].ready else C.active()
            if C.ACTIVE[0] != e.kind:
                C.set_mode(e.kind)
            if e.episode:
                e.end_episode(time.time(), learn_base_rate=False)
            e.session, e.workout, e.training, e.crisis = None, None, None, None
            e.phase, e.last_alert = "monitoring", 0
            e.memory.snooze_until = 0
            mu = e.mu
        C.STREAM["presenter_learn"] = True
        # 1. calm (also finishes the 10-reading warm-up if this is a brand-new profile)
        _set(0)
        for i in range(30):
            if i >= 12 and e.warm <= 0:
                break
            _feed(mu + 1.5 * random.uniform(-1, 1))
            if _sleep(0.6 if e.warm > 0 else 1.0):
                return
        C.STREAM["presenter_learn"] = False
        with C.L:
            th = e.thresholds()
            mu = e.mu
        peak = min(max(th["high"] + 9, mu + 20), 98)
        # 2. spike
        _set(1)
        for k in range(8):
            _feed(mu + (peak - mu) * (k + 1) / 8)
            if _sleep(1.0):
                return
        _set(2)
        if not _wait_phase(e, ("checkin",), 25, peak):
            STATE["error"] = "The check-in did not open (alerts paused?)."
            return
        for _ in range(5):
            _feed(peak)
            if _sleep(1.0):
                return
        # 3. answer
        _set(3)
        with C.L:
            if e.phase == "checkin":
                e.user_text(ANSWER, None)
        C.push()
        _set(4)
        if not _wait_phase(e, ("suggest",), 15, peak):
            STATE["error"] = "No options were suggested."
            return
        for _ in range(5):
            _feed(peak)
            if _sleep(1.0):
                return
        # 4. try a calming option (one without sound: browsers only play sound after a tap)
        with C.L:
            ex = e.agent.exercises
            calm = [s for s in e.sugg if not s.get("audio") and ex.get(s["id"], {}).get("type") == "calming"]
            if not calm and "breathing" in ex:
                calm = [{"id": "breathing"}]                 # start() also accepts options not in the list
            pick = (calm or [s for s in e.sugg if not s.get("audio")] or e.sugg or [None])[0]
            if pick is None:
                STATE["error"] = "No option to start."
                return
            e.start(pick["id"])
            e.session["secs"] = 40
        _set(5)
        start = peak
        for k in range(42):
            _feed(start - (start - (mu + 2)) * min(1.0, (k + 1) / 32))
            if _sleep(1.0):
                return
            with C.L:
                if e.session and e.session["secs"] - (time.time() - e.session["t0"]) <= 0:
                    break
        # 5. feedback
        _set(6)
        with C.L:
            if e.phase == "running" and e.session:
                e.finish(9)
                e.save()
        for _ in range(6):
            _feed(mu + 1)
            if _sleep(1.0):
                return
        # 6. doctor
        _set(7)
        for _ in range(12):
            _feed(mu + random.uniform(-1, 1))
            if _sleep(1.0):
                return
    except Exception as ex:                       # never break the server
        STATE["error"] = str(ex)[:160]
        import traceback
        traceback.print_exc()
    finally:
        C.STREAM["presenter_learn"] = False
        STATE.update(active=False)
        C.push()


def start():
    with C.L:
        if not (C.ENG["general"].ready or C.active().ready):
            return "Set up a profile first."
    if STATE["active"]:
        return None
    _stop.clear()
    STATE.update(active=True, step=None, caption="Starting the demo…", n=0, t0=time.time(), error=None)
    threading.Thread(target=_run, name="auraloop-presenter", daemon=True).start()
    return None


def stop():
    _stop.set()
    STATE.update(active=False, caption="")
    C.push()
