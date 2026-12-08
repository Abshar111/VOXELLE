"""
clinic.py - the DOCTOR's view of one patient, built from the same live data as the patient app.

Privacy rules (enforced here, the only place the doctor dashboard gets its data from):
  * Never included: chat messages, what the person typed in popups, the companion's replies, the "what I remember"
    notes, onboarding answers, the calculation trace, voice lines, home address, caregiver phone numbers.
  * Self-harm conversations: the doctor sees only that a safety-support screen was shown (date and count),
    never what was said.
  * The patient can switch sharing off in the app (Settings -> "Share my heart data with my doctor"); then this
    module returns only {"shared": False}.

Where every number comes from (shown on the dashboard as a label next to it):
  measured   - straight from the wristband's BPM readings (valid at ~1 reading / 30 s)
  derived    - calculated from those BPM readings (the 8 macro-BPM features, trends, time in range, episodes)
  estimate   - beat-level HRV (RMSSD, SDNN, LF/HF, stress index) rebuilt from BPM; a 30 s band cannot see single
               beats, so these are rough estimates, not clinical HRV
  pseudo     - NOT from this patient: generated from generic/literature datasets (age norms, the older-adult cohort
               model, the sample workout history). Shown only for context and always marked.
"""
import json
import statistics
import time

import core as C
import features as FEAT

PROVENANCE = {
    "measured": "From the wristband's heart-rate readings.",
    "derived": "Calculated from the wristband's heart-rate readings (30 s resolution).",
    "estimate": "Rebuilt from BPM. A 30 s band cannot see single beats, so treat as a rough estimate, not clinical HRV.",
    "pseudo": "Not this patient's data: generated from generic / published datasets for context only.",
}


def _q(sql, args=()):
    try:
        return C.STORE.query(sql, args)
    except Exception:
        return []


def _buckets(pts, t0, t1, step=30.0):
    """Mean BPM per `step` seconds (the band's natural resolution)."""
    out = []
    t = t0
    while t < t1:
        v = [b for x, b in pts if t <= x < t + step]
        out.append((t, sum(v) / len(v) if v else None))
        t += step
    return out


def _macro(pts, now, mu, minutes):
    ser = [b for _, b in _buckets(pts, now - 60 * minutes, now) if b is not None]
    if len(ser) < 2 or not mu:
        return None
    f = FEAT.compute_8_bpm_features(ser, mu, dt_sec=30.0, thresh_offset=5.0)
    f["n_points"] = len(ser)
    return f


def _hourly(now, mode):
    rows = _q("SELECT t, bpm, source FROM readings WHERE t >= ? AND mode = ? ORDER BY t", (now - 86400, mode))
    by = {}
    for t, b, src in rows:
        h = int((t - now) // 3600)
        by.setdefault(h, {"band": [], "other": []})["band" if src == "phone" else "other"].append(b)
    out = []
    for h in range(-24, 0):
        d = by.get(h, {"band": [], "other": []})
        v = d["band"] or d["other"]
        out.append({"h": h, "mean": round(statistics.mean(v), 1) if v else None, "min": min(v) if v else None,
                    "max": max(v) if v else None, "n": len(v), "band": bool(d["band"])})
    return out


def _episodes(now, kind):
    rows = _q("SELECT t, title, data FROM events WHERE kind = 'episode_end' AND engine = ? AND t >= ? ORDER BY t",
              (kind, now - 7 * 86400))
    out = []
    for t, how, data in rows:
        try:
            d = json.loads(data or "{}")
        except ValueError:
            d = {}
        if d.get("kind") not in ("spike", "drop"):
            continue                      # emotional-support chats are conversations, not heart-rate episodes: private
        out.append({"t": t, "type": d.get("kind") or "-", "ended": {
            "resolved": "settled after an option", "normal": "settled on its own", "max_rounds": "still high after options",
            "activity": "explained by activity", "dismissed_fine": "patient said they were fine",
            "dismissed_later": "patient skipped the question", "crisis": "conversation moved to support",
        }.get(how, how.replace("_", " "))})
    return out[-40:]


def _sessions(now, kind):
    rows = _q("SELECT t, exercise, outcome, felt, reward, start_bpm, after_bpm FROM sessions "
              "WHERE engine = ? AND t >= ? ORDER BY t", (kind, now - 30 * 86400))
    return [{"t": t, "option": ex, "outcome": oc, "felt": felt, "reward": round(r or 0, 2),
             "start": round(sb or 0), "after": round(ab or 0)} for t, ex, oc, felt, r, sb, ab in rows][-40:]


def _flags(now, kind, title):
    rows = _q("SELECT t FROM events WHERE kind = 'flag' AND title = ? AND engine = ? AND t >= ?",
              (title, kind, now - 30 * 86400))
    return [r[0] for r in rows]


def _quality(now, mode):
    rows = _q("SELECT t, source FROM readings WHERE t >= ? AND mode = ? ORDER BY t", (now - 3600, mode))
    band = [t for t, s in rows if s == "phone"]
    gaps = [b - a for a, b in zip(band, band[1:])]
    return {"readings_last_hour": len(rows), "from_band_pct": round(100 * len(band) / len(rows)) if rows else 0,
            "median_gap_s": round(statistics.median(gaps), 1) if gaps else None,
            "last_band_reading_s_ago": round(now - band[-1]) if band else None}


def doctor_view():
    now = time.time()
    with C.L:
        engines = [e for e in C.ENG.values() if e.ready]
        if not engines:
            return {"ready": False}
        act = C.active() if C.active().ready else engines[0]
        if not act.shares():
            return {"ready": True, "shared": False, "name": act.name()}
        pts = list(C.STREAM["pts"])
        disp = dict(C.STREAM.get("display") or C.STREAM.get("shared") or {})
        snap = act.snap()
        sports = snap.get("sports") or {}
        p = act.profile or {}
        em = act.em or {}
        th = act.thresholds()
        mu = act.mu
        prio = [{k: r[k] for k in ("id", "label", "p", "n", "control")} for r in snap["prio"] if r["n"] > 0 or r["control"]]
        belief = snap.get("belief")
        warm = act.warm
        mu_hist = snap.get("mu_hist", [])[-120:]
        elder = None
        if act.kind == "elder":
            elder = {"pred": act.pred, "model": C.MODEL.info(),
                     "alerts": [{"t": a["t"], "level": a["level"],
                                 "text": "Safety support shown (conversation private)" if a.get("level") == "support"
                                 else str(a["text"]).split(" Address")[0].split("http")[0][:180]}
                                for a in act.alerts[-20:]],
                     "emergency": bool(act.emergency)}
        live = bool(C.STREAM["last_t"] and now - C.STREAM["last_t"] < 30)
        band_live = now - C.STREAM["ext"] < C.PHONE_HOLD_SECS
    est = set(disp.get("est") or [])
    hrv = {k: {"v": disp.get(k), "src": "pseudo" if k in est else "estimate"}
           for k in ("rmssd", "sdnn", "lfhf", "si", "sampen", "lf", "hf")}
    trend = [[round((t - now) / 60, 1), round(b, 1) if b is not None else None]
             for t, b in _buckets(pts, now - 3600, now)]
    in_range = [b for t, b in pts if t >= now - 3600]
    tir = round(100 * sum(1 for b in in_range if th["low"] <= b <= th["high"]) / len(in_range)) if in_range else None
    safety = _flags(now, act.kind, "safety")
    hist = sports.get("history") or []
    return {
        "ready": True, "shared": True, "generated": now, "provenance": PROVENANCE,
        "presenter": {k: (C.STREAM.get("presenter") or {}).get(k) for k in ("active", "caption", "n", "of")},
        "patient": {"name": act.name(), "kind": act.kind, "age": p.get("age"), "sex": p.get("sex"),
                    "activity": p.get("activity"), "conditions": p.get("conditions") or [], "meds": p.get("meds"),
                    "allergies": p.get("allergies"), "blood": p.get("blood"), "bmi": p.get("bmi")},
        "now": {"bpm": em.get("bpm"), "live": live, "band_connected": band_live, "baseline": round(mu, 1),
                "baseline_sd": round(act.sd(), 1), "learning": warm > 0, "status": act.hr_word(),
                "alert_high": th["high"], "alert_low": th["low"], "stress": em.get("stress")},
        "macro_10min": _macro(pts, now, mu, 10), "macro_60min": _macro(pts, now, mu, 60),
        "trend_60min": trend, "time_in_range_60min": tir, "hourly_24h": _hourly(now, act.kind),
        "baseline_history": mu_hist,
        "episodes_7d": _episodes(now, act.kind),
        "likely_triggers": belief,
        "interventions": prio, "sessions_30d": _sessions(now, act.kind),
        "hrv": hrv,
        "safety": {"support_shown_30d": len(safety), "last": max(safety) if safety else None,
                   "note": "Only the fact that support was shown is shared. The conversation itself is private."},
        "symptom_flags_30d": len(_flags(now, act.kind, "symptom")),
        "sports": {"rest": sports.get("rest"), "hrmax": sports.get("hrmax"), "zones": sports.get("zones"),
                   "load": sports.get("load"), "rest_trend": sports.get("rest_trend"), "rest_log": sports.get("rest_log"),
                   "history": hist, "any_simulated": any(w.get("simulated") for w in hist)},
        "elder": elder,
        "quality": {**_quality(now, act.kind), "signal": sports.get("quality")},
    }
