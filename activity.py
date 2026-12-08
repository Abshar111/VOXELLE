"""
activity.py - turn ANY activity the user types ("badminton", "garba", "carrying groceries upstairs") into
workout settings AuraLoop can coach with.

  profile_activity("badminton", llm_fn) -> {
      name, category, met, target_zones [lo, hi], pattern "steady"|"intermittent", tips [..], caution, source }

How:
  1. If an LLM key is set (Gemini, Groq, ...), it is asked for a small JSON description of the activity.
     The answer is checked and clipped to safe ranges (zones 1-5, MET 1.5-14) so a bad answer cannot break anything.
  2. Otherwise (or if the LLM fails) a built-in table of common activities is used, with MET values taken from
     the Compendium of Physical Activities (Ainsworth et al., 2011). Unknown activities get moderate defaults.
MET is a population average ("estimate"), not measured on the person; calories shown from it are labelled so.

Used by core.start_workout: the target zones drive the coach when the goal is "Auto", "intermittent"
activities skip the cardiac-drift measure (drift only means something in steady exercise).
"""
import json
import re

CATEGORIES = ("endurance", "intervals", "strength", "sport", "dance", "mind_body", "daily")

# keyword(s), category, MET, zones, pattern, tips (Compendium of Physical Activities 2011 MET values)
TABLE = [
    (("yoga", "stretch"), "mind_body", 2.5, (1, 2), "steady", ["Breathe slowly through the nose.", "Hold poses without forcing them."]),
    (("pilates",), "mind_body", 3.0, (1, 2), "steady", ["Move with control, not speed.", "Keep breathing during holds."]),
    (("tai chi", "qigong"), "mind_body", 3.0, (1, 2), "steady", ["Let your breathing set the pace."]),
    (("meditat", "breath"), "mind_body", 1.5, (1, 1), "steady", ["Sit comfortably; your heart rate should drift down."]),
    (("swim",), "endurance", 7.0, (2, 4), "steady", ["Stay hydrated even in the pool.", "Count strokes to keep a steady pace."]),
    (("hik", "trek"), "endurance", 6.0, (2, 3), "steady", ["Slow down on steep climbs to stay in zone 2-3.", "Carry water."]),
    (("stair", "steps"), "endurance", 8.0, (3, 4), "steady", ["Use the railing if you feel unsteady.", "Slow down if you can't talk."]),
    (("row", "erg"), "endurance", 7.0, (2, 4), "steady", ["Push with your legs first, then pull with the arms."]),
    (("elliptical", "cross trainer", "crosstrainer"), "endurance", 5.0, (2, 3), "steady", ["Keep a steady rhythm."]),
    (("skip", "jump rope", "rope"), "intervals", 11.0, (3, 5), "intermittent", ["Short rounds with rests work best.", "Land softly on the balls of your feet."]),
    (("hiit", "tabata", "circuit", "burpee", "crossfit"), "intervals", 8.0, (3, 5), "intermittent", ["Rest fully between rounds.", "Stop if you feel dizzy or sick."]),
    (("box", "kickbox", "martial", "karate", "taekwondo"), "intervals", 7.8, (3, 5), "intermittent", ["Breathe out on each punch.", "Keep rounds short."]),
    (("football", "soccer", "futsal"), "sport", 7.0, (2, 4), "intermittent", ["Sprints push you to zone 4-5; recover while jogging."]),
    (("basketball",), "sport", 6.5, (2, 4), "intermittent", ["Use time-outs to bring your heart rate down."]),
    (("badminton",), "sport", 5.5, (2, 4), "intermittent", ["Stay light on your feet between rallies."]),
    (("tennis", "squash", "pickleball"), "sport", 7.3, (2, 4), "intermittent", ["Recover between points with slow breaths."]),
    (("cricket",), "sport", 4.8, (1, 3), "intermittent", ["Long fielding spells are light; sprints between wickets are hard."]),
    (("kabaddi", "kho"), "sport", 7.5, (3, 5), "intermittent", ["Raids are maximal efforts: rest well after each."]),
    (("volleyball",), "sport", 4.0, (2, 3), "intermittent", ["Jumping bursts are short; recover between rallies."]),
    (("table tennis", "ping pong"), "sport", 4.0, (1, 3), "intermittent", ["Stay relaxed in the shoulders."]),
    (("garba", "dandiya", "bhangra", "zumba", "aerobic"), "dance", 6.5, (3, 4), "intermittent", ["Keep sipping water between songs.", "Lower the arm moves to slow down."]),
    (("danc", "salsa", "hip hop", "bharatanatyam", "kathak"), "dance", 5.0, (2, 4), "intermittent", ["Take a break between songs if you can't talk."]),
    (("weight", "gym", "lift", "squat", "deadlift", "bench", "push", "pull up", "pullup", "strength"), "strength", 5.0, (2, 4), "intermittent",
     ["Heart rate rises during sets and falls between them: that is normal.", "Breathe out as you lift; don't hold your breath."]),
    (("garden", "lawn", "dig"), "daily", 3.8, (1, 3), "steady", ["Bend your knees when lifting."]),
    (("clean", "housework", "mop", "sweep", "chores"), "daily", 3.3, (1, 2), "steady", ["Light activity still counts."]),
    (("carry", "groceries", "shopping"), "daily", 4.0, (1, 3), "intermittent", ["Split heavy loads into two hands."]),
    (("cycl", "bike", "spin"), "endurance", 7.0, (2, 4), "steady", ["Keep a cadence you can hold."]),
    (("jog", "run", "sprint"), "endurance", 9.0, (2, 4), "steady", ["Start slowly for the first 5 minutes."]),
    (("walk",), "endurance", 3.5, (1, 3), "steady", ["Swing your arms to pick up the pace."]),
]
DEFAULT = ("daily", 4.5, (2, 3), "steady", ["Go at a pace where you can still talk in short sentences."])

PROMPT = """You describe a physical activity for a heart-rate coaching app. Return ONLY JSON:
{"name": short clean name (max 30 chars),
 "category": one of "endurance","intervals","strength","sport","dance","mind_body","daily",
 "met": typical MET value (number 1.5-14, Compendium of Physical Activities style),
 "target_zones": [lowest, highest] typical heart-rate zones (1-5, Karvonen % of heart-rate reserve: Z1 50-60, Z2 60-70, Z3 70-80, Z4 80-90, Z5 90-100),
 "pattern": "steady" (continuous effort) or "intermittent" (bursts and rests),
 "tips": 2 short practical coaching tips (max 90 chars each),
 "caution": one short safety note or ""}
If the text is not a physical activity, use category "daily", met 2, target_zones [1,2]."""


def _clip(v, lo, hi, d):
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return d


def rules(name):
    low = (name or "").lower()
    for keys, cat, met, z, pat, tips in TABLE:
        if any(k in low for k in keys):
            return {"name": name.strip()[:30] or "Activity", "category": cat, "met": met, "target_zones": list(z),
                    "pattern": pat, "tips": tips[:2], "caution": "", "source": "rules"}
    cat, met, z, pat, tips = DEFAULT
    return {"name": name.strip()[:30] or "Activity", "category": cat, "met": met, "target_zones": list(z), "pattern": pat,
            "tips": tips, "caution": "", "source": "rules"}


def validate(raw, name):
    base = rules(name)
    if not isinstance(raw, dict):
        return base
    z = raw.get("target_zones") or base["target_zones"]
    try:
        lo, hi = int(round(float(z[0]))), int(round(float(z[-1])))
    except (TypeError, ValueError, IndexError):
        lo, hi = base["target_zones"]
    lo, hi = max(1, min(5, lo)), max(1, min(5, hi))
    if lo > hi:
        lo, hi = hi, lo
    tips = [str(t)[:120] for t in (raw.get("tips") or []) if str(t).strip()][:3] or base["tips"]
    return {"name": str(raw.get("name") or name).strip()[:30] or base["name"],
            "category": raw.get("category") if raw.get("category") in CATEGORIES else base["category"],
            "met": round(_clip(raw.get("met"), 1.5, 14.0, base["met"]), 1), "target_zones": [lo, hi],
            "pattern": raw.get("pattern") if raw.get("pattern") in ("steady", "intermittent") else base["pattern"],
            "tips": tips, "caution": str(raw.get("caution") or "")[:160], "source": "ai"}


def profile_activity(name, llm_fn=None):
    """llm_fn(system, user) -> text. Never raises: falls back to the built-in table."""
    name = re.sub(r"\s+", " ", str(name or "")).strip()[:60]
    if not name:
        return rules("Activity")
    if llm_fn is not None:
        try:
            txt = llm_fn(PROMPT, f"<activity>{name}</activity>")
            m = re.search(r"\{.*\}", txt or "", re.S)
            if m:
                return validate(json.loads(m.group(0)), name)
        except Exception:
            pass
    return rules(name)


def keytel_kcal_per_min(hr, age, weight, female):
    """Calories per minute from heart rate (Keytel et al., 2005). Valid roughly for HR 90-150 during exercise."""
    if not (hr and age and weight):
        return None
    if female:
        k = (-20.4022 + 0.4472 * hr - 0.1263 * weight + 0.074 * age) / 4.184
    else:
        k = (-55.0969 + 0.6309 * hr + 0.1988 * weight + 0.2017 * age) / 4.184
    return max(0.0, k)


def met_kcal(met, weight, minutes):
    """Population estimate: kcal = MET x 3.5 x kg / 200 per minute."""
    if not (met and weight):
        return None
    return met * 3.5 * weight / 200.0 * minutes
