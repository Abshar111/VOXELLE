"""
Onboarding profile -> personalised AuraLoop.

Flow:
  1. User fills a profile (gender optional, activity level, what relaxes them, what makes them happy).
  2. make_plan(): an LLM PROPOSES personal exercises. Code VALIDATES them (whitelist, safety, caps).
     If there is no LLM or its output is bad, rule-based fallback is used.
  3. apply_profile(): sets personal cut-offs, registers the personal exercises (weak cold-start
     tables), adds a control exercise, and boosts the user's own relaxers slightly in the bandit.
  4. effectiveness_report(): checks, from the logged sessions, whether each exercise really works.
"""
import json
import random
import re
from dataclasses import dataclass, field

import auraloop as A

ACTIVITY_LEVELS = ["sedentary", "light", "moderate", "active", "athlete"]

# Fitter people recover faster, so 'fast' is a higher bar for them. Sedentary people
# get a lower bar so their normal recovery is not called 'slow'.
CUTS_BY_ACTIVITY = {
    "sedentary": {"act_fast": 0.60, "act_mod": 0.30},
    "light":     {"act_fast": 0.65, "act_mod": 0.35},
    "moderate":  {"act_fast": 0.70, "act_mod": 0.40},
    "active":    {"act_fast": 0.75, "act_mod": 0.45},
    "athlete":   {"act_fast": 0.78, "act_mod": 0.48},
}

MAX_CUSTOM = 3
FORBIDDEN = ["alcohol", "fast for", "fasting", "hold your breath", "breath-hold", "cold plunge",
             "ice bath", "pills", "medication", "supplement", "drug", "smoke", "cigarette",
             "sauna", "extreme", "until exhausted", "all-out", "no water"]
HEALTH_RED_FLAGS = ["heart", "arrhythmia", "pacemaker", "chest pain", "asthma attack",
                    "epilepsy", "fainting", "pregnan"]


@dataclass
class UserProfile:
    name: str = ""
    gender: str = ""                      # optional; NOT used in the maths (see notes)
    age: int = 0                          # optional
    activity_level: str = "moderate"
    relaxers: list = field(default_factory=list)       # "what makes me relax"
    happy_triggers: list = field(default_factory=list) # "what makes me happy"
    health_notes: str = ""

    def has_red_flag(self):
        t = self.health_notes.lower()
        return any(w in t for w in HEALTH_RED_FLAGS)


# ---------------------------------------------------------------------------
# Built-in solutions the user's own words can boost (see A.EXERCISES), plus a catalog of
# extra personal ones for things the built-in menu does not cover.
BUILTIN_KEYWORDS = {
    "breathing": ["breath", "pranayama", "inhale"],
    "music": ["music", "song", "listen", "playlist", "lofi", "piano"],
    "journaling": ["journal", "write", "diary"],
    "social_call": ["friend", "family", "talk", "call", "chat", "mom", "dad"],
    "cold_water_sip": ["cold water", "ice water", "sip"],
    "face_splash": ["splash", "wash face", "cold face"],
    "stretching": ["stretch", "yoga"],
    "easy_walk": ["walk", "nature", "outside", "garden"],
    "pmr": ["massage", "muscle"],
    "grounding": ["mindful", "meditat"],
    "rest_eyes_closed": ["rest", "nap", "meditat"],
}

# Catalog used by the rule-based fallback. Each entry: keywords, name, instruction, template
# ---------------------------------------------------------------------------
CATALOG = [
    (["pet", "dog", "cat"], "pet_time",
     "Spend 5 minutes calmly with your pet.", "breathing"),
    (["meditat", "mindful", "pray"], "meditation",
     "Sit quietly and follow your breath or a guided meditation for 5 minutes.", "breathing"),
    (["tea", "herbal"], "herbal_tea",
     "Sip a warm caffeine-free tea slowly for 5 minutes.", "water"),
    (["dance"], "dance_song",
     "Dance to one favourite song (about 3 minutes), then rest.", "activity"),
    (["shower", "bath"], "warm_shower",
     "Take a quick warm or cool shower for about 3 minutes to reset.", "breathing"),
    (["sketch", "draw", "doodle", "paint"], "sketching",
     "Doodle or sketch freely on paper for 3 minutes.", "breathing"),
    (["pushup", "push-up", "push up"], "pushups",
     "Do 15-20 pushups or wall pushups, then sit quietly for 60 seconds.", "activity"),
]

# weak control: sitting quietly. Used to check that things work better than doing nothing.
CONTROL_NAME = "quiet_rest"
CONTROL_SPEC = {"type": "calming", "control": True,
                "label": "Sit quietly, eyes open or closed, for 5 minutes (control)"}
CONTROL_TABLE = {   # outcomes: vagal_shift, blunted_drop, volume_recovery, none (same as calming exercises)
    "stress":      {"vagal_shift": .30, "blunted_drop": .35, "volume_recovery": .10, "none": .25},
    "caffeine":    {"vagal_shift": .08, "blunted_drop": .40, "volume_recovery": .07, "none": .45},
    "sleep_debt":  {"vagal_shift": .20, "blunted_drop": .35, "volume_recovery": .10, "none": .35},
    "dehydration": {"vagal_shift": .10, "blunted_drop": .35, "volume_recovery": .15, "none": .40},
}

def dampen(table, w=0.5):
    """Blend a table with 'no information' (uniform). Unproven exercises start as weak evidence."""
    out = {}
    for h, row in table.items():
        u = 1 / len(row)
        out[h] = {o: w * p + (1 - w) * u for o, p in row.items()}
    return out


# ---------------------------------------------------------------------------
# LLM step (proposal) + validation (code has the last word)
# ---------------------------------------------------------------------------
def build_llm_prompt(profile):
    return f"""You help personalise a wellness experiment app. Based ONLY on the profile, propose
up to {MAX_CUSTOM} short, safe, enjoyable activities this person could use to relax.

Profile:
- activity level: {profile.activity_level}
- things that relax them: {profile.relaxers}
- things that make them happy: {profile.happy_triggers}
- health notes: {profile.health_notes or "none"}

Rules:
- Each activity must take 2-10 minutes and be doable sitting or standing.
- No medication, supplements, alcohol, fasting, breath-holding, extreme heat/cold, or intense exercise.
- Choose "template" from: breathing (calming activity), water (drink-based), activity (mild exercise).
- Return ONLY JSON, no other text:
{{"exercises": [{{"name": "snake_case", "instruction": "one sentence", "template": "breathing", "duration": 300}}]}}"""


def validate_llm_plan(raw, profile):
    """Accept only well-formed, safe proposals. Returns (list_of_exercises, warnings)."""
    warnings = []
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        items = data["exercises"]
    except Exception:
        return [], ["LLM output was not valid JSON; using rule-based plan"]
    allow_active = profile.activity_level != "sedentary" and not profile.has_red_flag()
    good = []
    for it in items[:MAX_CUSTOM + 2]:
        try:
            name = str(it["name"]).strip().lower()
            instr = str(it["instruction"]).strip()
            template = it["template"]
            duration = int(it.get("duration", 300))
        except Exception:
            warnings.append("skipped a malformed item")
            continue
        if not re.fullmatch(r"[a-z_]{3,20}", name) or name in A.EXERCISES or name == CONTROL_NAME:
            warnings.append(f"skipped bad/duplicate name: {name}")
        elif template not in ("breathing", "water", "activity"):
            warnings.append(f"skipped {name}: unknown template")
        elif template == "activity" and not allow_active:
            warnings.append(f"skipped {name}: not allowed for this user")
        elif len(instr) > 200 or any(w in instr.lower() for w in FORBIDDEN):
            warnings.append(f"skipped {name}: unsafe or too long")
        else:
            good.append({"name": name, "instruction": instr, "template": template,
                         "duration": min(max(duration, 30), 900)})
        if len(good) == MAX_CUSTOM:
            break
    return good, warnings


def rule_based_exercises(profile):
    text = " ".join(profile.relaxers + profile.happy_triggers).lower()
    allow_active = profile.activity_level != "sedentary" and not profile.has_red_flag()
    out = []
    for words, name, instr, template in CATALOG:
        if any(w in text for w in words):
            if template == "activity" and not allow_active:
                continue
            out.append({"name": name, "instruction": instr, "template": template, "duration": 300})
        if len(out) == MAX_CUSTOM:
            break
    return out


def exercises_to_remove(profile):
    if profile.has_red_flag():          # no exertion, no cold-water shock
        return [e for e, sp in A.EXERCISES.items()
                if sp["type"] == "activating" or e == "face_splash"]
    if profile.activity_level == "sedentary":   # keep only the gentle option
        return ["activity", "brisk_walk"]
    return []


def make_plan(profile, llm_fn=None):
    """llm_fn(prompt) -> JSON string. Optional."""
    warnings, exercises, source = [], [], "rules"
    if llm_fn:
        try:
            exercises, w = validate_llm_plan(llm_fn(build_llm_prompt(profile)), profile)
            warnings += w
            source = "llm" if exercises else "rules"
        except Exception as e:
            warnings.append(f"LLM call failed: {e}")
    if not exercises:
        exercises = rule_based_exercises(profile)
    if profile.has_red_flag():
        warnings.append("Health note flagged: exertion exercises removed, see a doctor before exercise.")
    return {"cuts": dict(CUTS_BY_ACTIVITY[profile.activity_level]),
            "custom": exercises, "remove": exercises_to_remove(profile),
            "source": source, "warnings": warnings}


# ---------------------------------------------------------------------------
# Apply the plan to the engine
# ---------------------------------------------------------------------------
def apply_profile(agent, profile, plan):
    agent.cuts.update(plan["cuts"])
    for e in plan.get("remove", []):
        agent.remove_exercise(e)
    text = " ".join(profile.relaxers + profile.happy_triggers).lower()
    for e, words in BUILTIN_KEYWORDS.items():     # the user's own relaxers get a small head start
        if e in agent.exercises and any(w in text for w in words):
            agent.bandit[e] = {"win": 2, "loss": 1}
    for ex in plan["custom"]:
        tpl = ex["template"]
        kind = A.EXERCISES[tpl]["type"]
        spec = {"type": kind, "label": ex["instruction"], "custom": True,
                "duration": ex["duration"]}
        # weak cold-start table (copy of the template, dampened) and a small
        # optimistic nudge in the bandit because the USER said it relaxes them
        agent.add_exercise(ex["name"], spec, dampen(A.LIKELIHOODS[tpl]),
                           conf=3, bandit_prior=(2, 1))
    agent.add_exercise(CONTROL_NAME, CONTROL_SPEC, dampen(CONTROL_TABLE, 0.8), conf=3)
    return agent


def build_personal_agent(profile, prior, llm_fn=None, **kw):
    plan = make_plan(profile, llm_fn)
    agent = A.AuraLoop(prior, cuts=plan["cuts"], **kw)
    apply_profile(agent, profile, plan)
    return agent, plan


# ---------------------------------------------------------------------------
# "Is it actually working?"
# ---------------------------------------------------------------------------
def prob_better_than(wins, losses, p0=0.5, n=4000, seed=0):
    """P(true success rate > p0) under a Beta(1+wins, 1+losses) belief."""
    rng = random.Random(seed)
    return sum(rng.betavariate(1 + wins, 1 + losses) > p0 for _ in range(n)) / n


def effectiveness_report(agent, min_sessions=3):
    by = {}
    for e in agent.log:
        by.setdefault(e["exercise"], []).append(e["reward"])
    control = [name for name, sp in agent.exercises.items() if sp.get("control")]
    ctrl_mean = None
    if control and by.get(control[0]):
        ctrl_mean = sum(by[control[0]]) / len(by[control[0]])

    rows = {}
    for ex, rs in by.items():
        if agent.exercises.get(ex, {}).get("control"):
            continue
        n, mean = len(rs), sum(rs) / len(rs)
        wins = sum(r > 0.5 for r in rs)
        p_good = prob_better_than(wins, n - wins)
        if n < min_sessions:
            verdict = "too early"
        elif p_good <= 0.30:
            verdict = "not working"
        elif p_good >= 0.85 and ctrl_mean is not None and mean - ctrl_mean >= 0.10:
            verdict = "working (beats the control)"
        elif p_good >= 0.85 and ctrl_mean is None:
            verdict = "promising (no control data yet)"
        elif p_good >= 0.85:
            verdict = "good, but not clearly better than doing nothing"
        else:
            verdict = "unclear"
        rows[ex] = {"sessions": n, "mean_reward": round(mean, 2),
                    "P(success>50%)": round(p_good, 2), "verdict": verdict}

    allr = [e["reward"] for e in agent.log if not agent.exercises.get(e["exercise"], {}).get("control")]
    trend = None
    if len(allr) >= 6:
        k = len(allr) // 2
        trend = round(sum(allr[k:]) / (len(allr) - k) - sum(allr[:k]) / k, 2)
    return {"per_exercise": rows,
            "control_mean_reward": None if ctrl_mean is None else round(ctrl_mean, 2),
            "overall_trend_second_half_minus_first": trend}


def print_report(rep):
    print("\nEFFECTIVENESS REPORT")
    for ex, r in rep["per_exercise"].items():
        print(f"  {ex:<12} n={r['sessions']}  mean reward={r['mean_reward']}  "
              f"P(works)={r['P(success>50%)']}  -> {r['verdict']}")
    print("  control mean reward:", rep["control_mean_reward"])
    print("  overall trend:", rep["overall_trend_second_half_minus_first"])


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    p = UserProfile(name="Asha", gender="female", activity_level="light",
                    relaxers=["listening to music", "talking to my sister", "evening walk"],
                    happy_triggers=["my dog", "dancing"])
    prior = A.chat_to_prior("a bit tired, had two coffees")
    agent, plan = build_personal_agent(p, prior, seed=3)
    print("plan source:", plan["source"], "| cuts:", plan["cuts"])
    print("personal exercises:", [e["name"] for e in plan["custom"]])
    print("menu:", list(agent.exercises))

    # simulated user for whom music really works and sitting quietly doesn't
    user = A.SimulatedUser("stress", seed=3, custom={
        "music": {"kind": "calming", "row": {"big": .70, "small": .25, "none": .05}},
        "pet_time": {"kind": "calming", "row": {"big": .15, "small": .40, "none": .45}},
        "easy_walk": {"kind": "calming", "row": {"big": .15, "small": .40, "none": .45}},
        "dance_song": {"kind": "activating", "row": {"fast": .3, "moderate": .4, "slow": .3}},
        "quiet_rest": {"kind": "calming", "row": {"big": .05, "small": .30, "none": .65}},
    })
    for _ in range(16):
        ex = agent.pick_exercise()
        hr, felt = user.run(ex)
        agent.process_response(ex, hr, felt)
    A.print_belief(agent.belief, "Final beliefs")
    print_report(effectiveness_report(agent))
