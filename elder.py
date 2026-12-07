"""
elder.py - Elder-care tab: older-adult dataset, Bayesian baseline model, gentle solution menu, triage.

DATA
  1) data/elder_cohort_real.csv   - written by fetch_elder_dataset.py from PhysioNet "Autonomic Aging"
                                    (Schumann & Baer 2022, 1,121 healthy volunteers aged 18-92; we keep 60+).
                                    Used automatically when present (>= 30 rows).
  2) data/elder_cohort_literature.csv - otherwise, a synthetic cohort generated from published population
                                    statistics for adults 60+ (resting HR from the Canadian Health Measures
                                    Survey 60-79 y: mean ~66, 5th-95th pct ~50-86 bpm; HRV age regressions
                                    from Choi et al. 2020; RMSSD level and U-shape from Almeida-Santos 2016 and
                                    Holter reference data). Effect sizes for activity level and beta-blockers
                                    are stated assumptions (see GEN dict) and are easy to edit.

MODEL  (the "trained ML")
  Bayesian linear regression with a conjugate Normal-Inverse-Gamma prior, trained per target:
     resting HR, ln RMSSD, ln LF, ln HF   ~  age, sex, activity, beta-blocker, hypertension, BMI
  Literature-informed priors on coefficients mean that features missing from the real dataset
  (activity, medicines) still get sensible effects with honest uncertainty.
  Output for a new user = predictive mean AND predictive SD -> the prior for the personal baseline,
  which the server then updates live with calm readings (Normal-Normal Bayes with process noise).
"""
import csv
import json
import math
import os
import random

import numpy as np

import auraloop as A
import personalize as P

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REAL_CSV = os.path.join(DATA, "elder_cohort_real.csv")
LIT_CSV = os.path.join(DATA, "elder_cohort_literature.csv")
MODEL_JSON = os.path.join(DATA, "elder_model.json")

ACTIVITY = ["sedentary", "light", "moderate", "active"]
FEATURES = ["intercept", "age10", "female", "sedentary", "light", "active", "beta_blocker", "hypertension", "bmi5"]
TARGETS = ["rhr", "ln_rmssd", "ln_lf", "ln_hf"]

# Generator effect sizes (bpm). Anchors: CHMS 60-79 y mean ~66 bpm, SD ~10.
GEN = {"rhr0": 66.0, "age_per_yr": 0.08, "female": 1.5, "sedentary": 4.0, "light": 1.5, "active": -5.0,
       "beta_blocker": -8.0, "hypertension": 1.0, "bmi_per_unit": 0.3, "noise": 8.5}

# Literature-informed prior means / SDs for coefficients (same order as FEATURES), per target.
PRIORS = {
    "rhr":      ([66, 0.8, 1.5, 4, 1.5, -5, -8, 1, 1.5], [15, 2, 3, 3, 3, 3, 3, 3, 2]),
    "ln_rmssd": ([3.1, 0.0, 0.0, -0.08, -0.03, 0.1, 0.1, -0.05, -0.03], [1.0, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]),
    "ln_lf":    ([3.67, -0.47, 0, -0.1, 0, 0.1, 0, 0, 0], [1.5, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]),
    "ln_hf":    ([3.91, -0.39, 0, -0.1, 0, 0.1, 0, 0, 0], [1.5, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]),
}
SIGMA_GUESS = {"rhr": 8.5, "ln_rmssd": 0.45, "ln_lf": 1.0, "ln_hf": 1.0}


# --------------------------------------------------------------------------- dataset
def literature_cohort(n=3000, seed=7):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        u = rng.random()
        age = rng.uniform(60, 75) if u < .6 else rng.uniform(75, 85) if u < .9 else rng.uniform(85, 92)
        female = 1 if rng.random() < .55 else 0
        act = rng.choices(ACTIVITY, [.35, .35, .22, .08])[0]
        bb = 1 if rng.random() < .20 else 0
        htn = 1 if rng.random() < .55 else 0
        bmi = min(max(rng.gauss(25.5, 4.0), 16), 45)
        rhr = (GEN["rhr0"] + GEN["age_per_yr"] * (age - 70) + GEN["female"] * female + GEN.get(act, 0.0)
               + GEN["beta_blocker"] * bb + GEN["hypertension"] * htn + GEN["bmi_per_unit"] * (bmi - 25.5)
               + rng.gauss(0, GEN["noise"]))
        rhr = min(max(rhr, 40), 115)
        ln_rmssd = (math.log(22) + 0.0006 * (age - 65) ** 2 - 0.015 * (rhr - 66)
                    + {"active": .10, "sedentary": -.08}.get(act, 0) + .10 * bb + rng.gauss(0, .45))
        sdnn = max(5.0, (-0.502 * age + 53.907) * math.exp(rng.gauss(0, .35)))
        ln_lf = -0.047 * age + 7.197 + rng.gauss(0, 1.0)
        ln_hf = -0.039 * age + 6.833 + rng.gauss(0, 1.0)
        rows.append({"age": round(age, 1), "female": female, "activity": act, "beta_blocker": bb,
                     "hypertension": htn, "bmi": round(bmi, 1), "rhr": round(rhr, 1),
                     "ln_rmssd": round(ln_rmssd, 3), "sdnn": round(sdnn, 1), "ln_lf": round(ln_lf, 3),
                     "ln_hf": round(ln_hf, 3), "source": "literature"})
    return rows


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_cohort():
    if os.path.exists(REAL_CSV):
        rows = [r for r in read_csv(REAL_CSV) if _f(r.get("age"), 0) >= 60]
        if len(rows) >= 30:
            return rows, "PhysioNet Autonomic Aging (real, age 60+)"
    if not os.path.exists(LIT_CSV):
        write_csv(LIT_CSV, literature_cohort())
    return read_csv(LIT_CSV), "literature-calibrated synthetic cohort (age 60-92)"


def _f(v, default=None):
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def featurize(r):
    act = str(r.get("activity") or "moderate").lower()
    return np.array([1.0, (_f(r.get("age"), 72) - 75) / 10.0, _f(r.get("female"), 0),
                     float(act == "sedentary"), float(act == "light"), float(act == "active"),
                     _f(r.get("beta_blocker"), 0), _f(r.get("hypertension"), 0),
                     (_f(r.get("bmi"), 25.5) - 25.0) / 5.0])


# --------------------------------------------------------------------------- Bayesian regression
class BayesLinReg:
    """y = X b + e,  b | s2 ~ N(m0, s2 V0),  s2 ~ InvGamma(a0, b0)  (conjugate NIG)."""

    def fit(self, X, y, m0, sd0, sigma_guess):
        V0 = np.diag((np.asarray(sd0, float) / sigma_guess) ** 2)
        V0i = np.linalg.inv(V0)
        m0 = np.asarray(m0, float)
        a0, b0 = 3.0, 2.0 * sigma_guess ** 2
        Vn = np.linalg.inv(V0i + X.T @ X)
        mn = Vn @ (V0i @ m0 + X.T @ y)
        an = a0 + len(y) / 2.0
        bn = b0 + 0.5 * float(y @ y + m0 @ V0i @ m0 - mn @ np.linalg.inv(Vn) @ mn)
        self.mn, self.Vn, self.an, self.bn = mn, Vn, an, max(bn, 1e-6)
        return self

    def predict(self, x):
        mean = float(x @ self.mn)
        s2 = self.bn / self.an * (1.0 + float(x @ self.Vn @ x))
        dof = 2 * self.an
        var = s2 * dof / (dof - 2) if dof > 2 else s2
        return mean, math.sqrt(var)

    def to_dict(self):
        return {"mn": self.mn.tolist(), "Vn": self.Vn.tolist(), "an": self.an, "bn": self.bn}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.mn, m.Vn, m.an, m.bn = np.array(d["mn"]), np.array(d["Vn"]), d["an"], d["bn"]
        return m


class ElderBaselineModel:
    def train(self, rows, source, seed=0):
        rng = random.Random(seed)
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        cut = int(.8 * len(idx))
        X = np.array([featurize(rows[i]) for i in idx])
        self.models, self.metrics = {}, {}
        for tgt in TARGETS:
            y = np.array([_f(rows[i].get(tgt), np.nan) for i in idx])
            ok = ~np.isnan(y)
            tr = np.zeros(len(idx), bool)
            tr[:cut] = True
            m0, sd0 = PRIORS[tgt]
            if (ok & tr).sum() < 10:
                continue
            hold = BayesLinReg().fit(X[ok & tr], y[ok & tr], m0, sd0, SIGMA_GUESS[tgt])
            te = ok & ~tr
            pred = X[te] @ hold.mn
            rmse = float(np.sqrt(np.mean((y[te] - pred) ** 2))) if te.sum() else None
            r2 = float(1 - np.sum((y[te] - pred) ** 2) / np.sum((y[te] - y[te].mean()) ** 2)) if te.sum() > 2 else None
            cover = None
            if te.sum():
                sds = np.array([hold.predict(x)[1] for x in X[te]])
                cover = float(np.mean(np.abs(y[te] - pred) <= 1.96 * sds))
            self.models[tgt] = BayesLinReg().fit(X[ok], y[ok], m0, sd0, SIGMA_GUESS[tgt])   # refit on all
            self.metrics[tgt] = {"n": int(ok.sum()), "holdout_rmse": rmse, "holdout_r2": r2,
                                 "coverage_95": cover}
        self.source = source
        self.n = len(rows)
        return self

    def predict(self, profile):
        x = featurize(profile)
        out = {}
        for tgt, m in self.models.items():
            out[tgt] = m.predict(x)
        rhr, rhr_sd = out.get("rhr", (66.0, 10.0))
        res = {"rhr": round(rhr, 1), "rhr_sd": round(rhr_sd, 1)}
        for tgt in ("ln_rmssd", "ln_lf", "ln_hf"):
            if tgt in out:
                mu, sd = out[tgt]
                res[tgt[3:]] = round(math.exp(mu), 1)
                res[tgt[3:] + "_range"] = [round(math.exp(mu - 1.28 * sd), 1), round(math.exp(mu + 1.28 * sd), 1)]
        res["coef_rhr"] = dict(zip(FEATURES, [round(float(v), 2) for v in self.models["rhr"].mn]))
        return res

    def info(self):
        return {"source": self.source, "n": self.n, "metrics": self.metrics}

    def save(self, path=MODEL_JSON):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"source": self.source, "n": self.n, "metrics": self.metrics,
                       "models": {k: m.to_dict() for k, m in self.models.items()}}, f)

    @classmethod
    def load(cls, path=MODEL_JSON):
        with open(path) as f:
            d = json.load(f)
        m = cls()
        m.source, m.n, m.metrics = d["source"], d["n"], d["metrics"]
        m.models = {k: BayesLinReg.from_dict(v) for k, v in d["models"].items()}
        return m


def get_model(retrain=False):
    rows, source = load_cohort()
    if not retrain and os.path.exists(MODEL_JSON):
        try:
            m = ElderBaselineModel.load()
            if m.source == source and m.n == len(rows):
                return m
        except Exception:
            pass
    m = ElderBaselineModel().train(rows, source)
    m.save()
    return m


# --------------------------------------------------------------------------- gentle solution menu
ELDER_KEEP = ["breathing", "water", "sleep", "grounding", "pmr", "music", "social_call", "journaling",
              "stretching", "rest_eyes_closed", "cool_down_rest", "electrolyte", "alpha_10hz", "theta_6hz", "tone_432hz"]
ELDER_LABELS = {
    "breathing": "Seated slow breathing, in for 4 and out for 6. I'll count with you",
    "water": "Sip a glass of water slowly while sitting down",
    "sleep": "Lie down and rest with eyes closed for 20 minutes",
    "grounding": "Sitting down, name 5 things you see, 4 you can touch, 3 you hear",
    "pmr": "Seated: gently squeeze your hands and shoulders for 5 s, then let go. Repeat 5 times",
    "music": "Sit back and listen to a favourite calm song or bhajan",
    "social_call": "Call or video-chat a family member or friend for a few minutes",
    "journaling": "Write down or say aloud what is on your mind",
    "stretching": "Seated gentle stretches: neck rolls, shoulder shrugs, ankle circles",
    "rest_eyes_closed": "Recline in a comfortable chair, eyes closed, for 10 minutes",
    "cool_down_rest": "Move to a cool, shaded room and sit for 5 minutes",
    "electrolyte": "Sip an ORS or electrolyte drink slowly, seated (if your doctor allows)",
    "alpha_10hz": "Sit back with headphones and listen to a calm 10 Hz alpha sound",
    "theta_6hz": "Sit back with headphones and listen to a slow 6 Hz theta sound",
    "tone_432hz": "Sit back and listen to a soft 432 Hz tone, breathing with it",
}
ELDER_EXTRA = [
    ("prayer_or_chant", "Sit comfortably and quietly say a prayer, chant or bhajan you love", "breathing", 300,
     ["pray", "god", "bhajan", "chant", "temple", "mantra", "puja"]),
    ("family_photos", "Look through family photos or a favourite album, seated", "breathing", 300,
     ["family", "grand", "photo", "children", "son", "daughter"]),
    ("legs_up_rest", "Lie down and rest your legs on a pillow (good for low pulse or dizziness)", "water", 300,
     []),
]
FLUID_RESTRICT_WORDS = ["heart failure", "kidney", "dialysis", "fluid restrict"]


def elder_profile_to_user(p):
    conds = " ".join(p.get("conditions", [])) + " " + p.get("health_notes", "")
    ans = p.get("answers", [])
    g = lambda i: [ans[i]["a"]] if len(ans) > i and ans[i].get("a") else []
    return P.UserProfile(name=p.get("name", ""), gender=p.get("sex", ""), age=int(_f(p.get("age"), 70)),
                         activity_level=p.get("activity", "light"),
                         relaxers=g(0) + g(2) + g(3) + g(4), happy_triggers=g(1), health_notes=conds)


def build_elder_agent(p, llm_fn=None, seed=None, plan=None):
    prof = elder_profile_to_user(p)
    plan = plan or P.make_plan(prof, llm_fn)
    plan["custom"] = [c for c in plan["custom"] if c["template"] != "activity"]   # no exertion for elder tab
    uniform = A.normalize({h: 1.0 for h in A.HYPOTHESES})
    agent = A.AuraLoop(uniform, cuts=plan["cuts"], seed=seed)
    P.apply_profile(agent, prof, plan)
    fluid_restricted = any(w in prof.health_notes.lower() for w in FLUID_RESTRICT_WORDS)
    for e in list(agent.exercises):
        sp = agent.exercises[e]
        if sp.get("custom") or sp.get("control"):
            continue
        if e not in ELDER_KEEP or (fluid_restricted and e in ("water", "electrolyte")):
            agent.remove_exercise(e)
        else:
            sp["label"] = ELDER_LABELS.get(e, sp["label"])
    text = " ".join(prof.relaxers + prof.happy_triggers).lower()
    for name, label, tpl, dur, words in ELDER_EXTRA:
        if name in agent.exercises:
            continue
        spec = {"type": A.EXERCISES[tpl]["type"], "label": label, "custom": True, "duration": dur, "elder": True}
        boost = (2, 1) if any(w in text for w in words) else (1, 1)
        agent.add_exercise(name, spec, P.dampen(A.LIKELIHOODS[tpl]), conf=3, bandit_prior=boost)
    plan["fluid_restricted"] = fluid_restricted
    return agent, plan


# --------------------------------------------------------------------------- triage & assist
# Configurable alert thresholds for the ELDER tab (not diagnostic criteria; agree them with the doctor).
# Elder alert lines. Set low on purpose so they are easy to reach with a healthy person wearing the band
# (e.g. a short brisk walk). They are NOT clinical limits: for real use agree them with a doctor and set
# ELDER_CRIT_HIGH / ELDER_CRIT_LOW / ELDER_SHIFT (e.g. 130 / 40 / 25).
CRIT_HIGH = int(os.environ.get("ELDER_CRIT_HIGH", 100))     # 3 readings in a row at/above -> "are you OK?"
CRIT_VERY_HIGH = int(os.environ.get("ELDER_CRIT_VERY_HIGH", 110))   # 2 readings in a row at/above
CRIT_LOW = int(os.environ.get("ELDER_CRIT_LOW", 50))        # 3 readings in a row at/below -> "are you OK?"
SHIFT_BPM = int(os.environ.get("ELDER_SHIFT", 15))          # sudden change vs. the previous 30 s -> spoken cue

RED_FLAGS = {
    "chest": ["chest pain", "chest pressure", "pressure in my chest", "tight chest", "chest tight", "crushing",
              "pain in my arm", "pain in my jaw", "heart attack", "chest hurts"],
    "breath": ["can't breathe", "cannot breathe", "short of breath", "breathless", "struggling to breathe",
               "gasping"],
    "stroke": ["face droop", "slurred", "can't speak", "cannot speak", "can't move my arm", "weak on one side",
               "numb on one side", "one side numb", "can't lift my arm"],
    "faint": ["faint", "passed out", "blacked out", "collapsed", "going to pass out"],
    "fall": ["i fell", "fallen", "had a fall", "can't get up", "cannot get up"],
    "help": ["help me", "call ambulance", "call the ambulance", "emergency", "call my son", "call my daughter",
             "need help", "sos"],
}
SOFT_FLAGS = ["dizzy", "lightheaded", "light-headed", "weak", "palpitation", "pounding", "confused", "unwell",
              "sweating", "nausea", "vomit"]


def red_flag(text):
    t = text.lower().replace("’", "'")
    for kind, words in RED_FLAGS.items():
        if any(w in t for w in words):
            return kind
    return None


def soft_flag(text):
    t = text.lower()
    return next((w for w in SOFT_FLAGS if w in t), None)


SHIFT_DROP_CUE = ("Your pulse just shifted suddenly. Please sit down or lie flat right where you are "
                  "and elevate your feet.")
SHIFT_RISE_CUE = ("Your pulse just jumped suddenly. Please sit down right where you are, hold on to "
                  "something steady, and breathe slowly with me.")

FIRST_AID = {
    "chest": ["Stop what you are doing and sit down. Lean back against something comfortable.",
              "Loosen any tight clothing around your neck and chest.",
              "If your doctor gave you a spray or tablet for chest pain, use it the way they told you.",
              "If the ambulance call-taker tells you to chew an aspirin, do exactly what they say.",
              "Unlock the front door now if you can reach it without strain, then sit back down."],
    "breath": ["Sit upright, leaning slightly forward with your hands on your knees.",
               "If you have an inhaler from your doctor, use it as prescribed.",
               "Breathe in through your nose, and out slowly through pursed lips."],
    "stroke": ["Note the time these symptoms started. The doctors will ask.",
               "Do not eat or drink anything for now.",
               "Sit or lie down safely, with your head and shoulders slightly raised."],
    "faint": ["Lie flat on your back and raise your legs on a cushion if you can.",
              "Do not stand up quickly. Stay down until help arrives or you feel steady.",
              "If you feel sick, turn onto your side."],
    "fall": ["Don't try to get up quickly. First check: can you move your arms and legs without pain?",
             "If you're hurt, stay where you are and keep warm. Pull a blanket or cushion close if you can.",
             "If you are not hurt, roll onto your side, get onto hands and knees, and use a sturdy chair to rise slowly."],
    "high": ["Please sit down and stay still. Don't walk around for now.",
             "Breathe slowly with me: in through your nose for 4, and out through your mouth for 6."],
    "low": ["Please lie down or sit with your feet up. Don't stand or walk for now.",
            "If you feel faint, lie flat and raise your legs on a cushion."],
    "nodata": ["I can't read your heart rate. Please check your watch is on your wrist and the app is open."],
    "help": ["Stay where you are, sitting or lying comfortably. Help is being contacted."],
}
BREATH_COUNT = "Let's breathe together. In... two... three... four. And out... two... three... four... five... six."


def assist_lines(reason, top_calming, caregiver):
    lines = list(FIRST_AID.get(reason, FIRST_AID["high"]))
    if caregiver:
        lines.append(f"I have contacted {caregiver}. Help is on the way. You are not alone.")
    for label in top_calming[:2]:
        lines.append(f"Something that has helped you before: {label}. Only if you are sitting or lying safely.")
    lines.append(BREATH_COUNT)
    lines.append("Keep your phone near you. Help is coming. Stay sitting or lying down.")
    return lines


def caregiver_message(p, reason, bpm, mu, extra=""):
    name = p.get("name", "your family member")
    addr = p.get("address", "")
    med = "; ".join(x for x in [", ".join(p.get("conditions", [])), p.get("meds", ""),
                                ("allergies: " + p["allergies"]) if p.get("allergies") else "",
                                ("blood group " + p["blood"]) if p.get("blood") else ""] if x)
    return (f"AuraLoop ALERT for {name}: {reason.rstrip('.')}. Pulse {bpm:.0f} bpm (usual ~{mu:.0f}). {extra} "
            f"Address: {addr or 'not set'}. Medical: {med or 'not set'}. Please call them now; "
            f"if no answer, send help / ambulance ({p.get('emergency_number') or '108'}).").strip()


if __name__ == "__main__":
    m = get_model(retrain=True)
    print(json.dumps(m.info(), indent=1))
    for prof in ({"age": 68, "female": 1, "activity": "light", "beta_blocker": 0, "hypertension": 1, "bmi": 27},
                 {"age": 82, "female": 0, "activity": "sedentary", "beta_blocker": 1, "hypertension": 1, "bmi": 24}):
        print(prof, "->", m.predict(prof))
