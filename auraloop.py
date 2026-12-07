"""
AuraLoop v2 - Closed-loop Bayesian biometric experimentation engine
powered by 8 reverse-engineered autonomic parameters from raw BPM.

Run:
    python auraloop.py                       # simulated user, random hidden cause
    python auraloop.py --cause caffeine --seed 7
    python auraloop.py --text "jittery, 4 coffees, slept 7 hours"
    python auraloop.py --manual              # type real wristband numbers yourself
    python auraloop.py --monitor             # proactive vagal + HR early warning
"""
import argparse
import json
import math
import random
import re
import statistics
from collections import deque

import features as F

# ----------------------------------------------------------------------------
# 1. CONFIG & 4-OUTCOME PHYSIOLOGICAL LIKELIHOOD TABLES
# ----------------------------------------------------------------------------
HYPOTHESES = ["stress", "caffeine", "sleep_debt", "dehydration"]

def _mk(outcomes, *rows):
    """rows are in HYPOTHESES order: stress, caffeine, sleep_debt, dehydration."""
    return {h: dict(zip(outcomes, r)) for h, r in zip(HYPOTHESES, rows)}


# Outcomes for calming & hydration exercises:
#   vagal_shift     : BPM drop + strong RSA / RMSSD / DC rebound (true autonomic calm)
#   blunted_drop    : modest BPM drop, but high Baevsky SI / SD2:SD1 & flat RMSSD (caffeine block)
#   volume_recovery : steady BPM drop + intact DC + drift reversal, no RSA wave (hydration)
#   none            : minimal BPM/HRV change or continued upward cardiac drift
_PHYS = ("vagal_shift", "blunted_drop", "volume_recovery", "none")
_ACT  = ("fast", "moderate", "slow")

LIKELIHOODS = {
    # --- Core 4 diagnostic exercises ---
    "breathing": _mk(_PHYS,
        (.68, .16, .08, .08),   # stress: strong RSA wave & vagal rebound
        (.08, .54, .06, .32),   # caffeine: HR dips slightly, HRV stays rigid (blunted)
        (.22, .34, .12, .32),   # sleep_debt: sluggish vagal response
        (.10, .28, .22, .40),   # dehydration: volume-limited, weak RSA
    ),
    "activity": _mk(_ACT,
        (.42, .42, .16),        # stress: fast vagal brake (low recovery tau)
        (.22, .46, .32),        # caffeine: elevated floor, moderate tau
        (.08, .28, .64),        # sleep_debt: sluggish autonomic recovery
        (.08, .26, .66),        # dehydration: low stroke volume slows recovery tau
    ),
    "water": _mk(_PHYS,
        (.06, .14, .12, .68),   # stress
        (.05, .18, .10, .67),   # caffeine
        (.06, .14, .12, .68),   # sleep_debt
        (.12, .14, .60, .14),   # dehydration: reverses cardiac drift & boosts DC
    ),
    "sleep": _mk(_PHYS,
        (.26, .32, .10, .32),   # stress: hard to fully switch off in 20m
        (.06, .24, .06, .64),   # caffeine: adenosine blocked, SampEn stays awake
        (.66, .16, .10, .08),   # sleep_debt: deep SampEn drop + huge BPM/vagal recovery
        (.10, .24, .22, .44),   # dehydration
    ),

    # --- Stress / Calming group ---
    "grounding": _mk(_PHYS,
        (.56, .20, .10, .14),
        (.10, .48, .08, .34),
        (.20, .34, .14, .32),
        (.12, .28, .20, .40),
    ),
    "pmr": _mk(_PHYS,
        (.60, .18, .10, .12),
        (.14, .46, .08, .32),
        (.24, .34, .14, .28),
        (.12, .28, .20, .40),
    ),
    "music": _mk(_PHYS,
        (.46, .24, .12, .18),
        (.12, .46, .08, .34),
        (.24, .34, .14, .28),
        (.14, .28, .20, .38),
    ),
    "social_call": _mk(_PHYS,
        (.48, .22, .12, .18),
        (.12, .44, .08, .36),
        (.20, .34, .14, .32),
        (.14, .28, .20, .38),
    ),
    "journaling": _mk(_PHYS,
        (.44, .24, .10, .22),
        (.08, .42, .06, .44),
        (.16, .34, .12, .38),
        (.12, .28, .18, .42),
    ),
    "stretching": _mk(_PHYS,
        (.36, .28, .14, .22),
        (.16, .42, .10, .32),
        (.24, .34, .14, .28),
        (.14, .28, .20, .38),
    ),
    "easy_walk": _mk(_PHYS,
        (.44, .24, .14, .18),
        (.24, .38, .10, .28),
        (.16, .32, .14, .38),
        (.12, .26, .20, .42),
    ),
    "face_splash": _mk(_PHYS,
        (.46, .24, .12, .18),
        (.32, .36, .10, .22),
        (.30, .32, .14, .24),
        (.24, .30, .18, .28),
    ),

    # --- Sleep group ---
    "rest_eyes_closed": _mk(_PHYS,
        (.38, .28, .12, .22),
        (.08, .36, .08, .48),
        (.48, .24, .12, .16),
        (.12, .28, .20, .40),
    ),

    # --- Hydration group ---
    "electrolyte": _mk(_PHYS,
        (.06, .14, .12, .68),
        (.05, .16, .10, .69),
        (.06, .14, .12, .68),
        (.14, .12, .64, .10),
    ),
    "cool_down_rest": _mk(_PHYS,
        (.16, .24, .18, .42),
        (.08, .26, .14, .52),
        (.10, .24, .16, .50),
        (.14, .18, .46, .22),
    ),

    # --- Activating group ---
    "brisk_walk": _mk(_ACT,
        (.38, .44, .18),
        (.24, .46, .30),
        (.14, .34, .52),
        (.14, .32, .54),
    ),
    "march_in_place": _mk(_ACT,
        (.32, .45, .23),
        (.24, .45, .31),
        (.18, .35, .47),
        (.18, .35, .47),
    ),
}

EXERCISES = {
    "breathing":        {"type": "calming",    "category": "stress",    "duration": 90,
                         "label": "Slow breathing (4s in, 6s out) for 90 s"},
    "activity":         {"type": "activating", "category": "activity",  "duration": 40,
                         "label": "Jumping jacks for 40 s, then rest 60 s"},
    "water":            {"type": "hydration",  "category": "hydration", "duration": 120,
                         "label": "Drink a glass of water, wait 2 min"},
    "sleep":            {"type": "calming",    "category": "sleep",     "duration": 1200,
                         "label": "20-minute nap (replayed/simulated in demo)"},
    "grounding":        {"type": "calming",    "category": "stress",    "duration": 120,
                         "label": "5-4-3-2-1 grounding: 5 see, 4 feel, 3 hear, 2 smell, 1 taste"},
    "pmr":              {"type": "calming",    "category": "stress",    "duration": 300,
                         "label": "Progressive muscle relaxation: tense then release, feet to face"},
    "music":            {"type": "calming",    "category": "stress",    "duration": 300,
                         "label": "Sit and listen to calm music you like for 5 minutes"},
    "social_call":      {"type": "calming",    "category": "stress",    "duration": 300,
                         "label": "Call or message someone you like for 5 minutes"},
    "journaling":       {"type": "calming",    "category": "stress",    "duration": 300,
                         "label": "Brain dump: write whatever is on your mind for 5 minutes"},
    "stretching":       {"type": "calming",    "category": "stress",    "duration": 300,
                         "label": "Gentle neck, shoulder and back stretches for 5 minutes"},
    "easy_walk":        {"type": "calming",    "category": "stress",    "duration": 300,
                         "label": "Easy 5-minute walk, then sit for 2 minutes before reading"},
    "face_splash":      {"type": "calming",    "category": "stress",    "duration": 60,
                         "label": "Splash cool water on your face, then sit still for 1 minute"},
    "rest_eyes_closed": {"type": "calming",    "category": "sleep",     "duration": 600,
                         "label": "10 minutes lying down, eyes closed, body-scan (no phone)"},
    "electrolyte":      {"type": "hydration",  "category": "hydration", "duration": 120,
                         "label": "Drink an electrolyte drink (ORS / coconut water), wait 2 min"},
    "cool_down_rest":   {"type": "hydration",  "category": "hydration", "duration": 300,
                         "label": "Move to a cool, shaded or AC spot and sit for 5 minutes"},
    "brisk_walk":       {"type": "activating", "category": "activity",  "duration": 180,
                         "label": "Brisk walk or stairs for 3 minutes, then rest 60 s"},
    "march_in_place":   {"type": "activating", "category": "activity",  "duration": 60,
                         "label": "March in place with high knees for 60 s, then rest 60 s"},
}

# --- Sound options (played by the browser when you tap "Try this") ---------------------------------------
# Evidence for binaural beats and 432 Hz is mixed, so they start with WEAK priors (close to "music") and are
# compared against the silent control option (quiet_rest): the app learns per person which one, if any, helps.
#   alpha_10hz : 200 Hz left ear / 210 Hz right ear -> 10 Hz binaural beat (needs headphones)
#   theta_6hz  : 200 Hz left ear / 206 Hz right ear ->  6 Hz binaural beat (needs headphones)
#   tone_432hz : soft 432 Hz tone with a slow 0.1 Hz swell to breathe along with (works on speakers)
LIKELIHOODS.update({
    "alpha_10hz": _mk(_PHYS, (.44, .24, .12, .20), (.12, .44, .08, .36), (.22, .34, .14, .30), (.14, .28, .20, .38)),
    "theta_6hz":  _mk(_PHYS, (.40, .26, .12, .22), (.10, .42, .08, .40), (.30, .30, .14, .26), (.14, .28, .20, .38)),
    "tone_432hz": _mk(_PHYS, (.42, .25, .12, .21), (.12, .45, .08, .35), (.22, .34, .14, .30), (.14, .28, .20, .38)),
})
EXERCISES.update({
    "alpha_10hz": {"type": "calming", "category": "audio", "duration": 180, "audio": {"kind": "binaural", "carrier": 200, "beat": 10},
                   "label": "Listen to a 10 Hz alpha binaural beat with headphones, eyes closed"},
    "theta_6hz":  {"type": "calming", "category": "audio", "duration": 180, "audio": {"kind": "binaural", "carrier": 200, "beat": 6},
                   "label": "Listen to a 6 Hz theta binaural beat with headphones, breathing slowly"},
    "tone_432hz": {"type": "calming", "category": "audio", "duration": 180, "audio": {"kind": "tone", "freq": 432},
                   "label": "Listen to a soft 432 Hz tone and breathe with its slow swell"},
})
AUDIO_OPTIONS = ("alpha_10hz", "theta_6hz", "tone_432hz")

# Sanity check all tables sum to 1.0 and contain no zeros
for _ex, _tbl in LIKELIHOODS.items():
    for _h, _row in _tbl.items():
        assert abs(sum(_row.values()) - 1.0) < 1e-9, (_ex, _h)
        assert all(v > 0 for v in _row.values()), (_ex, _h)

THRESHOLD = 0.80
CONF = 4
LEARN_MIN_CONF = 0.50
MAX_ROUNDS = 6
MIN_ROUNDS = 2

CALMING_BIG, CALMING_SMALL = 0.08, 0.03
WATER_BIG, WATER_SMALL = 0.045, 0.02
ACT_FAST, ACT_MOD = 0.70, 0.40


# ----------------------------------------------------------------------------
# 2. BAYES CORE
# ----------------------------------------------------------------------------
def entropy(p):
    return -sum(v * math.log2(v) for v in p.values() if v > 0)


def normalize(d):
    total = sum(d.values())
    return {k: v / total for k, v in d.items()}


def bayes_update(prior, table, outcome):
    return normalize({h: prior[h] * table[h][outcome] for h in prior})


def expected_info_gain(belief, table):
    outcomes = next(iter(table.values())).keys()
    expected_h = 0.0
    for o in outcomes:
        p_o = sum(belief[h] * table[h][o] for h in belief)
        if p_o > 0:
            expected_h += p_o * entropy(bayes_update(belief, table, o))
    return entropy(belief) - expected_h


def init_counts(table, conf=CONF):
    return {h: {o: p * conf for o, p in row.items()} for h, row in table.items()}


def counts_to_table(counts):
    return {h: {o: c / sum(row.values()) for o, c in row.items()}
            for h, row in counts.items()}


def learn(counts, posterior, outcome):
    for h in counts:
        counts[h][outcome] += posterior[h]


# ----------------------------------------------------------------------------
# 3. PRIORS FROM USER TEXT
# ----------------------------------------------------------------------------
KEYWORDS = {
    "stress": ["nervous", "anxious", "anxiety", "racing", "worried", "tense",
               "stress", "deadline", "panic", "wired"],
    "caffeine": ["coffee", "caffeine", "energy drink", "tea", "chai", "cola", "jittery", "espresso"],
    "sleep_debt": ["tired", "exhausted", "sleepy", "didn't sleep", "no sleep",
                   "insomnia", "fatigue"],
    "dehydration": ["thirsty", "dry mouth", "no water", "haven't drunk", "hot day",
                    "dehydrated", "headache"],
}


def rule_based_scores(text):
    t = text.lower()
    scores = {h: 1.0 for h in HYPOTHESES}
    for h, words in KEYWORDS.items():
        for w in words:
            for m in re.finditer(re.escape(w), t):
                before = t[max(0, m.start() - 22):m.start()]
                if re.search(r"(\bno\b|\bnot\b|n't|\bnever\b|\bwithout\b)[^.,;!?]*$", before):
                    continue          # negated mention, e.g. "I'm not stressed", "didn't have coffee"
                scores[h] += 3
                break
    m = re.search(r"slept\s+(?:only\s+|about\s+)?(\d+(?:\.\d+)?)", t)
    if m and float(m.group(1)) <= 5:
        scores["sleep_debt"] += 4
    return scores


def scores_to_prior(scores):
    if isinstance(scores, str):
        try:
            scores = json.loads(scores)
        except json.JSONDecodeError:
            scores = {}
    clean = {}
    for h in HYPOTHESES:
        try:
            s = float(scores.get(h, 1))
        except (TypeError, ValueError):
            s = 1.0
        clean[h] = min(max(s, 1.0), 10.0)
    return normalize(clean)


def chat_to_prior(text, llm_fn=None):
    if llm_fn:
        try:
            return scores_to_prior(llm_fn(text))
        except Exception:
            pass
    return scores_to_prior(rule_based_scores(text))


# ----------------------------------------------------------------------------
# 3b. FULL EVIDENCE MODEL FOR A LIVE EPISODE (the terms the first version left out)
#
#   P(cause | everything)  ~  P_user(cause)                 Dirichlet base rate learned across episodes
#                           x  L_text(cause) ** TEXT_TEMPER  LLM / rule scores of the user's sentence
#                           x  L_phys(cause) ** PHYS_TEMPER  live autonomic signature at onset
#                           x  L_ctx(cause)                  multi-turn memory (caffeine curve, sleep, denials)
#   then, per exercise session:   x  P(outcome | cause, exercise)   (8-feature labelled outcome)
#
# Tempering (exponent < 1) stops any single noisy source from dominating.
# ----------------------------------------------------------------------------
TEXT_TEMPER = 0.8
PHYS_TEMPER = 0.5

# Expected direction of each normalised feature (z vs. the person's own calm reference) per cause.
#   rmssd: vagal tone, si: Baevsky stress index, lfhf: sympathovagal ratio, slope: onset speed (bpm/min),
#   drift: sustained upward drift over ~5 min, sampen: complexity, rsa: breathing-linked oscillation
PHYS_SIGNATURES = {
    "stress":      {"rmssd": -0.6, "si": 0.4, "lfhf": 0.5, "slope": 0.4, "drift": 0.0, "sampen": 0.0, "rsa": -0.2},
    "caffeine":    {"rmssd": -0.2, "si": 0.6, "lfhf": 0.2, "slope": 0.1, "drift": 0.1, "sampen": -0.5, "rsa": -0.4},
    "sleep_debt":  {"rmssd": -0.4, "si": 0.2, "lfhf": 0.1, "slope": -0.2, "drift": 0.1, "sampen": -0.2, "rsa": -0.1},
    "dehydration": {"rmssd": -0.3, "si": 0.2, "lfhf": 0.0, "slope": 0.0, "drift": 0.6, "sampen": 0.0, "rsa": -0.3},
}
PHYS_SCALES = {"rmssd": ("log", 0.4), "si": ("log", 0.5), "lfhf": ("log", 0.6), "slope": ("lin", 3.0),
               "drift": ("lin", 1.5), "sampen": ("lin", 0.3), "rsa": ("lin", 1.5)}


def physio_z(now_feats, ref):
    """Normalise live features against the person's calm reference (or age norms)."""
    z = {}
    for k, (kind, sc) in PHYS_SCALES.items():
        v, r = now_feats.get(k), ref.get(k)
        if v is None or (kind == "log" and (r is None or v <= 0 or r <= 0)):
            continue
        zz = (math.log(v) - math.log(r)) / sc if kind == "log" else (v - (r or 0.0)) / sc
        z[k] = min(max(zz, -2.5), 2.5)
    return z


def physio_likelihood(z, temper=PHYS_TEMPER):
    if not z:
        return {h: 1.0 for h in HYPOTHESES}
    logl = {h: sum(w * z.get(k, 0.0) for k, w in PHYS_SIGNATURES[h].items()) for h in HYPOTHESES}
    mx = max(logl.values())
    return {h: math.exp(temper * (v - mx)) for h, v in logl.items()}


def combine_evidence(base_prior, text_lik=None, phys_lik=None, ctx_lik=None, text_temper=TEXT_TEMPER):
    """Returns (posterior, breakdown) where breakdown keeps every normalised factor for the UI/logs."""
    parts = {"base_rate": normalize(dict(base_prior))}
    post = dict(parts["base_rate"])
    if text_lik:
        t = {h: max(text_lik.get(h, 1e-6), 1e-6) ** text_temper for h in HYPOTHESES}
        parts["text"] = normalize(t)
        post = {h: post[h] * t[h] for h in HYPOTHESES}
    if phys_lik:
        parts["physiology"] = normalize(phys_lik)
        post = {h: post[h] * phys_lik[h] for h in HYPOTHESES}
    if ctx_lik:
        parts["memory"] = normalize(ctx_lik)
        post = {h: post[h] * ctx_lik[h] for h in HYPOTHESES}
    post = normalize(post)
    parts["posterior"] = post
    return post, {k: {h: round(v, 3) for h, v in d.items()} for k, d in parts.items()}


# ----------------------------------------------------------------------------
# 4. 8-PARAMETER PHYSIOLOGICAL LABELING & REWARD
# ----------------------------------------------------------------------------
def clip01(x):
    return min(max(x, 0.0), 1.0)


def recovery_pct(baseline, peak, recovery):
    rise = peak - baseline
    return 0.0 if rise <= 0 else (peak - recovery) / rise


def label_session(kind, hr, cuts=None):
    """Labels the body's response to an option from the 8 macro-BPM parameters (features.py), which are valid
    for a wristband that reports about one reading every 30 s:
      calming/sleep : drop vs baseline (pct_change), hr_slope, rolling_sd, time_above_thresh, hr_accel
      hydration     : drop + a falling slope
      activating    : share of the rise recovered + recovery_slope
    Returns (outcome, metric, features). metric = fractional drop (calming/hydration) or recovery ratio (activating)."""
    cuts = cuts or {}
    feats = F.extract_session_features(hr)
    base, peak, rec = feats["baseline"], feats["peak"], feats["recovery"]
    drop = -feats["pct_change"] / 100.0
    slope, sd, t_above = feats["hr_slope"], feats["rolling_sd"], feats["time_above_thresh"]
    rec_slope, accel = feats["recovery_slope"], feats["hr_accel"]
    stream = feats["has_stream"]

    if kind == "activating":
        a_fast, a_mod = cuts.get("act_fast", ACT_FAST), cuts.get("act_mod", ACT_MOD)
        ratio = clip01((peak - rec) / max(1.0, peak - base))
        if stream and (ratio >= a_fast or (ratio >= a_fast - 0.08 and rec_slope <= -12.0)):
            label = "fast"
        elif ratio >= a_fast:
            label = "fast"
        elif ratio >= a_mod or (stream and rec_slope <= -6.0):
            label = "moderate"
        else:
            label = "slow"
        feats["rule"] = f"recovered {ratio:.0%} of the rise, recovery slope {rec_slope:+.1f} bpm/min"
        return label, ratio, feats

    if kind == "hydration":
        w_big, w_small = cuts.get("water_big", WATER_BIG), cuts.get("water_small", WATER_SMALL)
        if stream:
            ok = (drop >= w_big and slope <= -0.5) or (drop >= w_small and slope <= -1.2)
            label = "volume_recovery" if ok else ("blunted_drop" if drop >= w_small else "none")
        else:
            label = "volume_recovery" if drop >= w_big else ("blunted_drop" if drop >= w_small else "none")
        feats["rule"] = f"drop {drop:.1%}, slope {slope:+.1f} bpm/min"
        return label, drop, feats

    c_big, c_small = cuts.get("calming_big", CALMING_BIG), cuts.get("calming_small", CALMING_SMALL)
    if stream:
        if drop >= c_big and slope <= -2.0 and t_above <= 30.0 and (sd >= 1.2 or drop >= c_big * 1.25):
            label = "vagal_shift"
        elif drop >= c_big:
            label = "vagal_shift"
        elif drop >= c_small or (drop >= 0.015 and (sd < 1.1 or accel > 0.5)):
            label = "blunted_drop"
        else:
            label = "none"
    else:
        label = "vagal_shift" if drop >= c_big else ("blunted_drop" if drop >= c_small else "none")
    if kind == "sleep" and label == "blunted_drop":
        label = "none"
    feats["rule"] = (f"drop {drop:.1%}, slope {slope:+.1f} bpm/min, SD {sd:.1f}, {t_above:.0f} s above baseline+5, "
                     f"accel {accel:+.1f}")
    return label, drop, feats


def reward(kind, metric, felt_score, feats=None):
    """Bandit reward. How the PERSON felt leads; heart-rate change and vagal gain refine it.
    See reward_parts() for the exact rule (shown in the Backend trace)."""
    return reward_parts(kind, metric, felt_score, feats)["reward"]


# ----------------------------------------------------------------------------
# 5. SAFETY + PROACTIVE AUTONOMIC MONITOR
# ----------------------------------------------------------------------------
DANGER_WORDS = ["chest pain", "dizzy", "faint", "can't breathe", "short of breath"]


def safety_check(text="", resting_hr=None):
    t = text.lower()
    if any(w in t for w in DANGER_WORDS):
        return "Please stop and seek medical help. This tool is not for emergencies."
    if resting_hr is not None and (resting_hr > 120 or resting_hr < 40):
        return "Your resting heart rate looks unusual. Please check with a doctor."
    return None


class HRMonitor:
    """Tracks personal baseline BPM AND rolling Proxy-RMSSD to catch autonomic strain early."""

    def __init__(self, window=300, cooldown=900):
        self.history = deque(maxlen=window)
        self.cooldown = cooldown
        self.last_alert_t = -10 ** 9

    def add(self, hr):
        self.history.append(hr)

    def baseline(self):
        return statistics.median(self.history)

    def spread(self):
        return statistics.pstdev(self.history) or 1.0

    def check(self, recent_hr, now=0):
        if len(self.history) < 30 or now - self.last_alert_t < self.cooldown:
            return None
        base = self.baseline()
        z = (recent_hr - base) / self.spread()
        pct = (recent_hr - base) / base
        if z > 2 and pct > 0.15:
            self.last_alert_t = now
            return "elevated"
        if z < -2 and pct < -0.15:
            self.last_alert_t = now
            return "low"
        return None


# ----------------------------------------------------------------------------
# 6. SIMULATED USER (Generates Realistic 1 Hz Multi-Parameter BPM Streams)
# ----------------------------------------------------------------------------
TRUE_BEHAVIOUR = {
    "breathing": _mk(_PHYS,
        (.78, .10, .05, .07),   # stress -> strong vagal_shift
        (.05, .65, .05, .25),   # caffeine -> blunted_drop
        (.18, .32, .10, .40),   # sleep_debt
        (.06, .24, .20, .50),   # dehydration
    ),
    "activity": _mk(_ACT,
        (.52, .36, .12),        # stress -> fast recovery tau
        (.20, .48, .32),        # caffeine
        (.05, .22, .73),        # sleep_debt -> slow recovery
        (.05, .20, .75),        # dehydration -> slow recovery
    ),
    "water": _mk(_PHYS,
        (.04, .10, .08, .78),   # stress -> none
        (.04, .14, .06, .76),   # caffeine -> none
        (.04, .10, .08, .78),   # sleep_debt -> none
        (.08, .10, .72, .10),   # dehydration -> volume_recovery
    ),
    "sleep": _mk(_PHYS,
        (.20, .34, .08, .38),   # stress
        (.04, .20, .04, .72),   # caffeine -> none (adenosine blocked)
        (.78, .12, .05, .05),   # sleep_debt -> strong vagal_shift
        (.06, .20, .20, .54),   # dehydration
    ),
}
def _wobble(table, seed):
    r = random.Random(seed)
    out = {}
    for h, row in table.items():
        w = {o: p * r.uniform(0.85, 1.15) for o, p in row.items()}
        t = sum(w.values())
        out[h] = {o: v / t for o, v in w.items()}
    return out


for _i, _e in enumerate(LIKELIHOODS):
    if _e not in TRUE_BEHAVIOUR:
        TRUE_BEHAVIOUR[_e] = _wobble(LIKELIHOODS[_e], _i)


class SimulatedUser:
    """Synthesizes realistic 1 Hz BPM streams whose HRV, RSA, drift, Baevsky SI,
    Poincare SD2/SD1, and recovery tau reflect the true hidden physiological cause."""

    def __init__(self, true_cause, seed=None, custom=None):
        self.custom = custom or {}
        self.cause = true_cause
        self.rng = random.Random(seed)
        self.resting = self.rng.uniform(64, 86)

    def _make_baseline_stream(self, n=30):
        rng = self.rng
        # Cause-specific baseline autonomic signature
        jitter = 0.9 if self.cause in ("stress", "caffeine") else 1.4
        drift = 0.04 if self.cause == "dehydration" else 0.0
        return [self.resting + i * drift + rng.gauss(0, jitter) for i in range(n)]

    def _make_outcome_stream(self, base, kind, outcome, n=60):
        rng = self.rng
        if kind == "activating":
            peak = base * rng.uniform(1.38, 1.55)
            tau = {"fast": rng.uniform(18, 28),
                   "moderate": rng.uniform(42, 58),
                   "slow": rng.uniform(85, 130)}[outcome]
            rec_frac = {"fast": rng.uniform(0.75, 0.90),
                        "moderate": rng.uniform(0.45, 0.62),
                        "slow": rng.uniform(0.15, 0.34)}[outcome]
            target_end = peak - rec_frac * (peak - base)
            seq = []
            for t in range(n):
                hr = target_end + (peak - target_end) * math.exp(-t / tau) + rng.gauss(0, 1.1)
                seq.append(hr)
            return {"baseline_series": self._make_baseline_stream(),
                    "peak": peak, "recovery_series": seq, "dt_sec": 1.0}

        # Calming / Hydration waveform synthesis
        # drop sizes follow the 30 s-band simulator in features/auraloop (macro-BPM features): a strong calming
        # response falls ~9-15%, a blunted one only ~2-4.5%.
        if outcome == "vagal_shift":
            drop = rng.uniform(0.09, 0.15)
            rsa_amp = rng.uniform(2.8, 4.2)   # strong 0.1 Hz respiratory sinus arrhythmia wave
            noise = 1.6
            drift = -0.03
        elif outcome == "blunted_drop":
            drop = rng.uniform(0.02, 0.045)
            rsa_amp = rng.uniform(0.3, 0.8)   # blunted wave (caffeine rigidity)
            noise = 0.45                      # narrow RR spread -> high Baevsky SI
            drift = 0.0
        elif outcome == "volume_recovery":
            drop = rng.uniform(0.055, 0.085)
            rsa_amp = rng.uniform(0.3, 0.7)
            noise = 0.95
            drift = -0.05                 # reverses dehydration drift
        else:  # none
            drop = rng.uniform(-0.01, 0.018)
            rsa_amp = rng.uniform(0.4, 0.9)
            noise = 0.6
            drift = 0.03 if self.cause == "dehydration" else 0.0

        seq = []
        for t in range(n):
            progress = min(1.0, t / (n * 0.6))
            wave = rsa_amp * math.sin(2 * math.pi * 0.1 * t)
            hr = base * (1.0 - drop * progress) + wave + t * drift + rng.gauss(0, noise)
            seq.append(hr)
        return {"baseline_series": self._make_baseline_stream(), "session_series": seq, "dt_sec": 1.0}

    def run(self, exercise):
        rng = self.rng
        if exercise in self.custom:
            kind, row = self.custom[exercise]["kind"], self.custom[exercise]["row"]
        else:
            kind, row = EXERCISES[exercise]["type"], TRUE_BEHAVIOUR[exercise][self.cause]
        outcome = rng.choices(list(row), weights=list(row.values()))[0]
        outcome = LEGACY_OUTCOMES.get(outcome, outcome)     # accept old big/small/none rows
        base = self.resting + rng.uniform(-1.5, 1.5)
        hr_stream = self._make_outcome_stream(base, kind, outcome)

        felt_anchor = {
            "vagal_shift": 8, "volume_recovery": 8, "fast": 8,
            "blunted_drop": 5, "moderate": 5,
            "none": 3, "slow": 3,
        }[outcome]
        felt = int(min(max(felt_anchor + rng.randint(-1, 1), 1), 10))
        return hr_stream, felt


def fake_hr_stream(user, seconds=120, spike_at=None):
    for t in range(seconds):
        hr = user.resting + user.rng.gauss(0, 1.2)
        if spike_at is not None and t >= spike_at:
            hr += 25
        yield t, hr


# ----------------------------------------------------------------------------
# 7. THE AGENT
# ----------------------------------------------------------------------------
class AuraLoop:
    def __init__(self, prior, threshold=THRESHOLD, conf=CONF, seed=None,
                 learn_tables=True, cuts=None):
        self.belief = dict(prior)
        self.cuts = dict(cuts or {})
        self.exercises = {e: dict(sp) for e, sp in EXERCISES.items()}
        self.threshold = threshold
        self.learn_tables = learn_tables
        self.rng = random.Random(seed)
        self.tables = {e: {h: dict(r) for h, r in t.items()} for e, t in LIKELIHOODS.items()}
        self.counts = {e: init_counts(t, conf) for e, t in LIKELIHOODS.items()}
        self.bandit = {e: {"win": 1, "loss": 1} for e in EXERCISES}
        self.tables_conf = conf
        self.log = []
        self.last_exercise = None

    def top(self):
        h = max(self.belief, key=self.belief.get)
        return h, self.belief[h]

    def converged(self):
        return len(self.log) >= MIN_ROUNDS and self.top()[1] >= self.threshold

    def add_exercise(self, name, spec, table, conf=3, bandit_prior=(1, 1)):
        self.exercises[name] = dict(spec)
        self.tables[name] = {h: dict(r) for h, r in table.items()}
        self.counts[name] = init_counts(table, conf)
        self.bandit[name] = {"win": bandit_prior[0], "loss": bandit_prior[1]}

    def remove_exercise(self, name):
        for d in (self.exercises, self.tables, self.counts, self.bandit):
            d.pop(name, None)

    def _since(self, name):
        for i in range(len(self.log) - 1, -1, -1):
            if self.log[i]["exercise"] == name:
                return len(self.log) - 1 - i
        return None

    def pick_exercise(self):
        for c, sp in self.exercises.items():
            if sp.get("control") and c != self.last_exercise:
                since = self._since(c)
                if (since is None and len(self.log) >= 2) or (since is not None and since >= 4):
                    return c
        for e, sp in self.exercises.items():
            if sp.get("custom") and e != self.last_exercise and self._since(e) is None \
                    and len(self.log) >= 1:
                return e
        scores = {}
        for e, sp in self.exercises.items():
            if e == self.last_exercise or sp.get("control"):
                continue
            gain = expected_info_gain(self.belief, self.tables[e])
            theta = self.rng.betavariate(self.bandit[e]["win"], self.bandit[e]["loss"])
            scores[e] = (gain ** 1.5) * (0.7 + 0.3 * theta)
        return max(scores, key=scores.get)

    def process_response(self, exercise, hr, felt):
        kind = self.exercises[exercise]["type"]
        outcome, metric, feats = label_session(kind, hr, self.cuts)
        old_belief = dict(self.belief)

        # 1. Bayesian belief update
        self.belief = bayes_update(self.belief, self.tables[exercise], outcome)

        # 2. Thompson Sampling reward update (BPM + objective vagal delta + felt)
        r = reward(kind, metric, felt, feats)
        self.bandit[exercise]["win" if r > 0.5 else "loss"] += 1

        # 3. Adaptive pseudo-count table learning
        if self.learn_tables and self.top()[1] >= LEARN_MIN_CONF:
            learn(self.counts[exercise], self.belief, outcome)
            self.tables[exercise] = counts_to_table(self.counts[exercise])

        self.last_exercise = exercise
        self.log.append({
            "round": len(self.log) + 1,
            "exercise": exercise,
            "outcome": outcome,
            "metric": round(metric, 3),
            "features": feats,
            "felt": felt,
            "reward": round(r, 3),
            "prior": {h: round(v, 3) for h, v in old_belief.items()},
            "posterior": {h: round(v, 3) for h, v in self.belief.items()},
            "entropy": round(entropy(self.belief), 3),
        })
        return outcome, r

    def summary(self):
        cause, p = self.top()
        best = max(self.bandit, key=lambda e: self.bandit[e]["win"] /
                   (self.bandit[e]["win"] + self.bandit[e]["loss"]))
        return {"top_cause": cause, "probability": round(p, 3),
                "converged": self.converged(), "best_exercise": best}


# ----------------------------------------------------------------------------
# 9. BACKWARD COMPATIBILITY with the earlier 3-outcome engine (auraloop_1.py)
#    Old outcome names map onto the 4 physiological outcomes:
#      big -> vagal_shift, small -> blunted_drop, none -> none
# ----------------------------------------------------------------------------
LEGACY_OUTCOMES = {"big": "vagal_shift", "small": "blunted_drop"}


def label_calming(baseline, after):
    drop = (baseline - after) / baseline
    return ("vagal_shift" if drop > CALMING_BIG else "blunted_drop" if drop >= CALMING_SMALL else "none"), drop


def label_water(baseline, after):
    drop = (baseline - after) / baseline
    return ("volume_recovery" if drop > WATER_BIG else "blunted_drop" if drop >= WATER_SMALL else "none"), drop


def label_activity(baseline, peak, recovery, fast=ACT_FAST, mod=ACT_MOD):
    r = recovery_pct(baseline, peak, recovery)
    return ("fast" if r > fast else "moderate" if r >= mod else "slow"), r


def reward_parts(kind, metric, felt_score, feats=None):
    """reward = 0.60 x felt + 0.25 x heart-rate part + 0.15 x slope part   (0.65 / 0.35 without a stream)
    then the person's own rating has the final say on win/loss for Thompson sampling:
      felt <= 4  ->  reward capped at 0.45 (counts as a LOSS, the option moves down)
      felt >= 7  ->  reward at least 0.55 (counts as a WIN, the option moves up)
      felt 5-6   ->  the physiology decides."""
    if kind == "activating":
        hr_part = clip01(metric)
    elif kind == "hydration":
        hr_part = clip01(metric / 0.08)
    else:
        hr_part = clip01(metric / 0.14)
    felt = (felt_score - 1) / 9.0
    if feats and feats.get("has_stream"):
        # slope part (features.py): how fast the heart rate fell during the option (or recovered after activity)
        sl = -(feats.get("recovery_slope") or 0) / 75.0 if kind == "activating" else -(feats.get("hr_slope") or 0) / 20.0
        vb = clip01(sl / 0.20)
        raw, w, parts = 0.60 * felt + 0.25 * hr_part + 0.15 * vb, "felt 0.60 / heart rate 0.25 / slope 0.15", {"slope_bonus": vb}
    else:
        raw, w, parts = 0.65 * felt + 0.35 * hr_part, "felt 0.65 / heart rate 0.35", {}
    if felt_score <= 4:
        r, rule = min(raw, 0.45), "felt <= 4: counted as a loss"
    elif felt_score >= 7:
        r, rule = max(raw, 0.55), "felt >= 7: counted as a win"
    else:
        r, rule = raw, "felt 5-6: physiology decides"
    return {"hr_part": hr_part, **parts, "felt": felt, "weights": w, "raw": raw, "rule": rule, "reward": r}


RECOMMENDATIONS = {
    "stress": [
        "Use slow breathing or grounding for 2 minutes whenever you feel tense.",
        "Schedule short breaks: 5 minutes every 90 minutes of work.",
        "Write down what is worrying you and pick one small next step.",
        "Talk to someone you trust; if stress is constant, consider a counsellor.",
    ],
    "caffeine": [
        "Stop caffeine at least 8 hours before bed (about 2 pm for most people).",
        "Cap intake (roughly 3 cups of coffee a day) and avoid it on an empty stomach.",
        "Swap one cup for water or herbal tea; taper slowly to avoid withdrawal headaches.",
        "Eat something with protein or fibre alongside coffee.",
    ],
    "sleep_debt": [
        "Keep a fixed wake-up time, even on weekends.",
        "Nap 20 minutes before 3 pm, not longer.",
        "Get 10 minutes of daylight within an hour of waking.",
        "Screens off 30-60 minutes before bed; keep the room cool and dark.",
    ],
    "dehydration": [
        "Drink a glass of water on waking and with every meal.",
        "Add electrolytes (ORS, coconut water, lightly salted lemon water) if you sweat a lot.",
        "Carry a bottle; pale-yellow urine is a good guide.",
        "Rest in a cool place and limit sun exposure in the heat.",
    ],
}


def recommend(cause):
    return RECOMMENDATIONS[cause]


# ----------------------------------------------------------------------------
# 8. RUNNERS & CLI
# ----------------------------------------------------------------------------
def agent_message(entry):
    f = entry["features"]
    diag = (f"change {f.get('baseline_dev', 0):+.1f} bpm, slope {f.get('hr_slope', 0):+.1f} bpm/min, "
            f"SD {f.get('rolling_sd', 0):.1f}, above-threshold {f.get('time_above_thresh', 0):.0f} s")
    return (f"After {entry['exercise']} -> '{entry['outcome']}' [{diag}] "
            f"(felt {entry['felt']}/10). Beliefs: "
            + ", ".join(f"{h} {p:.0%}" for h, p in entry["posterior"].items()) + ".")


def print_belief(belief, title):
    print(f"  {title}")
    for h, p in sorted(belief.items(), key=lambda kv: -kv[1]):
        print(f"    {h:<12} {p:5.2f}  {'#' * int(p * 40)}")


def run_simulated(true_cause=None, text="", seed=None, threshold=THRESHOLD,
                  max_rounds=MAX_ROUNDS, verbose=True):
    rng = random.Random(seed)
    true_cause = true_cause or rng.choice(HYPOTHESES)
    user = SimulatedUser(true_cause, seed=seed)
    msg = safety_check(text, user.resting)
    if msg:
        if verbose:
            print(msg)
        return None

    prior = chat_to_prior(text) if text else normalize({h: 1.0 for h in HYPOTHESES})
    agent = AuraLoop(prior, threshold=threshold, seed=seed)
    if verbose:
        print(f"[hidden true cause: {true_cause}]  resting HR ~ {user.resting:.0f} bpm")
        print_belief(agent.belief, "Starting beliefs (priors)")

    for _ in range(max_rounds):
        ex = agent.pick_exercise()
        hr_stream, felt = user.run(ex)
        outcome, r = agent.process_response(ex, hr_stream, felt)
        if verbose:
            print(f"\nRound {len(agent.log)}: {agent.exercises[ex]['label']}")
            print(f"  outcome={outcome}  reward={r:.2f}  entropy={agent.log[-1]['entropy']}")
            print("  agent:", agent_message(agent.log[-1]))
            print_belief(agent.belief, "Updated beliefs")
        if agent.converged():
            break

    result = agent.summary()
    result["true_cause"] = true_cause
    result["rounds"] = len(agent.log)
    if verbose:
        print("\nFINAL:", result)
        with open("convergence_log.json", "w") as f:
            json.dump(agent.log, f, indent=2)
        print("Saved convergence_log.json")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cause", choices=HYPOTHESES)
    ap.add_argument("--text", default="")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--manual", action="store_true", help="(use server.py for live data)")
    ap.add_argument("--monitor", action="store_true", help="(use server.py for live data)")
    a = ap.parse_args()
    if a.manual or a.monitor:
        print("Live monitoring and manual entry now run in the web app: python server.py")
    else:
        run_simulated(true_cause=a.cause, text=a.text, seed=a.seed, threshold=a.threshold)
    run_simulated(a.cause, a.text, a.seed, a.threshold)