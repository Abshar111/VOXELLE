"""
memory.py - multi-turn conversational memory for AuraLoop.

What it remembers (with timestamps), from any sentence the user types:
  * caffeine intake   ("finished my coffee", "2 cups of chai 30 min ago")  -> pharmacokinetic curve
  * exertion          ("I just climbed the stairs")                         -> decaying HR offset
  * meals             ("just had lunch")                                    -> small post-meal offset
  * water, sleep hours, medicines taken
  * pushback / denials ("I'm NOT stressed", "I didn't have coffee")         -> evidence down-weight
  * preferences        ("I don't like music", "breathing didn't help")      -> blocked / penalised options
  * snooze             ("stop asking", "I'm fine")

How it is used:
  offsets(now)        -> expected HR rise from known causes. The engine subtracts it, so spike
                         detection and session rewards look only at the EXTRA rise.
                         (Emergency thresholds always use the RAW heart rate, never the adjusted one.)
  context_evidence()  -> likelihood multipliers for the 4 causes, from PREVIOUS turns only
                         (the current sentence is already scored by the text scorer; no double counting).
  learn_caffeine()    -> Bayesian (Normal-Normal) update of THIS user's bpm-per-100 mg caffeine effect.
                         Studies disagree on caffeine's acute HR effect (some show a rise, some none or a
                         fall), so the prior is weak and the user's own data decides.
"""
import math
import re
import time

HYPOTHESES = ["stress", "caffeine", "sleep_debt", "dehydration"]

# Typical caffeine per serving (mg). Rough label/USDA-style values; adjust to your local drinks.
DRINKS = [
    ("energy drink", 80), ("cold coffee", 95), ("instant coffee", 60), ("filter coffee", 95),
    ("espresso", 63), ("decaf", 3), ("coffee", 95), ("green tea", 28), ("black tea", 47),
    ("chai", 40), ("tea", 47), ("cola", 34), ("coke", 34),
]
_DRINK_RE = "|".join(re.escape(d) + r"(?:e?s)?" for d, _ in DRINKS)
NUMWORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "a couple of": 2, "couple of": 2, "a few": 3, "few": 3, "another": 1}
_QTY = r"(\d+(?:\.\d+)?|a couple of|couple of|a few|another|an|a|one|two|three|four|five|six)"
DRINK_RE = re.compile(
    r"(?:\b" + _QTY + r"\s+(?:(?:large|small|big|strong|hot|cold|black|more|full|extra)\s+)*"
    r"(?:(?:cups?|mugs?|glass(?:es)?|cans?|shots?|bottles?)\s+of\s+)?)?\b(" + _DRINK_RE + r")\b")
AGO_RE = re.compile(r"(\d+(?:\.\d+)?|an|a|half an)\s*(min|mins|minutes|hour|hours|hr|hrs)\s+ago")
NEG_RE = re.compile(r"(\bno\b|\bnot\b|n't|\bnever\b|\bwithout\b|\bskip|\bzero\b|\bquit\b)[^.,;!?]{0,25}$")

EXERTION_WORDS = ["walked", "walking", "climbed", "stairs", "exercis", "workout", "gym", "jog",
                  "running", " ran ", "cycling", "gardening", "cleaning", "carried", "lifting",
                  "danced", "dancing", "yoga class", "swim"]
MEAL_WORDS = ["ate ", "eaten", "lunch", "dinner", "breakfast", "meal", "snack", "big plate"]
WATER_RE = re.compile(r"\b(drank|had|finished|drinking|sipped)\b[^.]{0,20}\bwater\b|\bglass of water\b")
MED_RE = re.compile(r"\b(took|taken|had)\b[^.]{0,15}\b(medicine|meds|medication|tablet|pill|pills|dose)\b")
BETA_BLOCKERS = ["beta blocker", "beta-blocker", "metoprolol", "atenolol", "bisoprolol", "propranolol",
                 "carvedilol", "nebivolol"]

DENIALS = {
    "stress": [r"\b(not|n't|no longer|never)\s+(really\s+|at all\s+)?(stressed|anxious|worried|tense|nervous|panick)",
               r"\bno stress\b", r"\bi'?m (calm|relaxed|fine emotionally)\b", r"\bnot stress"],
    "caffeine": [r"\b(no|zero|without)\s+(coffee|caffeine|tea|chai)\b",
                 r"\b(didn'?t|did not|haven'?t|have not|never)\s+(have\s+|had\s+|drink\s+|drank\s+)?(any\s+)?(coffee|caffeine|tea|chai)",
                 r"\bdecaf only\b", r"\bdon'?t drink (coffee|tea)"],
    "sleep_debt": [r"\bslept (well|great|fine|enough)\b", r"\bnot (tired|sleepy)\b", r"\bgood (night'?s )?sleep\b"],
    "dehydration": [r"\bnot thirsty\b", r"\bdrank (plenty|lots|a lot|enough)\b", r"\b(plenty|lots) of water\b",
                    r"\bwell hydrated\b"],
}
NEG_PREF = ["don't like", "dont like", "do not like", "hate", "dislike", "don't want", "dont want",
            "do not want", "can't do", "cannot do", "can't", "no more", "not in the mood", "won't",
            "rather not", "not that", "something else"]
FAIL_CUES = ["didn't help", "did not help", "doesn't help", "doesnt help", "didn't work", "did not work",
             "doesn't work", "doesnt work", "not working", "already tried", "useless", "made it worse",
             "never works", "no use"]
SNOOZE_CUES = ["stop asking", "leave me alone", "not now", "i'm fine", "im fine", "i am fine", "busy"]

EX_WORDS = {
    "breathing": ["breath"], "music": ["music", "song"], "water": ["water"],
    "social_call": ["call", "phone", "talk to", "friend"], "journaling": ["journal", "writing", "write"],
    "stretching": ["stretch", "yoga"], "easy_walk": ["walk"], "grounding": ["grounding", "5-4-3"],
    "pmr": ["muscle", "pmr", "tense and"], "rest_eyes_closed": ["lie down", "lying down", "eyes closed"],
    "sleep": ["nap"], "electrolyte": ["electrolyte", "ors"], "cool_down_rest": ["cool spot", "shade"],
    "face_splash": ["splash"], "brisk_walk": ["brisk", "stairs"], "march_in_place": ["march"],
    "activity": ["jumping"], "prayer_or_chant": ["pray", "chant", "bhajan"],
    "family_photos": ["photo", "album"], "herbal_tea": ["herbal"], "pet_time": ["pet", "dog", "cat"],
    "meditation": ["meditat"], "legs_up_rest": ["legs up", "feet up", "pillow"],
    "alpha_10hz": ["alpha", "binaural", "10 hz"], "theta_6hz": ["theta", "6 hz"], "tone_432hz": ["432", "frequency", "frequencies"],
}


def _num(tok):
    if tok is None:
        return 1.0
    tok = tok.strip().lower()
    if tok in NUMWORDS:
        return float(NUMWORDS[tok])
    try:
        return float(tok)
    except ValueError:
        return 1.0


def _mg_for(drink):
    for d, mg in DRINKS:
        if drink.startswith(d):
            return mg
    return 80


class Memory:
    def __init__(self, elder=False):
        self.elder = elder
        self.events = []           # {t, type, ...}
        self.denied = {}           # cause -> t
        self.blocked = {}          # exercise -> reason
        self.penalised = []        # exercises reported as not helping (engine applies bandit loss)
        self.likes = []
        self.sleep_hours = None
        self.sleep_t = None
        self.beta_blocker = False
        self.snooze_until = 0.0
        # caffeine pharmacokinetics (one-compartment, first-order absorption, Bateman curve)
        # half-life ~5 h in healthy adults (range ~1.5-9.5 h); prolonged in older adults.
        self.half_life_h = 6.5 if elder else 5.0
        self.absorb_half_h = 0.2   # gives a peak ~50-60 min after intake (reported range 15-120 min)
        # personal caffeine effect, bpm per 100 mg at peak: weak prior, learned from data
        self.k_mean, self.k_var = 2.5, 2.5 ** 2
        self.k_obs = 0
        # personalised by the movement test (training): typical rise when walking / running, and fade speed
        self.walk_amp, self.run_amp, self.ex_tau = 15.0, 35.0, None
        self.last_types = set()

    # ------------------------------------------------------------------ pharmacokinetics
    def _bateman(self, hours):
        if hours <= 0:
            return 0.0
        ka = math.log(2) / self.absorb_half_h
        ke = math.log(2) / self.half_life_h
        c = (math.exp(-ke * hours) - math.exp(-ka * hours)) * ka / (ka - ke)
        tmax = math.log(ka / ke) / (ka - ke)
        cmax = (math.exp(-ke * tmax) - math.exp(-ka * tmax)) * ka / (ka - ke)
        return c / cmax          # 1.0 at peak for one dose

    def caffeine_level(self, now):
        """Caffeine in '100 mg-at-peak' units (1.0 = the peak of one 100 mg dose)."""
        lvl = 0.0
        for e in self.events:
            if e["type"] == "caffeine" and not e.get("cancelled"):
                lvl += e["mg"] / 100.0 * self._bateman((now - e["t"]) / 3600.0)
        return lvl

    def k_caffeine(self):
        return min(max(self.k_mean, -4.0), 8.0)

    def offsets(self, now):
        caf = self.k_caffeine() * self.caffeine_level(now)
        ex = 0.0
        tau = self.ex_tau or (420.0 if self.elder else 300.0)     # measured in the movement test if available
        for e in self.events:
            if e["type"] == "exertion":
                dt = now - e["t"]
                if 0 <= dt < 6 * tau:
                    ex += e["amp"] * math.exp(-dt / tau)
        meal = 0.0
        for e in self.events:
            if e["type"] == "meal":
                m = (now - e["t"]) / 60.0
                if 0 <= m < 180:
                    meal += 5.0 * math.exp(-((m - 40.0) / 35.0) ** 2)
        tot = caf + ex + meal
        return {"caffeine": round(caf, 2), "exertion": round(ex, 2), "meal": round(meal, 2), "total": round(tot, 2)}

    def learn_caffeine(self, now, residual, noise_var=36.0):
        """Normal-Normal update of k from: residual = bpm - baseline ~ k * level + noise."""
        x = self.caffeine_level(now)
        if x < 0.3:
            return
        prec = 1.0 / self.k_var + x * x / noise_var
        self.k_mean = (self.k_mean / self.k_var + x * residual / noise_var) / prec
        self.k_var = max(1.0 / prec, 0.05)
        self.k_obs += 1

    # ------------------------------------------------------------------ parsing
    def ingest_text(self, text, now=None, current_excess=0.0):
        """Parse one user sentence. Returns a list of short 'noted' strings for the reply."""
        now = now or time.time()
        t = " " + text.lower().replace("’", "'") + " "
        notes = []
        self.last_types = set()
        ago = 0.0
        m = AGO_RE.search(t)
        if m:
            q = m.group(1)
            n = 0.5 if q == "half an" else (1.0 if q in ("a", "an") else float(q))
            ago = n * (3600 if m.group(2).startswith("h") else 60)

        # denials / pushback first
        denied_now = set()
        for cause, pats in DENIALS.items():
            if any(re.search(p, t) for p in pats):
                denied_now.add(cause)
                self.denied[cause] = now
                notes.append(f"you said it's not {cause.replace('_', ' ')}")
                if cause == "caffeine":
                    for e in self.events:
                        if e["type"] == "caffeine" and now - e["t"] < 8 * 3600:
                            e["cancelled"] = True

        # caffeine
        if "caffeine" not in denied_now:
            total = 0.0
            for mm in DRINK_RE.finditer(t):
                if NEG_RE.search(t[:mm.start()]):
                    continue
                drink = mm.group(2)
                mg = _mg_for(drink) * _num(mm.group(1))
                if drink.startswith("decaf"):
                    mg = 3 * _num(mm.group(1))
                total += mg
            if total > 0:
                when = now - (ago if ago else 300.0)   # 'finished my coffee' ~ started a few min ago
                self.events.append({"t": when, "rt": now, "type": "caffeine", "mg": total, "text": text[:80]})
                self.last_types.add("caffeine")
                self.denied.pop("caffeine", None)
                notes.append(f"about {total:.0f} mg caffeine" + (f" {ago / 60:.0f} min ago" if ago else " just now"))

        # sleep
        m = re.search(r"slept\s+(?:only\s+|about\s+|around\s+|for\s+)?(\d+(?:\.\d+)?)\s*(?:h|hours|hrs)?", t)
        if m:
            self.sleep_hours, self.sleep_t = float(m.group(1)), now
            self.last_types.add("sleep")
            notes.append(f"{self.sleep_hours:g} h sleep")
            if self.sleep_hours >= 7:
                self.denied["sleep_debt"] = now
        elif re.search(r"(didn'?t|did not|couldn'?t|could not)\s+sleep|no sleep|awake all night", t):
            self.sleep_hours, self.sleep_t = 3.0, now
            notes.append("very little sleep")

        # water
        if WATER_RE.search(t) and not re.search(r"(haven'?t|have not|didn'?t|did not|no)\s+(had\s+|drunk\s+|drank\s+)?(any\s+)?water", t):
            self.events.append({"t": now - ago, "rt": now, "type": "water"})
            self.last_types.add("water")
            notes.append("water")

        # exertion
        if any(w in t for w in EXERTION_WORDS) and not re.search(r"(didn'?t|did not|haven'?t|no)\s+\w*\s*(walk|exercis|climb)", t):
            vigorous = any(w in t for w in ("ran", "running", "jog", "gym", "workout", "exercis", "stairs", "cycling", "swim"))
            learned = self.run_amp * 0.8 if vigorous else self.walk_amp
            amp = min(max(current_excess if current_excess >= 8 else learned, 5.0), 90.0)
            self.events.append({"t": now - ago, "type": "exertion", "amp": amp})
            self.last_types.add("exertion")
            notes.append(f"physical activity (~{amp:.0f} bpm expected, fading over minutes)")

        # meal
        if any(w in t for w in MEAL_WORDS) and not re.search(r"(didn'?t|did not|haven'?t|skipped|no)\s+\w*\s*(eat|lunch|dinner|breakfast)", t):
            self.events.append({"t": now - ago, "type": "meal"})
            self.last_types.add("meal")
            notes.append("a meal")

        # medicines
        if MED_RE.search(t):
            self.events.append({"t": now - ago, "type": "medicine", "text": text[:80]})
            self.last_types.add("medicine")
            notes.append("medicine taken")
        if any(b in t for b in BETA_BLOCKERS):
            self.beta_blocker = True
            notes.append("you take a beta-blocker (it lowers heart rate)")

        # preferences / failed options
        neg = any(c in t for c in NEG_PREF)
        fail = any(c in t for c in FAIL_CUES)
        for ex, words in EX_WORDS.items():
            if any(w in t for w in words):
                if fail:
                    self.penalised.append(ex)
                    notes.append(f"{ex.replace('_', ' ')} doesn't help you")
                elif neg:
                    self.blocked[ex] = text[:60]
                    notes.append(f"you'd rather not do {ex.replace('_', ' ')}")
        if re.search(r"\b(i )?(love|like|enjoy)\b", t) and not neg:
            self.likes.append(text[:80])

        if any(c in t for c in SNOOZE_CUES) and not fail:
            self.snooze_until = now + 600
            notes.append("you'd like some space for 10 minutes")
        return notes

    # ------------------------------------------------------------------ evidence
    def context_evidence(self, now, since=None):
        """Likelihood multipliers for each cause from what was said in EARLIER turns.
        Facts reported at/after `since` (this episode's own sentences) are skipped because the
        text scorer already counted them. Denials always apply (the scorer ignores negated words)."""
        ev = {h: 1.0 for h in HYPOTHESES}
        old = lambda e: since is None or e.get("rt", e["t"]) < since
        lvl = 0.0
        for e in self.events:
            if e["type"] == "caffeine" and not e.get("cancelled") and old(e):
                lvl += e["mg"] / 100.0 * self._bateman((now - e["t"]) / 3600.0)
        if lvl > 0.1:
            ev["caffeine"] *= 1.0 + 1.2 * min(lvl, 2.5)
        if (self.sleep_hours is not None and self.sleep_t and now - self.sleep_t < 20 * 3600
                and (since is None or self.sleep_t < since)):
            if self.sleep_hours < 6:
                ev["sleep_debt"] *= 1.0 + 0.5 * (6 - self.sleep_hours)
        if any(e["type"] == "water" and now - e["t"] < 5400 and old(e) for e in self.events):
            ev["dehydration"] *= 0.6
        for cause, t in self.denied.items():
            if now - t < 6 * 3600:
                ev[cause] *= 0.3
        return ev

    def apply_llm(self, res, now, current_excess=0.0, option_ids=()):
        """Adds what the LLM understood (any wording: 'a can of Red Bull', 'pulled an all-nighter', ...).
        Facts the keyword parser already caught in this sentence are skipped, so nothing is counted twice."""
        notes = []
        for f in res.get("facts", []):
            typ, ago = f.get("type"), float(f.get("minutes_ago") or 0) * 60
            if typ in self.last_types:
                continue
            if typ == "caffeine" and f.get("mg"):
                mg = float(f["mg"])
                self.events.append({"t": now - (ago or 300), "rt": now, "type": "caffeine", "mg": mg, "text": "llm"})
                self.denied.pop("caffeine", None)
                notes.append(f"about {mg:.0f} mg caffeine")
            elif typ == "exertion":
                inten = f.get("intensity", "moderate")
                learned = {"light": self.walk_amp, "moderate": (self.walk_amp + self.run_amp) / 2}.get(inten, self.run_amp)
                amp = min(max(current_excess if current_excess >= 8 else learned, 5.0), 90.0)
                self.events.append({"t": now - ago, "type": "exertion", "amp": amp})
                notes.append(f"{inten} activity (~{amp:.0f} bpm expected, fading)")
            elif typ == "meal":
                self.events.append({"t": now - ago, "type": "meal"})
                notes.append("a meal")
            elif typ == "water":
                self.events.append({"t": now - ago, "rt": now, "type": "water"})
                notes.append("water")
            elif typ == "sleep" and f.get("hours") is not None:
                self.sleep_hours, self.sleep_t = float(f["hours"]), now
                notes.append(f"{self.sleep_hours:g} h sleep")
            elif typ == "medicine":
                self.events.append({"t": now - ago, "type": "medicine", "text": str(f.get("name", ""))[:60]})
                notes.append("medicine taken")
            elif typ == "other" and f.get("note"):
                self.events.append({"t": now, "type": "note", "text": str(f["note"])[:120]})
                notes.append(str(f["note"])[:60])
            self.last_types.add(typ)
        for c in res.get("denied_causes", []):
            self.denied[c] = now
            notes.append(f"you said it's not {c.replace('_', ' ')}")
        for ex in res.get("dislikes", []):
            if ex in option_ids:
                self.blocked[ex] = "llm"
                notes.append(f"you'd rather not do {ex.replace('_', ' ')}")
        return notes

    def take_penalised(self):
        p, self.penalised = self.penalised, []
        return p

    def summary(self, now=None):
        now = now or time.time()
        out = []
        lvl = self.caffeine_level(now)
        cafs = [e for e in self.events if e["type"] == "caffeine" and not e.get("cancelled") and now - e["t"] < 12 * 3600]
        if cafs:
            out.append(f"Caffeine today: {sum(e['mg'] for e in cafs):.0f} mg; active level {lvl:.2f}x of one 100 mg peak; "
                       f"your learned effect {self.k_caffeine():+.1f} bpm per 100 mg ({self.k_obs} readings)")
        off = self.offsets(now)
        if off["total"] > 0.3:
            out.append(f"Expected rise from known causes right now: {off['total']:+.1f} bpm "
                       f"(caffeine {off['caffeine']:+.1f}, activity {off['exertion']:+.1f}, meal {off['meal']:+.1f})")
        if self.sleep_hours is not None:
            out.append(f"Sleep last reported: {self.sleep_hours:g} h")
        for c, t in self.denied.items():
            if now - t < 6 * 3600:
                out.append(f"You told me it is not {c.replace('_', ' ')} ({(now - t) / 60:.0f} min ago)")
        if self.blocked:
            out.append("Options you'd rather skip: " + ", ".join(b.replace("_", " ") for b in self.blocked))
        meds = [e for e in self.events if e["type"] == "medicine" and now - e["t"] < 24 * 3600]
        if meds:
            out.append(f"Medicine taken {(now - meds[-1]['t']) / 60:.0f} min ago")
        if self.beta_blocker:
            out.append("Takes a beta-blocker")
        likes = list(dict.fromkeys(x for x in self.likes if len(x) < 90))[-4:]
        if likes:
            out.append("What helps you (your own words): " + "; ".join(likes))
        return out

    # ------------------------------------------------------------------ persistence
    def to_dict(self):
        return {k: getattr(self, k) for k in ("elder", "events", "denied", "blocked", "likes", "sleep_hours",
                                               "sleep_t", "beta_blocker", "k_mean", "k_var", "k_obs",
                                               "walk_amp", "run_amp", "ex_tau")}

    @classmethod
    def from_dict(cls, d):
        m = cls(d.get("elder", False))
        for k, v in d.items():
            if hasattr(m, k):
                setattr(m, k, v)
        return m
