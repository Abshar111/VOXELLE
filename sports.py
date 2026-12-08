"""
sports.py - Sports mode: personalised heart-rate zones and workout analytics (pure Python, no web code).

Parameters (in the order of the project brief)
  1  Current BPM                live reading
  2  Personalised HR zones      Karvonen (heart-rate reserve) zones from YOUR resting HR and max HR:
                                zone k lower bound = rest + p_k x (max - rest), p = 50/60/70/80/90 %
                                max HR = Tanaka 208 - 0.7 x age, raised automatically if you ever go higher
  3  Time in each zone          seconds spent in zones 1-5 (gaps between readings capped at 10 s)
  4  HR slope                   bpm/min over the last 30 s (least squares)
  5  Baseline deviation         bpm above your personal resting baseline
  6  HRR60                      heart-rate recovery: HR at stop minus HR 60 s after stopping
  7  HRR120                     the same at 120 s
  8  Resting HR trend           slope of your daily resting HR (bpm per week, least squares)
  9  Training load (TRIMP)      Banister TRIMP = sum(minutes x HRr x 0.64 e^(1.92 HRr))  (women: 0.86 e^(1.67 HRr)),
                                HRr = (HR - rest) / (max - rest)
  10 Heart-rate drift           (mean HR in the second half - first half) / first half, after a 2-min warm-up
  11 RMSSD, 12 SDNN             from the live HRV pipeline (hrv.py), averaged over the workout
  13 HR reserve utilisation     HRr x 100 %
  14 PPG signal quality         0-100 from reading rate, implausible jumps, out-of-range values and flat lines

Features powered by them
  coach()            Intelligent exercise intensity  (BPM, zones, HR reserve, HR slope)
  recovery_insight() Recovery intelligence           (HRR60, HRR120, RMSSD, resting HR trend)
  progress_insight() Endurance progress tracker      (comparable workouts: average HR, drift, recovery)
  load_insight()     Training load manager           (TRIMP, acute 7-day vs chronic 28-day load, ACWR)
  unusual()          Unusual heart-rate response     (personal HR curve per activity + acceleration)
Not medical advice: zone formulas are population estimates personalised with your own readings.
"""
import math
import random
import statistics

import activity as AC
import time

ZONE_PCT = [0.50, 0.60, 0.70, 0.80, 0.90]
ZONE_NAMES = ["Very light", "Light", "Moderate", "Hard", "Maximum"]
ZONE_COLORS = ["#9e9e9e", "#1e88e5", "#43a047", "#fb8c00", "#e53935"]
ACTIVITIES = ["Running", "Walking", "Cycling", "Strength / gym", "Other"]
DEFAULT_MET = {"Running": 9.0, "Walking": 3.5, "Cycling": 7.0, "Strength / gym": 5.0}   # Compendium of Physical Activities
GOALS = {"free": ("Free workout", None), "easy": ("Easy endurance", 2), "tempo": ("Tempo", 3), "intervals": ("Intervals", 4)}
RECOVERY_SECS = 120


def hrmax_predicted(age):
    """Tanaka, Monahan & Seals (2001): 208 - 0.7 x age."""
    return 208.0 - 0.7 * float(age or 30)


def zones(rest, hrmax):
    """Karvonen zones. Returns 5 dicts with lo/hi bpm."""
    rest, hrmax = float(rest), float(max(hrmax, rest + 30))
    hrr = hrmax - rest
    out = []
    for k, p in enumerate(ZONE_PCT):
        hi = rest + (ZONE_PCT[k + 1] if k < 4 else 1.0) * hrr
        out.append({"zone": k + 1, "name": ZONE_NAMES[k], "lo": round(rest + p * hrr), "hi": round(hi),
                    "pct": f"{int(p * 100)}-{int((ZONE_PCT[k + 1] if k < 4 else 1.0) * 100)}%", "color": ZONE_COLORS[k]})
    return out


def zone_of(hr, rest, hrmax):
    """0 = below zone 1 (resting), 1-5 = zone."""
    hrr = max(hrmax - rest, 1.0)
    r = (hr - rest) / hrr
    z = 0
    for k, p in enumerate(ZONE_PCT):
        if r >= p:
            z = k + 1
    return z


def hrr_util(hr, rest, hrmax):
    return max(0.0, min(1.2, (hr - rest) / max(hrmax - rest, 1.0))) * 100.0


def trimp_increment(hr, rest, hrmax, minutes, female=False):
    """Banister training impulse for `minutes` at heart rate `hr`."""
    x = max(0.0, min(1.0, (hr - rest) / max(hrmax - rest, 1.0)))
    k, b = (0.86, 1.67) if female else (0.64, 1.92)
    return minutes * x * k * math.exp(b * x)


def slope(ts, ys):
    """Least-squares slope (units of y per unit of t)."""
    n = len(ts)
    if n < 2:
        return 0.0
    mt, my = sum(ts) / n, sum(ys) / n
    d = sum((t - mt) ** 2 for t in ts)
    return sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / d if d > 1e-9 else 0.0


def signal_quality(pts, now, window=60.0):
    """0-100 score + label + reasons, from the last `window` s of (t, bpm) readings."""
    w = [(t, b) for t, b in pts if now - t <= window]
    if len(w) < 3:
        return {"score": 0, "label": "No signal", "reasons": ["fewer than 3 readings in the last minute"]}
    score, why = 100.0, []
    rate = len(w) / max(w[-1][0] - w[0][0], 1.0)
    if rate < 1 / 6:
        score -= 30; why.append("readings are sparse (less than 1 every 6 s)")
    elif rate < 1 / 3:
        score -= 12; why.append("readings every 3-6 s")
    gaps = [b[0] - a[0] for a, b in zip(w, w[1:])]
    if max(gaps) > 15:
        score -= 20; why.append(f"dropout of {max(gaps):.0f} s")
    jumps = sum(1 for a, b in zip(w, w[1:]) if abs(b[1] - a[1]) > 25 and b[0] - a[0] < 5)
    if jumps:
        score -= min(30, 10 * jumps); why.append(f"{jumps} implausible jump(s) > 25 bpm")
    bad = sum(1 for _, b in w if b < 35 or b > 215)
    if bad:
        score -= min(30, 10 * bad); why.append(f"{bad} out-of-range reading(s)")
    vals = [b for _, b in w]
    if len(vals) >= 10 and max(vals) - min(vals) < 0.5:
        score -= 25; why.append("flat signal (identical values): sensor may be loose")
    score = max(0, min(100, round(score)))
    return {"score": score, "label": "Good" if score >= 75 else "Fair" if score >= 50 else "Poor",
            "reasons": why or ["steady readings"]}


class Workout:
    """One live workout. Feed it every reading with add(); stop() starts the 2-minute recovery phase."""

    def __init__(self, activity, goal, rest, hrmax, female=False, t0=None, custom=None, weight=None, age=None):
        self.activity, self.goal = activity, goal
        self.custom = custom                # activity.py profile for a user-typed activity (zones, MET, pattern, tips)
        self.weight, self.age = weight, age
        self.kcal = 0.0                     # heart-rate based (Keytel) when weight is known
        self.target_secs = 0.0
        self.rest, self.hrmax, self.female = float(rest), float(hrmax), bool(female)
        self.t0 = t0 or time.time()
        self.pts = []                       # (t, bpm) during exercise
        self.rec = []                       # (t, bpm) during recovery
        self.zone_secs = [0.0] * 6          # index 0 = below zone 1
        self.trimp = 0.0
        self.stop_t = None
        self.stop_hr = None
        self.peak = 0.0
        self.hrv = {"rmssd": [], "sdnn": []}
        self.done = False

    @property
    def phase(self):
        return "done" if self.done else "recovery" if self.stop_t else "active"

    def add(self, t, bpm, hrv=None):
        if self.done:
            return
        if self.stop_t is None:
            if self.pts:
                dt = min(max(t - self.pts[-1][0], 0.0), 45.0)     # band reads every ~5-30 s; bigger gaps = signal lost
                prev = self.pts[-1][1]
                hr_mid = (prev + bpm) / 2
                z = zone_of(hr_mid, self.rest, self.hrmax)
                self.zone_secs[z] += dt
                self.trimp += trimp_increment(hr_mid, self.rest, self.hrmax, dt / 60.0, self.female)
                tz = self.target_zones()
                if tz and tz[0] <= z <= tz[1]:
                    self.target_secs += dt
                k = AC.keytel_kcal_per_min(hr_mid, self.age, self.weight, self.female)
                if k is not None:
                    self.kcal += k * dt / 60.0
            self.pts.append((t, bpm))
            self.peak = max(self.peak, bpm)
            if bpm > self.hrmax:            # personalise: you just showed a higher max
                self.hrmax = bpm
            for k in ("rmssd", "sdnn"):
                v = (hrv or {}).get(k)
                if v:
                    self.hrv[k].append(float(v))
        else:
            self.rec.append((t, bpm))
            if t - self.stop_t >= RECOVERY_SECS + 2:
                self.done = True

    def target_zones(self):
        g = GOALS.get(self.goal, (None, None))[1]
        if g:
            return (g, g)
        return tuple(self.custom["target_zones"]) if self.custom else None

    def kcal_met(self):
        return AC.met_kcal(self.custom["met"] if self.custom else DEFAULT_MET.get(self.activity), self.weight,
                           self.duration() / 60.0)

    def stop(self, t=None):
        t = t or (self.pts[-1][0] if self.pts else time.time())
        self.stop_t = t
        last = [b for tt, b in self.pts if tt >= t - 10] or [b for _, b in self.pts[-3:]] or [self.rest]
        self.stop_hr = statistics.median(last)

    def hr_at(self, secs):
        """Recovery heart rate `secs` after stopping (median of readings within +/- 5 s)."""
        if not self.stop_t:
            return None
        near = [b for t, b in self.rec if abs((t - self.stop_t) - secs) <= 5]
        if not near:
            later = [(t, b) for t, b in self.rec if t - self.stop_t >= secs - 5]
            near = [later[0][1]] if later else []
        return statistics.median(near) if near else None

    def hrr(self, secs):
        h = self.hr_at(secs)
        return None if h is None or self.stop_hr is None else round(self.stop_hr - h, 1)

    def drift(self):
        """Cardiac drift %: second half vs first half of the work part (after a 2-min warm-up when long enough)."""
        if self.custom and self.custom.get("pattern") == "intermittent":
            return None                                  # bursts and rests: drift is not meaningful
        if len(self.pts) < 8 or self.pts[-1][0] - self.pts[0][0] < 240:
            return None                                  # needs 4 minutes: the first 2 are warm-up
        start = self.pts[0][0] + 120
        work = [(t, b) for t, b in self.pts if t >= start]
        if len(work) < 6:
            return None
        mid = (work[0][0] + work[-1][0]) / 2
        a = [b for t, b in work if t < mid]
        b2 = [b for t, b in work if t >= mid]
        if not a or not b2:
            return None
        return round((statistics.mean(b2) - statistics.mean(a)) / statistics.mean(a) * 100, 1)

    def target_bpm(self):
        tz = self.target_zones()
        if not tz:
            return None
        zs = zones(self.rest, self.hrmax)
        return [zs[tz[0] - 1]["lo"], zs[tz[1] - 1]["hi"], tz[0], tz[1]]

    def duration(self):
        return (self.pts[-1][0] - self.pts[0][0]) if len(self.pts) > 1 else 0.0

    def live(self, now, all_pts, baseline):
        bpm = self.pts[-1][1] if self.pts else (self.rec[-1][1] if self.rec else self.rest)
        recent = [(t, b) for t, b in (self.rec if self.stop_t else self.pts) if now - t <= 30]
        z = zone_of(bpm, self.rest, self.hrmax)
        return {"phase": self.phase, "activity": self.activity, "goal": self.goal, "bpm": bpm, "zone": z,
                "zones": zones(self.rest, self.hrmax), "zone_secs": [round(s) for s in self.zone_secs],
                "pct_max": round(bpm / self.hrmax * 100), "hrr_util": round(hrr_util(bpm, self.rest, self.hrmax)),
                "slope": round(slope([t / 60 for t, _ in recent], [b for _, b in recent]), 1),
                "baseline_dev": round(bpm - baseline, 1), "trimp": round(self.trimp, 1), "drift": self.drift(),
                "elapsed": round((self.stop_t or now) - self.t0), "rest": round(self.rest), "hrmax": round(self.hrmax),
                "peak": round(self.peak), "avg": round(statistics.mean([b for _, b in self.pts]), 1) if self.pts else None,
                "rmssd": round(statistics.mean(self.hrv["rmssd"]), 1) if self.hrv["rmssd"] else None,
                "sdnn": round(statistics.mean(self.hrv["sdnn"]), 1) if self.hrv["sdnn"] else None,
                "recovery_left": max(0, round(RECOVERY_SECS - (now - self.stop_t))) if self.stop_t else None,
                "hrr60": self.hrr(60) if self.stop_t and now - self.stop_t >= 60 else None,
                "hrr120": self.hrr(120) if self.stop_t and now - self.stop_t >= 120 else None,
                "quality": signal_quality(all_pts, now), "custom": self.custom,
                "target": self.target_bpm(), "target_pct": round(100 * self.target_secs / max(self.duration(), 1)) if self.target_zones() else None,
                "kcal": round(self.kcal) if self.weight else None,
                "kcal_met": round(self.kcal_met()) if self.weight and self.kcal_met() is not None else None,
                "series": [[round(t - now, 1), b] for t, b in (self.pts + self.rec) if now - t <= 600]}

    def summary(self):
        hrs = [b for _, b in self.pts]
        return {"t": self.t0, "activity": self.activity, "goal": self.goal, "duration_s": round(self.duration()),
                "avg": round(statistics.mean(hrs), 1) if hrs else None, "max": round(max(hrs)) if hrs else None,
                "trimp": round(self.trimp, 1), "zone_secs": [round(s) for s in self.zone_secs],
                "hrr60": self.hrr(60), "hrr120": self.hrr(120), "drift": self.drift(),
                "rmssd": round(statistics.mean(self.hrv["rmssd"]), 1) if self.hrv["rmssd"] else None,
                "sdnn": round(statistics.mean(self.hrv["sdnn"]), 1) if self.hrv["sdnn"] else None,
                "rest": round(self.rest, 1), "hrmax": round(self.hrmax),
                "curve": minute_curve(self.pts), "simulated": False, "custom": self.custom,
                "target_pct": round(100 * self.target_secs / max(self.duration(), 1)) if self.target_zones() else None,
                "kcal": round(self.kcal) if self.weight else None,
                "kcal_met": round(self.kcal_met()) if self.weight and self.kcal_met() is not None else None}


def minute_curve(pts):
    """Mean HR for each minute of the workout (for 'unusual response' and progress comparisons)."""
    if not pts:
        return []
    t0, out = pts[0][0], {}
    for t, b in pts:
        out.setdefault(int((t - t0) // 60), []).append(b)
    return [round(statistics.mean(out[m]), 1) if m in out else None for m in range(max(out) + 1)]


# ------------------------------------------------------------------------------------------- features
def coach(live, history_note=None):
    """Intelligent exercise intensity. Returns (key, message) or None. key de-duplicates repeated advice."""
    z, s, goal = live["zone"], live["slope"], GOALS.get(live["goal"], (None, None))[1]
    zs = live["zones"]
    if live["phase"] != "active":
        return None
    if z == 5:
        return ("z5", f"You're in your maximum zone ({live['bpm']:.0f} bpm, {live['pct_max']}% of max). Ease off unless this is a planned sprint.")
    if z == 4 and s > 8 and goal != 4:
        return ("approach5", "You're approaching your high-intensity zone. Consider reducing your pace.")
    if goal and z > goal and live["elapsed"] > 60:
        return (f"above{goal}", f"You're above your target (zone {goal}, {zs[goal - 1]['lo']}-{zs[goal - 1]['hi']} bpm). Slow down a little.")
    if goal and z < goal and live["elapsed"] > 120:
        return (f"below{goal}", f"You're below your target (zone {goal}, from {zs[goal - 1]['lo']} bpm). Pick up the pace a little.")
    tg, cu = live.get("target"), live.get("custom")
    if not goal and tg and cu:
        lo, hi, zlo, zhi = tg
        if live["bpm"] > hi and live["elapsed"] > 60:
            return ("c_above", f"For {cu['name'].lower()}, zones {zlo}-{zhi} ({lo}-{hi} bpm) are typical. You're above that: ease off a little.")
        if live["bpm"] < lo and live["elapsed"] > 180 and cu.get("pattern") == "steady":
            return ("c_below", f"You're below the usual range for {cu['name'].lower()} ({lo}-{hi} bpm). Pick it up if you feel good.")
    if live["quality"]["score"] < 50:
        return ("quality", "Heart-rate signal is weak: tighten the band slightly above the wrist bone.")
    return None


def unusual(live, past, activity):
    """Your HR at this minute vs your own past workouts of the same activity (mean + max(10, 2 SD)),
    or a sudden acceleration at high intensity when there is no history yet."""
    if live["phase"] != "active" or live["elapsed"] < 120:
        return None                                      # not during the first 2 minutes (warm-up)
    minute = int(live["elapsed"] // 60)
    curves = [w["curve"] for w in past if w.get("activity") == activity and len(w.get("curve") or []) > minute
              and w["curve"][minute] is not None]
    if len(curves) >= 2:
        vals = [c[minute] for c in curves]
        mu, sd = statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 2 else 5.0)
        if live["bpm"] > mu + max(10.0, 2 * sd):
            return ("unusual", f"Your heart rate is unusually elevated compared with your normal response to {activity.lower()} "
                               f"({live['bpm']:.0f} vs your usual ~{mu:.0f} bpm at minute {minute + 1}).")
    elif live["slope"] > 30 and live["pct_max"] > 85:
        return ("accel", "Your heart rate is rising unusually fast at high intensity. Slow down and check how you feel.")
    return None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def recovery_insight(w, past, rest_trend):
    """Recovery intelligence after a workout."""
    notes = []
    usual = _median([p.get("hrr60") for p in past])
    if w.get("hrr60") is not None:
        if usual and w["hrr60"] < 0.8 * usual:
            notes.append(f"Your recovery is slower than your usual pattern (HRR60 {w['hrr60']:.0f} vs usual {usual:.0f} bpm). "
                         "Consider taking additional rest.")
        elif usual and w["hrr60"] > 1.2 * usual:
            notes.append(f"Great recovery: HRR60 {w['hrr60']:.0f} bpm, better than your usual {usual:.0f}.")
        elif w["hrr60"] < 12:
            notes.append(f"HRR60 is {w['hrr60']:.0f} bpm (below 12 is slow). Take it easy and rehydrate.")
        else:
            notes.append(f"HRR60 {w['hrr60']:.0f} bpm" + (f", HRR120 {w['hrr120']:.0f} bpm" if w.get("hrr120") is not None else "")
                         + ": normal recovery.")
    rm_usual = _median([p.get("rmssd") for p in past])
    if w.get("rmssd") and rm_usual and w["rmssd"] < 0.75 * rm_usual:
        notes.append("Your heart-rate variability was lower than usual during this session, a sign of fatigue or stress.")
    if rest_trend is not None and rest_trend > 2:
        notes.append(f"Your resting heart rate is trending up ({rest_trend:+.1f} bpm/week). Plan an easier day.")
    return notes or ["Recovery data will appear after the 2-minute cool-down."]


def comparable(w, past):
    """Most recent past workout of the same activity with a similar duration (within 30 %)."""
    for p in reversed(past):
        if p.get("activity") == w.get("activity") and p is not w and p.get("duration_s") and w.get("duration_s") \
                and abs(p["duration_s"] - w["duration_s"]) <= 0.3 * max(w["duration_s"], 1):
            return p
    return None


def progress_insight(w, past):
    """Endurance progress tracker."""
    p = comparable(w, past)
    if not p or w.get("avg") is None or p.get("avg") is None:
        return ["Do two similar workouts to see your progress (same activity, similar length)."]
    d = w["avg"] - p["avg"]
    days = max(0, round((w["t"] - p["t"]) / 86400))
    when = "last time" if days < 1 else f"{days} day{'s' if days != 1 else ''} ago"
    notes = [f"Your heart rate was {abs(d):.0f} bpm {'lower' if d < 0 else 'higher'} during a comparable workout than {when} "
             f"({w['avg']:.0f} vs {p['avg']:.0f} bpm)." + (" That's improved efficiency." if d < -1 else "")]
    if w.get("drift") is not None and p.get("drift") is not None:
        notes.append(f"Heart-rate drift {w['drift']:+.1f}% vs {p['drift']:+.1f}% before"
                     + (" (better endurance)." if w["drift"] < p["drift"] else "."))
    return notes


def load(history, now=None):
    """Daily TRIMP for 28 days, acute (7-day) and chronic (28-day weekly average) load, ACWR."""
    now = now or time.time()
    day = lambda t: int((now - t) // 86400)
    daily = [0.0] * 28
    for w in history:
        d = day(w["t"])
        if 0 <= d < 28:
            daily[d] += w.get("trimp") or 0.0
    acute = sum(daily[:7])
    chronic = sum(daily) / 4.0
    acwr = acute / chronic if chronic > 1 else None
    return {"daily": [round(x, 1) for x in reversed(daily)], "acute": round(acute, 1), "chronic": round(chronic, 1),
            "acwr": round(acwr, 2) if acwr else None}


def load_insight(history, now=None):
    """Training load manager."""
    L = load(history, now)
    if L["acwr"] is None:
        return L, ["Training load builds up over a few weeks of workouts."]
    if L["acwr"] > 1.5:
        msg = (f"Your training load has increased significantly compared with your recent weekly average "
               f"(this week {L['acute']:.0f} vs usual {L['chronic']:.0f}, ratio {L['acwr']:.2f}). Add a recovery day.")
    elif L["acwr"] > 1.3:
        msg = (f"Your training load is rising (this week {L['acute']:.0f} vs usual {L['chronic']:.0f}, ratio {L['acwr']:.2f}). "
               "Build up gradually; above 1.5 the injury risk goes up.")
    elif L["acwr"] < 0.8:
        msg = f"Lighter week than usual (ratio {L['acwr']:.2f}). Fine for recovery; build back up gradually."
    else:
        msg = f"Training load is in a steady range (ratio {L['acwr']:.2f}; 0.8-1.3 is the usual sweet spot)."
    return L, [msg]


def rest_trend(rest_log):
    """bpm per week from [(t, resting_hr), ...], least squares over the last 14 entries."""
    pts = rest_log[-14:]
    if len(pts) < 3:
        return None
    return round(slope([t / 86400 / 7 for t, _ in pts], [r for _, r in pts]), 2)


def simulated_history(rest, hrmax, age_days=21, seed=3, female=False):
    """Clearly-labelled SIMULATED workouts for demos (3 per week), so load/progress features have data."""
    rng = random.Random(seed)
    out, now = [], time.time()
    for d in range(age_days, 0, -1):
        if d % 7 not in (1, 3, 5):
            continue
        act = rng.choice(["Running", "Running", "Cycling", "Walking"])
        mins = rng.choice([20, 25, 30, 40])
        fit = (age_days - d) / age_days                     # gets a little fitter over the 3 weeks
        level = {"Running": 0.72, "Cycling": 0.65, "Walking": 0.45}[act] - 0.03 * fit
        avg = rest + level * (hrmax - rest) + rng.gauss(0, 2)
        curve = [round(avg - 12 * math.exp(-m / 2) + 0.15 * m + rng.gauss(0, 1.5), 1) for m in range(mins)]
        tr = sum(trimp_increment(c, rest, hrmax, 1.0, female) for c in curve)
        zs = [0.0] * 6
        for c in curve:
            zs[zone_of(c, rest, hrmax)] += 60
        out.append({"t": now - d * 86400, "activity": act, "goal": "free", "duration_s": mins * 60,
                    "avg": round(sum(curve) / len(curve), 1), "max": round(max(curve) + 5), "trimp": round(tr, 1),
                    "zone_secs": zs, "hrr60": round(rng.uniform(18, 28) + 4 * fit, 1), "hrr120": round(rng.uniform(32, 45), 1),
                    "drift": round(rng.uniform(1.5, 6.0) - 2 * fit, 1), "rmssd": round(rng.uniform(18, 30), 1),
                    "sdnn": round(rng.uniform(25, 40), 1), "rest": round(rest, 1), "hrmax": round(hrmax),
                    "curve": curve, "simulated": True})
    return out
