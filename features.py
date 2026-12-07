"""
features.py — 8 Macro-BPM Feature Extraction for 30-Second Wristband Streams
===========================================================================
Extracts 8 time-domain BPM features valid at low sampling rates (dt = 30s):
  1. current_bpm       : Latest BPM reading (H_t)
  2. baseline_dev      : Deviation from resting baseline (H_t - H_b)
  3. pct_change        : Percentage change ((H_t - H_b) / H_b * 100)
  4. hr_slope          : Linear regression slope over window (bpm / min)
  5. rolling_sd        : Rolling standard deviation of BPM over window
  6. time_above_thresh : Cumulative seconds where H_t > H_threshold
  7. recovery_slope    : Rate of BPM change during recovery (bpm / min)
  8. hr_accel          : Change in HR slope over time (bpm / min^2)
"""

import math
import statistics

# Beat-level estimates (pseudo-RMSSD, RSA, sample entropy, Baevsky, Poincare, DC) live in autonomic.py.
# They need readings every few seconds; with a 30 s band they are rough estimates only. Re-exported here so
# older code (and the notebook) that uses features.<name> keeps working.
import autonomic as _AU
from autonomic import (bpm_to_rr, pseudo_rmssd, rsa_amplitude, recovery_tau, cardiac_drift_slope,  # noqa: F401
                       sample_entropy, baevsky_stress_index, poincare_sd2_sd1, deceleration_capacity)

MACRO_KEYS = ("current_bpm", "baseline_dev", "pct_change", "hr_slope", "rolling_sd", "time_above_thresh",
              "recovery_slope", "hr_accel")


def _linear_slope_per_min(series, dt_sec=30.0):
    """Ordinary least-squares linear slope in bpm/minute."""
    n = len(series)
    if n < 2:
        return 0.0
    dt_min = dt_sec / 60.0
    xs = [i * dt_min for i in range(n)]
    mx = sum(xs) / n
    my = sum(series) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, series))
    den = sum((x - mx) ** 2 for x in xs)
    return (num / den) if den > 1e-9 else 0.0


def compute_8_bpm_features(
    session_series,
    baseline_bpm,
    recovery_series=None,
    dt_sec=30.0,
    thresh_offset=5.0,
):
    """Computes all 8 macro-BPM parameters from a 30s-interval BPM stream."""
    seq = [float(x) for x in session_series if x and x > 0]
    if not seq:
        seq = [float(baseline_bpm)]

    h_b = float(baseline_bpm)
    h_t = seq[-1]

    # 1. Current BPM (H_t)
    current_bpm = round(h_t, 2)

    # 2. Baseline deviation (H_t - H_b)
    baseline_dev = round(h_t - h_b, 2)

    # 3. Percentage change ((H_t - H_b) / H_b * 100)
    pct_change = round(((h_t - h_b) / max(h_b, 1.0)) * 100.0, 2)

    # 4. HR slope (dH / dt in bpm/min)
    hr_slope = round(_linear_slope_per_min(seq, dt_sec=dt_sec), 3)

    # 5. Rolling SD (sqrt(sum((H_i - H_mean)^2) / n))
    mean_h = sum(seq) / len(seq)
    rolling_sd = round(math.sqrt(sum((x - mean_h) ** 2 for x in seq) / len(seq)), 3)

    # 6. Time above threshold (cumulative seconds where H_t > H_b + offset)
    h_thresh = h_b + thresh_offset
    samples_above = sum(1 for x in seq if x > h_thresh)
    time_above_thresh = round(samples_above * dt_sec, 1)

    # 7. Recovery slope ((H_end - H_start) / dt in bpm/min)
    if recovery_series and len(recovery_series) >= 2:
        rec = [float(x) for x in recovery_series if x and x > 0]
        dt_rec_min = ((len(rec) - 1) * dt_sec) / 60.0
        recovery_slope = round((rec[-1] - rec[0]) / max(dt_rec_min, 1e-6), 3)
    elif len(seq) >= 2:
        dt_span_min = ((len(seq) - 1) * dt_sec) / 60.0
        recovery_slope = round((seq[-1] - seq[0]) / max(dt_span_min, 1e-6), 3)
    else:
        recovery_slope = 0.0

    # 8. HR acceleration ((S_t - S_{t-1}) / dt in bpm/min^2)
    if len(seq) >= 3:
        dt_min = dt_sec / 60.0
        mid = max(2, len(seq) // 2 + 1)
        s_prev = _linear_slope_per_min(seq[:mid], dt_sec=dt_sec)
        s_curr = _linear_slope_per_min(seq[mid - 1 :], dt_sec=dt_sec)
        span_min = max((len(seq) - mid) * dt_min, dt_min)
        hr_accel = round((s_curr - s_prev) / span_min, 3)
    else:
        hr_accel = 0.0

    return {
        "current_bpm": current_bpm,
        "baseline_dev": baseline_dev,
        "pct_change": pct_change,
        "hr_slope": hr_slope,
        "rolling_sd": rolling_sd,
        "time_above_thresh": time_above_thresh,
        "recovery_slope": recovery_slope,
        "hr_accel": hr_accel,
    }


def extract_session_features(hr_data, dt_sec=30.0):
    """
    Unified feature extractor accepting either:
      - A dict with 'baseline_series', 'session_series', optional 'recovery_series'
      - A flat list/tuple of BPM readings (first reading treated as baseline)
      - A scalar dict {'baseline': ..., 'after': ..., 'peak': ..., 'recovery': ...}
    """
    if isinstance(hr_data, (list, tuple)):
        seq = [float(x) for x in hr_data if x and x > 0]
        base = seq[0] if seq else 75.0
        sess = seq[1:] if len(seq) > 1 else seq
        feats = compute_8_bpm_features(sess, base, dt_sec=dt_sec)
        feats.update({
            "baseline": round(base, 2),
            "after": feats["current_bpm"],
            "peak": round(max(seq) if seq else base, 2),
            "recovery": feats["current_bpm"],
            "has_stream": len(seq) >= 3,
        })
        return feats

    if not isinstance(hr_data, dict):
        raise ValueError("hr_data must be a dict or list of BPM readings")

    dt = float(hr_data.get("dt_sec", dt_sec))
    base_series = hr_data.get("baseline_series") or []
    sess_series = hr_data.get("session_series") or []
    rec_series = hr_data.get("recovery_series") or []

    if base_series:
        baseline = float(statistics.median(base_series))
    else:
        baseline = float(hr_data.get("baseline", 75.0))

    if not sess_series and rec_series:
        # AuraLoop addition: a recovery-only stream (after activity) is the session to describe
        sess_series = list(rec_series)
    if sess_series:
        feats = compute_8_bpm_features(
            sess_series,
            baseline,
            recovery_series=rec_series if rec_series else None,
            dt_sec=dt,
        )
        after = feats["current_bpm"]
        peak = float(max(sess_series))
        recovery = float(rec_series[-1]) if rec_series else after
        has_stream = len(sess_series) >= 2
    else:
        after = float(hr_data.get("after", baseline))
        peak = float(hr_data.get("peak", max(baseline, after)))
        recovery = float(hr_data.get("recovery", after))
        synth_sess = [baseline, after]
        synth_rec = [peak, recovery] if "recovery" in hr_data else None
        feats = compute_8_bpm_features(
            synth_sess, baseline, recovery_series=synth_rec, dt_sec=dt
        )
        has_stream = False

    feats.update({
        "baseline": round(baseline, 2),
        "after": round(after, 2),
        "peak": round(peak, 2),
        "recovery": round(recovery, 2),
        "has_stream": has_stream,
        "dt_sec": dt,
    })
    # beat-level estimates (only trustworthy with dense readings; dt_sec tells the reader how dense the data was)
    try:
        au = _AU.extract_session_features(hr_data)
        for k in ("rmssd_pre", "rmssd_post", "rmssd_delta", "rsa_amp", "recovery_tau", "drift_slope", "samp_en",
                  "baevsky_si", "sd2_sd1", "dc_pre", "dc_post", "dc_delta"):
            feats[k] = au.get(k)
    except Exception:
        pass
    feats["beat_level_valid"] = dt <= 5.0
    return feats


def enrich_prior_with_wristband(llm_prior, pre_bpm_list, normal_resting=72.0, dt_sec=30.0):
    """
    Uses pre-session 30s wristband readings (baseline_dev and hr_slope)
    to adjust the LLM's starting prior before Round 1 begins.
    """
    if not pre_bpm_list:
        return dict(llm_prior)

    weights = dict(llm_prior)
    feats = compute_8_bpm_features(pre_bpm_list, normal_resting, dt_sec=dt_sec)

    if feats["baseline_dev"] >= 10.0:
        weights["stress"] *= 1.25
        weights["caffeine"] *= 1.25
        weights["dehydration"] *= 1.15

    if len(pre_bpm_list) >= 2 and feats["hr_slope"] >= 1.5:
        weights["dehydration"] *= 1.40

    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}