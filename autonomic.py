"""
autonomic.py - Beat-level (pseudo-RR) estimates from a dense BPM stream. Reverse-engineered autonomic & cardiac parameters from a raw BPM stream.
"""
import math
import statistics


def bpm_to_rr(bpm_series):
    """Convert BPM values to pseudo inter-beat intervals in milliseconds."""
    return [60000.0 / max(min(float(b), 220.0), 30.0) for b in bpm_series]


def pseudo_rmssd(bpm_series):
    """1. Root mean square of successive pseudo-RR differences (ms)."""
    rr = bpm_to_rr(bpm_series)
    if len(rr) < 2:
        return 0.0
    diffs = [(rr[i + 1] - rr[i]) ** 2 for i in range(len(rr) - 1)]
    return math.sqrt(sum(diffs) / len(diffs))


def rsa_amplitude(bpm_series):
    """2. Peak-to-trough Respiratory Sinus Arrhythmia oscillation (bpm)."""
    n = len(bpm_series)
    if n < 6:
        return 0.0
    # 11-sample moving average preserves full 0.1 Hz (10 s) slow-breathing waves
    detrended = []
    for i in range(n):
        lo, hi = max(0, i - 5), min(n, i + 6)
        detrended.append(bpm_series[i] - sum(bpm_series[lo:hi]) / (hi - lo))
    return max(detrended) - min(detrended)


def recovery_tau(recovery_series, baseline=None, dt=1.0):
    """3. Exponential decay time constant tau (seconds) from post-peak HR recovery curve."""
    n = len(recovery_series)
    if n < 4:
        return 60.0
    hr_peak = recovery_series[0]
    hr_end = statistics.mean(recovery_series[-3:])
    floor = (baseline if (baseline is not None and baseline < hr_peak - 3.0)
             else min(recovery_series[-3:]))
    span = hr_peak - floor
    if span < 3.0:
        return 240.0
    target = hr_peak - 0.632 * span
    for i, val in enumerate(recovery_series):
        if val <= target:
            return max(5.0, float(i) * dt)
    frac = min(max((hr_peak - hr_end) / span, 0.05), 0.95)
    duration_s = float(n - 1) * dt
    return min(300.0, max(5.0, -duration_s / math.log(1.0 - frac)))


def cardiac_drift_slope(bpm_series, dt=1.0):
    """4. Linear regression slope in bpm per minute (positive = upward drift at rest)."""
    n = len(bpm_series)
    if n < 5:
        return 0.0
    times_min = [(i * dt) / 60.0 for i in range(n)]
    t_mean = sum(times_min) / n
    y_mean = sum(bpm_series) / n
    num = sum((times_min[i] - t_mean) * (bpm_series[i] - y_mean) for i in range(n))
    den = sum((times_min[i] - t_mean) ** 2 for i in range(n))
    return num / den if den > 1e-9 else 0.0


def sample_entropy(bpm_series, m=2, r_ratio=0.2):
    """5. Sample Entropy (SampEn) measuring signal complexity vs. metronomic rigidity."""
    n = len(bpm_series)
    if n <= m + 2:
        return 1.0
    sd = statistics.pstdev(bpm_series)
    if sd < 1e-6:
        return 0.0
    r = r_ratio * sd

    def _phi(dim):
        count = 0
        templates = [bpm_series[i:i + dim] for i in range(n - dim)]
        for i in range(len(templates)):
            for j in range(i + 1, len(templates)):
                if max(abs(templates[i][k] - templates[j][k]) for k in range(dim)) <= r:
                    count += 1
        return count

    a = _phi(m + 1)
    b = _phi(m)
    if b == 0:      # no matches even at length m: maximally irregular (bounded estimate)
        return math.log((n - m) * (n - m - 1) / 2.0)
    if a == 0:      # no matches at m+1: SampEn is undefined, use the standard lower count of 1
        return math.log(b)
    return -math.log(a / b)


def baevsky_stress_index(bpm_series, bin_width=25.0):
    """6. Baevsky's Stress Index: SI = AMo(%) / (2 * Mo(s) * MxDMn(s))."""
    rr = bpm_to_rr(bpm_series)
    if len(rr) < 4:
        return 100.0
    mxdmn_ms = max(max(rr) - min(rr), 5.0)
    bins = {}
    for val in rr:
        b = round(val / bin_width) * bin_width
        bins[b] = bins.get(b, 0) + 1
    mo_ms = max(bins, key=bins.get)
    amo_pct = (bins[mo_ms] / len(rr)) * 100.0
    return amo_pct / (2.0 * (mo_ms / 1000.0) * (mxdmn_ms / 1000.0))


def poincare_sd2_sd1(bpm_series):
    """7. Poincare plot SD2 / SD1 ratio (non-linear sympathovagal balance)."""
    rr = bpm_to_rr(bpm_series)
    if len(rr) < 3:
        return 1.5
    diffs = [rr[i + 1] - rr[i] for i in range(len(rr) - 1)]
    sums = [rr[i + 1] + rr[i] for i in range(len(rr) - 1)]
    sd1 = max(math.sqrt(0.5 * (statistics.pstdev(diffs) ** 2)), 0.5)
    sd2 = math.sqrt(0.5 * (statistics.pstdev(sums) ** 2))
    return sd2 / sd1


def deceleration_capacity(bpm_series):
    """8. 4-point phase-rectified Heart Rate Deceleration Capacity (ms)."""
    rr = bpm_to_rr(bpm_series)
    if len(rr) < 5:
        return 0.0
    anchors = []
    for i in range(2, len(rr) - 1):
        if rr[i] > rr[i - 1] and (rr[i] - rr[i - 1]) / rr[i - 1] < 0.20:
            anchors.append((rr[i] + rr[i + 1] - rr[i - 1] - rr[i - 2]) / 4.0)
    return sum(anchors) / len(anchors) if anchors else 0.0


def extract_session_features(stream_data):
    """Extract all 8 reverse-engineered parameters from a session dict."""
    base_seq = stream_data.get("baseline_series")
    sess_seq = stream_data.get("session_series")
    rec_seq = stream_data.get("recovery_series")

    baseline = (statistics.median(base_seq) if base_seq
                else float(stream_data["baseline"]))

    if rec_seq:
        peak = float(stream_data.get("peak", max(rec_seq)))
        recovery = statistics.mean(rec_seq[-5:]) if len(rec_seq) >= 5 else float(rec_seq[-1])
        active_seq = rec_seq
        after = recovery
        tau = recovery_tau(rec_seq, baseline=baseline)
    elif sess_seq:
        peak = float(max(sess_seq))
        after = statistics.mean(sess_seq[-min(15, len(sess_seq)):])
        recovery = after
        active_seq = sess_seq
        tau = None
    else:
        after = float(stream_data.get("after", stream_data.get("recovery", baseline)))
        peak = float(stream_data.get("peak", baseline))
        recovery = float(stream_data.get("recovery", after))
        active_seq = [baseline, after]
        tau = None

    pre_seq = base_seq if base_seq and len(base_seq) >= 4 else active_seq

    rmssd_pre = pseudo_rmssd(pre_seq)
    rmssd_post = pseudo_rmssd(active_seq)
    dc_pre = deceleration_capacity(pre_seq)
    dc_post = deceleration_capacity(active_seq)

    return {
        "baseline": round(baseline, 2),
        "after": round(after, 2),
        "peak": round(peak, 2),
        "recovery": round(recovery, 2),
        "rmssd_pre": round(rmssd_pre, 2),
        "rmssd_post": round(rmssd_post, 2),
        "rmssd_delta": round(rmssd_post - rmssd_pre, 2),
        "rsa_amp": round(rsa_amplitude(active_seq), 2),
        "recovery_tau": round(tau, 2) if tau is not None else None,
        "drift_slope": round(cardiac_drift_slope(active_seq), 3),
        "samp_en": round(sample_entropy(active_seq), 3),
        "baevsky_si": round(baevsky_stress_index(active_seq), 1),
        "sd2_sd1": round(poincare_sd2_sd1(active_seq), 2),
        "dc_pre": round(dc_pre, 2),
        "dc_post": round(dc_post, 2),
        "dc_delta": round(dc_post - dc_pre, 2),
        "has_stream": bool(sess_seq or rec_seq),
    }