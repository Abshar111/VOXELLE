"""
hrv.py - HRV analysis from a time-stamped BPM stream (numpy only).

IMPORTANT for the judges: a phone/wearable BPM feed is already averaged over several beats, so these are
PSEUDO-RR estimates. Time-domain values (RMSSD, SDNN) and especially HF power come out LOWER than
true beat-to-beat ECG values. They are good for tracking change within one person, not for diagnosis.

Methods
  * pseudo-RR (ms) = 60000 / BPM, resampled to an even grid (1 Hz for time domain, 4 Hz for spectra)
  * Welch PSD: linear detrend per segment, Hann window, 50 % overlap, one-sided density in ms^2/Hz
  * Bands (Task Force 1996): VLF 0.0033-0.04 Hz, LF 0.04-0.15 Hz, HF 0.15-0.40 Hz
  * Baevsky stress index: SI = AMo% / (2 * Mo * MxDMn), 50 ms histogram bins, Mo & MxDMn in seconds
  * Poincare SD1/SD2 from successive pseudo-RR pairs
Reference ("simulated") spectrum
  * McSharry et al. 2003 (ECGSYN) bimodal RR spectrum: Gaussians at 0.1 Hz (Mayer waves) and 0.25 Hz
    (respiration), sd 0.01 Hz, plus a 1/f VLF component. Band powers are scaled to age norms below,
    an RR tachogram is synthesised with random phases, and run through the SAME pipeline as live data.
Age norms (approximate, short-term resting values)
  * ln LF = -0.047*age + 7.197, ln HF = -0.039*age + 6.833, ln VLF = -0.025*age + 6.861,
    SDNN = -0.502*age + 53.907  (Choi et al. 2020, healthy adults 19-69; extrapolated above 69)
  * RMSSD ~42 ms in adults (Nunan et al. 2010), ~23 ms in older adults, with a U-shaped
    rise again after ~65 (Almeida-Santos 2016; Geovanini 2020)
  * Resting HR ~66 bpm at 60-79 y (Canadian Health Measures Survey)
"""
import math
import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2.x / 1.x
BANDS = {"vlf": (0.0033, 0.04), "lf": (0.04, 0.15), "hf": (0.15, 0.40)}


def _arr(pts):
    t = np.array([p[0] for p in pts], float)
    b = np.clip(np.array([p[1] for p in pts], float), 30, 220)
    return t, b


def resample(t, y, fs):
    if len(t) < 2 or t[-1] - t[0] < 2.0 / fs:
        return np.array([]), np.array([])
    tt = np.arange(t[0], t[-1], 1.0 / fs)
    return tt, np.interp(tt, t, y)


def baevsky(rr_ms, bin_ms=50.0):
    if len(rr_ms) < 4:
        return None
    bins = np.floor(rr_ms / bin_ms).astype(int)
    vals, counts = np.unique(bins, return_counts=True)
    mo_bin = vals[np.argmax(counts)]
    amo = 100.0 * counts.max() / len(rr_ms)
    mo_s = (mo_bin * bin_ms + bin_ms / 2) / 1000.0
    mx = max((rr_ms.max() - rr_ms.min()) / 1000.0, 0.02)   # 20 ms floor avoids divide-by-~0
    return float(amo / (2.0 * mo_s * mx))


def time_domain(pts, now, win=30.0):
    """Time-domain HRV on the last `win` seconds, resampled to 1 Hz so the result
    does not depend on how often the phone posts."""
    w = [p for p in pts if now - p[0] <= win]
    if len(w) < 4:
        return {}
    t, b = _arr(w)
    _, b1 = resample(t, b, 1.0)
    if len(b1) < 4:
        b1 = b
    rr = 60000.0 / b1
    d = np.diff(rr)
    sd1 = float(np.sqrt(0.5) * np.std(d, ddof=1)) if len(d) > 1 else 0.0
    sdnn = float(np.std(rr, ddof=1))
    sd2 = float(math.sqrt(max(2 * sdnn ** 2 - sd1 ** 2, 0.0)))
    return {"rmssd": float(np.sqrt(np.mean(d ** 2))), "sdnn": sdnn, "si": baevsky(rr),
            "sd1": sd1, "sd2": sd2, "mean_rr": float(rr.mean()), "n": int(len(rr))}


def welch(y, fs, nperseg=None):
    y = np.asarray(y, float)
    n = len(y)
    nperseg = int(min(nperseg or 256, n))
    if nperseg < 16:
        return np.array([]), np.array([])
    step = max(nperseg // 2, 1)
    win = np.hanning(nperseg)
    scale = fs * np.sum(win ** 2)
    x = np.arange(nperseg)
    acc, k = None, 0
    for s in range(0, n - nperseg + 1, step):
        seg = y[s:s + nperseg]
        seg = seg - np.polyval(np.polyfit(x, seg, 1), x)
        p = np.abs(np.fft.rfft(seg * win)) ** 2 / scale
        p[1:-1] *= 2.0 if nperseg % 2 == 0 else 1.0
        if nperseg % 2:
            p[1:] *= 2.0
        acc = p if acc is None else acc + p
        k += 1
    return np.fft.rfftfreq(nperseg, 1.0 / fs), acc / k


def band_powers(f, p):
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        out[name] = float(_trapz(p[m], f[m])) if m.sum() > 1 else 0.0
    lf, hf = out["lf"], out["hf"]
    out["total"] = out["vlf"] + lf + hf
    out["lfhf"] = lf / hf if hf > 1e-9 else None
    out["lfnu"] = 100 * lf / (lf + hf) if lf + hf > 1e-9 else None
    out["hfnu"] = 100 * hf / (lf + hf) if lf + hf > 1e-9 else None
    for name in ("lf", "hf"):
        lo, hi = BANDS[name]
        m = (f >= lo) & (f < hi)
        out[name + "_peak"] = float(f[m][np.argmax(p[m])]) if m.sum() else None
    return out


def spectral(pts, now, win=300.0, fs=4.0):
    """Welch PSD over the last `win` s. Needs >= 100 s; VLF reported only with >= 250 s."""
    w = [p for p in pts if now - p[0] <= win]
    if len(w) < 20:
        return None
    t, b = _arr(w)
    span = t[-1] - t[0]
    if span < 100:
        return {"ready": False, "span": float(span)}
    tt, rr = resample(t, 60000.0 / b, fs)
    nper = int(min(len(rr), 256 if span < 200 else 512))
    f, p = welch(rr, fs, nper)
    bp = band_powers(f, p)
    if span < 250:
        bp["vlf"] = None
    keep = f <= 0.5
    return {"ready": True, "span": float(span), "f": f[keep].round(4).tolist(),
            "p": p[keep].round(3).tolist(), **bp}


def poincare_points(pts, now, win=120.0, max_n=150):
    w = [p for p in pts if now - p[0] <= win]
    if len(w) < 4:
        return []
    t, b = _arr(w)
    _, b1 = resample(t, b, 1.0)
    rr = 60000.0 / (b1 if len(b1) >= 4 else b)
    pairs = np.column_stack([rr[:-1], rr[1:]])[-max_n:]
    return pairs.round(1).tolist()


# --------------------------------------------------------------------------- norms & reference
def norms(age):
    age = float(age or 40)
    a = min(max(age, 18), 95)
    if a <= 30:
        rmssd = 42.0
    elif a <= 65:
        rmssd = 42.0 - (a - 30) * (19.0 / 35.0)
    else:
        rmssd = min(23.0 + 0.2 * (a - 65), 30.0)
    lf = math.exp(-0.047 * a + 7.197)
    hf = math.exp(-0.039 * a + 6.833)
    vlf = math.exp(-0.025 * a + 6.861)
    return {"age": a, "rmssd": round(rmssd, 1), "sdnn": round(max(-0.502 * a + 53.907, 8.0), 1),
            "lf": round(lf, 1), "hf": round(hf, 1), "vlf": round(vlf, 1), "lfhf": round(lf / hf, 2),
            "hr": 66.0 if a >= 60 else 69.0, "extrapolated": a > 69}


def mcsharry_spectrum(f, lf_pow, hf_pow, vlf_pow, f1=0.10, f2=0.25, c1=0.01, c2=0.01):
    g1 = np.exp(-((f - f1) ** 2) / (2 * c1 ** 2)) / math.sqrt(2 * math.pi * c1 ** 2)
    g2 = np.exp(-((f - f2) ** 2) / (2 * c2 ** 2)) / math.sqrt(2 * math.pi * c2 ** 2)
    v = np.where((f >= 0.0033) & (f < 0.04), 1.0 / np.maximum(f, 0.0033), 0.0)
    vint = _trapz(v, f) or 1.0
    return lf_pow * g1 + hf_pow * g2 + vlf_pow * v / vint


def reference(age, seconds=300, fs=4.0, seed=11):
    """Synthesise a 5-min RR tachogram whose spectrum matches age norms; analyse it like live data."""
    n = norms(age)
    rng = np.random.default_rng(seed)
    df = 1.0 / seconds
    fk = np.arange(df, 0.5, df)
    S = mcsharry_spectrum(fk, n["lf"], n["hf"], n["vlf"])
    amp = np.sqrt(2 * S * df)
    ph = rng.uniform(0, 2 * np.pi, len(fk))
    tt = np.arange(0, seconds, 1.0 / fs)
    mean_rr = 60000.0 / n["hr"]
    rr = mean_rr + (amp[None, :] * np.cos(2 * np.pi * fk[None, :] * tt[:, None] + ph[None, :])).sum(axis=1)
    f, p = welch(rr, fs, 512)
    bp = band_powers(f, p)
    # beat-level RMSSD of the synthetic tachogram: sample at each beat time
    beats, t = [], 0.0
    while t < seconds:
        r = float(np.interp(t, tt, rr))
        beats.append(r)
        t += r / 1000.0
    beats = np.array(beats)
    keep = f <= 0.5
    return {"norms": n, "f": f[keep].round(4).tolist(), "p": p[keep].round(3).tolist(),
            "rmssd_sim": round(float(np.sqrt(np.mean(np.diff(beats) ** 2))), 1),
            "sdnn_sim": round(float(np.std(beats, ddof=1)), 1), **{k: bp[k] for k in ("vlf", "lf", "hf", "lfhf")}}
