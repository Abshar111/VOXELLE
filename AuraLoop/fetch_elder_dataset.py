"""
fetch_elder_dataset.py - build data/elder_cohort_real.csv from PhysioNet "Autonomic Aging"
(Schumann & Baer, Scientific Data 2022; https://doi.org/10.13026/2hsy-t491).

Run on your laptop (needs internet):
    pip install wfdb numpy
    python fetch_elder_dataset.py            # all subjects aged 60+ (about 100-150 records, a few hundred MB)
    python fetch_elder_dataset.py --max 30   # quick test

Then restart server.py: elder.py uses the real CSV automatically when it has >= 30 rows, retrains the
Bayesian model on it, and the Elder care tab shows "PhysioNet Autonomic Aging (real, age 60+)".

What it computes per subject (resting ECG, first 5 clean minutes):
  R-peaks (wfdb XQRS) -> RR intervals -> artefact filter (300-2000 ms, <20 % change beat to beat)
  -> resting HR, RMSSD, SDNN, and LF/HF power from a 4 Hz resampled tachogram (Welch, same code as hrv.py).
Age is only published in 5-year groups, so the group midpoint is used.
NOTE: written against the dataset's published layout but not run in the development sandbox
(PhysioNet was unreachable there). If a column name differs, adjust SUBJECT_INFO parsing below.
"""
import argparse
import csv
import io
import math
import os
import sys
import urllib.request

import numpy as np

import hrv as HV
import elder as E

DB = "autonomic-aging-cardiovascular/1.0.0"
INFO_URL = f"https://physionet.org/files/{DB}/subject-info.csv"
# Age_group code -> (lo, hi) years, per the dataset description
AGE_GROUPS = {1: (18, 19), 2: (20, 24), 3: (25, 29), 4: (30, 34), 5: (35, 39), 6: (40, 44), 7: (45, 49),
              8: (50, 54), 9: (55, 59), 10: (60, 64), 11: (65, 69), 12: (70, 74), 13: (75, 79),
              14: (80, 84), 15: (85, 92)}


def load_info():
    raw = urllib.request.urlopen(INFO_URL, timeout=30).read().decode("utf-8", "replace")
    rows = list(csv.DictReader(io.StringIO(raw)))
    print(f"subject-info.csv: {len(rows)} rows, columns: {list(rows[0].keys())}")
    return rows


def col(r, *names):
    for n in names:
        for k in r:
            if k.strip().lower() == n.lower():
                return r[k]
    return None


def clean_rr(rr):
    rr = rr[(rr > 300) & (rr < 2000)]
    if len(rr) < 10:
        return rr
    keep = np.ones(len(rr), bool)
    keep[1:] = np.abs(np.diff(rr)) / rr[:-1] < 0.2
    return rr[keep]


def analyse(record):
    import wfdb
    from wfdb import processing
    rec = wfdb.rdrecord(record, pn_dir=DB)
    names = [s.lower() for s in rec.sig_name]
    ch = next((i for i, s in enumerate(names) if "ecg" in s), 0)
    fs = rec.fs
    n = int(min(rec.sig_len, fs * 330))                  # ~5.5 min
    sig = rec.p_signal[:n, ch]
    sig = np.nan_to_num(sig - np.nanmedian(sig))
    peaks = processing.xqrs_detect(sig=sig, fs=fs, verbose=False)
    rr = clean_rr(np.diff(peaks) / fs * 1000.0)
    if len(rr) < 120:
        return None
    t = np.cumsum(rr) / 1000.0
    tt, rr4 = HV.resample(t, rr, 4.0)
    f, p = HV.welch(rr4, 4.0, 512)
    bp = HV.band_powers(f, p)
    rmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
    return {"rhr": round(60000.0 / float(np.mean(rr)), 1), "ln_rmssd": round(math.log(max(rmssd, 1)), 3),
            "sdnn": round(float(np.std(rr, ddof=1)), 1),
            "ln_lf": round(math.log(max(bp["lf"], 0.1)), 3), "ln_hf": round(math.log(max(bp["hf"], 0.1)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-age", type=int, default=60)
    ap.add_argument("--max", type=int, default=0, help="stop after N subjects (0 = all)")
    a = ap.parse_args()
    try:
        import wfdb  # noqa: F401
    except ImportError:
        sys.exit("Please run: pip install wfdb numpy")
    info = load_info()
    out, done = [], 0
    for r in info:
        try:
            g = int(float(col(r, "Age_group", "age_group", "AgeGroup")))
        except (TypeError, ValueError):
            continue
        lo, hi = AGE_GROUPS.get(g, (0, 0))
        if lo < a.min_age:
            continue
        rid = str(col(r, "ID", "Id", "id")).strip().zfill(4)
        sex = str(col(r, "Sex", "sex") or "").strip()
        bmi = col(r, "BMI", "bmi")
        try:
            res = analyse(rid)
        except Exception as ex:
            print(rid, "skipped:", ex)
            continue
        if not res:
            print(rid, "skipped: too few clean beats")
            continue
        # Dataset sex coding: check the printed counts against the paper (more women than men).
        female = 1 if sex in ("1", "F", "f", "female") else 0 if sex in ("0", "M", "m", "male") else ""
        out.append({"age": (lo + hi) / 2, "female": female, "activity": "", "beta_blocker": 0, "hypertension": 0,
                    "bmi": bmi or "", **res, "sdnn": res["sdnn"], "source": f"physionet:{rid}"})
        done += 1
        print(f"{rid} age {lo}-{hi}: HR {res['rhr']} bpm, RMSSD {math.exp(res['ln_rmssd']):.1f} ms")
        if a.max and done >= a.max:
            break
    if not out:
        sys.exit("No subjects processed.")
    keys = ["age", "female", "activity", "beta_blocker", "hypertension", "bmi", "rhr", "ln_rmssd", "sdnn",
            "ln_lf", "ln_hf", "source"]
    os.makedirs(E.DATA, exist_ok=True)
    with open(E.REAL_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: row.get(k, "") for k in keys} for row in out])
    print(f"\nWrote {len(out)} subjects to {E.REAL_CSV}. Sex codes seen: "
          f"{sum(1 for x in out if x['female'] == 1)} coded female, {sum(1 for x in out if x['female'] == 0)} male.")
    m = E.get_model(retrain=True)
    print("Retrained elder model:", m.info())


if __name__ == "__main__":
    main()
