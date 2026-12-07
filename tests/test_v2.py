"""Run with: pytest -v test_v2.py"""
import math
import features as F
import auraloop as A
import personalize as P


def test_all_8_features_extract_cleanly():
    # 1 Hz stream with a clear 0.1 Hz breathing wave and declining HR
    base_seq = [82 + (i % 2) * 0.3 for i in range(30)]
    sess_seq = [80 - 0.12 * t + 3.5 * math.sin(2 * math.pi * 0.1 * t) for t in range(60)]
    feats = F.extract_session_features({"baseline_series": base_seq, "session_series": sess_seq})

    assert feats["has_stream"] is True
    assert feats["rmssd_post"] > feats["rmssd_pre"]   # vagal tone increased
    assert feats["rsa_amp"] > 5.0                      # strong breathing wave detected
    assert feats["drift_slope"] < 0                    # downward HR trend
    assert feats["baevsky_si"] > 0
    assert feats["sd2_sd1"] > 0
    assert feats["dc_post"] > 0
    assert feats["samp_en"] > 0


def test_macro_features_separate_strong_vs_blunted_calming():
    # 8 macro-BPM features (features.py, valid for 30 s bands): a steady 10% fall with a clear downward slope
    # is a strong calming response; a small flat 2.5% drop is a blunted one.
    base = [80.0, 80.5, 79.5]
    strong = {"baseline_series": base, "session_series": [78, 75, 73, 72], "dt_sec": 30}
    lbl, drop, f = A.label_session("calming", strong)
    assert f["hr_slope"] < -2 and f["pct_change"] < -6
    assert lbl == "vagal_shift" and drop > 0.06
    weak = {"baseline_series": base, "session_series": [78.2, 78.1, 78.0, 78.0], "dt_sec": 30}
    lbl2, _, f2 = A.label_session("calming", weak)
    assert lbl2 == "blunted_drop"
    assert set(F.MACRO_KEYS) <= set(f2)


def test_recovery_ratio_separates_fast_vs_slow_recovery():
    base_seq = [72.0] * 20
    fast_rec = [75.0 + 50.0 * math.exp(-t / 15.0) for t in range(60)]
    lbl_fast, ratio_fast, f_fast = A.label_session("activating", {"baseline_series": base_seq, "peak": 125.0, "recovery_series": fast_rec})
    assert lbl_fast == "fast" and ratio_fast > 0.8
    slow_rec = [75.0 + 50.0 * math.exp(-t / 240.0) for t in range(60)]
    lbl_slow, ratio_slow, _ = A.label_session("activating", {"baseline_series": base_seq, "peak": 125.0, "recovery_series": slow_rec})
    assert lbl_slow == "slow" and ratio_slow < 0.35


def test_personalize_compatibility_and_accuracy():
    profile = P.UserProfile(name="TestUser", activity_level="moderate",
                            relaxers=["music"], happy_triggers=["dog"])
    prior = A.chat_to_prior("stressed and tense before deadline")
    agent, _ = P.build_personal_agent(profile, prior, seed=1)
    assert "quiet_rest" in agent.exercises

    # Verify accuracy across 80 simulated runs (20 per cause)
    hits = 0
    total = 0
    for cause in A.HYPOTHESES:
        for seed in range(20):
            res = A.run_simulated(true_cause=cause, seed=seed, verbose=False)
            total += 1
            if res["top_cause"] == cause:
                hits += 1
    acc = hits / total
    print(f"\n8-parameter simulated diagnostic accuracy: {acc:.1%}")
    assert acc >= 0.80