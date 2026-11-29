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


def test_caffeine_blunted_vs_stress_vagal_shift():
    # Same 5% BPM drop, but different autonomic signatures
    base_seq = [80.0] * 30

    # Stress release: 5% BPM drop + strong RSA wave & HRV rebound -> vagal_shift
    stress_seq = [76.0 + 3.2 * math.sin(2 * math.pi * 0.1 * t) for t in range(60)]
    lbl_stress, _, _ = A.label_session("calming", {"baseline_series": base_seq, "session_series": stress_seq})
    assert lbl_stress == "vagal_shift"

    # Caffeine: 5% BPM drop, but rigid metronomic HR (high Baevsky SI, flat RMSSD) -> blunted_drop
    caff_seq = [76.0 + (0.1 if t % 2 == 0 else -0.1) for t in range(60)]
    lbl_caff, _, feats_caff = A.label_session("calming", {"baseline_series": base_seq, "session_series": caff_seq})
    assert feats_caff["baevsky_si"] > 200
    assert lbl_caff == "blunted_drop"


def test_recovery_tau_separates_fast_vs_slow_recovery():
    base_seq = [72.0] * 20
    # Fast exponential decay (tau ~ 15s)
    fast_rec = [75.0 + 50.0 * math.exp(-t / 15.0) for t in range(60)]
    lbl_fast, _, f_fast = A.label_session("activating", {"baseline_series": base_seq, "peak": 125.0, "recovery_series": fast_rec})
    assert f_fast["recovery_tau"] < 25.0
    assert lbl_fast == "fast"

    # Sluggish decay (tau ~ 120s)
    slow_rec = [75.0 + 50.0 * math.exp(-t / 120.0) for t in range(60)]
    lbl_slow, _, f_slow = A.label_session("activating", {"baseline_series": base_seq, "peak": 125.0, "recovery_series": slow_rec})
    assert f_slow["recovery_tau"] > 60.0
    assert lbl_slow == "slow"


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