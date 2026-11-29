"""Run with: pytest -v test_v2.py test_v3.py   (tests for the v3 modules)"""
import math, os, time
import numpy as np
import auraloop as A, memory as M, hrv as HV, elder as E


def test_memory_caffeine_and_pushback():
    m, now = M.Memory(), time.time()
    assert "190 mg" in m.ingest_text("I just finished 2 coffees", now)[0]
    peak = max(m.offsets(now + h * 600)["caffeine"] for h in range(12))
    assert 3 < peak < 8                                         # ~+5 bpm at the 50-60 min peak with prior k
    m.ingest_text("I'm not stressed and I don't like music", now)
    ev = m.context_evidence(now)
    assert ev["stress"] < 0.5 and "music" in m.blocked
    m.ingest_text("I didn't have any coffee actually", now)
    assert m.caffeine_level(now + 3600) == 0                     # correction cancels the intake


def test_negated_words_are_not_evidence():
    s = A.rule_based_scores("I'm not stressed, I didn't have coffee, just tired")
    assert s["stress"] == 1 and s["caffeine"] == 1 and s["sleep_debt"] > 1


def test_welch_recovers_known_power():
    pts = [(t, 72 + 4 * math.sin(2 * math.pi * 0.1 * t)) for t in range(300)]
    sp = HV.spectral(pts, 299)
    expected = (4 * 60000 / 72 ** 2) ** 2 / 2                     # sinusoid power in ms^2
    assert abs(sp["lf"] - expected) / expected < 0.15 and abs(sp["lf_peak"] - 0.1) < 0.01


def test_elder_model_matches_published_anchors():
    rows = E.literature_cohort()
    r = np.array([x["rhr"] for x in rows if x["age"] < 80])
    assert 64 < r.mean() < 69 and 8 < r.std() < 11             # CHMS 60-79 y: mean ~66, SD ~10
    m = E.ElderBaselineModel().train(rows, "test")
    assert 0.9 < m.metrics["rhr"]["coverage_95"] < 0.99        # calibrated predictive intervals
    p = m.predict({"age": 80, "beta_blocker": 1, "activity": "light"})
    assert p["rhr"] < m.predict({"age": 80, "activity": "light"})["rhr"]


def test_elder_menu_is_gentle_and_respects_fluid_restriction():
    a, _ = E.build_elder_agent({"name": "T", "age": 80, "conditions": ["Heart failure"], "answers": []})
    assert not any(sp["type"] == "activating" for sp in a.exercises.values())
    assert "water" not in a.exercises and "legs_up_rest" in a.exercises


def test_red_flags():
    assert E.red_flag("I have chest pain") == "chest"
    assert E.red_flag("my face droops and speech is slurred") in ("stroke",)
    assert E.red_flag("I feel fine") is None


def test_evidence_combination_is_normalised():
    post, br = A.combine_evidence({h: 1 for h in A.HYPOTHESES}, {"stress": 8, "caffeine": 1, "sleep_debt": 1, "dehydration": 1},
                                  {h: 1.0 for h in A.HYPOTHESES}, {"stress": 0.3, "caffeine": 1, "sleep_debt": 1, "dehydration": 1})
    assert abs(sum(post.values()) - 1) < 1e-9 and "memory" in br
