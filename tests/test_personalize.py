"""Run with: pytest -v test_personalize.py"""
import json
import auraloop as A
import personalize as P


def prof(**kw):
    base = dict(activity_level="moderate", relaxers=["music", "talking to friends"],
                happy_triggers=["my dog"])
    base.update(kw)
    return P.UserProfile(**base)


def test_rule_based_plan_adds_only_what_the_menu_lacks():
    plan = P.make_plan(prof(relaxers=["my dog", "meditation", "music"]))
    names = [e["name"] for e in plan["custom"]]
    assert "pet_time" in names and "meditation" in names
    assert "music" not in names                  # already a built-in solution
    assert len(names) <= P.MAX_CUSTOM
    assert plan["cuts"] == P.CUTS_BY_ACTIVITY["moderate"]


def test_stated_relaxers_boost_builtin_solutions():
    agent, _ = P.build_personal_agent(prof(), A.normalize({h: 1 for h in A.HYPOTHESES}))
    assert agent.bandit["music"] == {"win": 2, "loss": 1}
    assert agent.bandit["social_call"] == {"win": 2, "loss": 1}
    assert agent.bandit["grounding"] == {"win": 1, "loss": 1}


def test_activity_level_changes_cutoffs():
    fit = P.make_plan(prof(activity_level="active"))["cuts"]
    sed = P.make_plan(prof(activity_level="sedentary"))["cuts"]
    assert fit["act_fast"] > sed["act_fast"]
    # same recovery is "fast" for the sedentary user but only "moderate" for the athlete
    out_sed = A.label_activity(75, 120, 90, sed["act_fast"], sed["act_mod"])[0]   # 67% recovery
    out_fit = A.label_activity(75, 120, 90, fit["act_fast"], fit["act_mod"])[0]
    assert (out_sed, out_fit) == ("fast", "moderate")


def test_llm_output_is_validated():
    bad = json.dumps({"exercises": [
        {"name": "vodka", "instruction": "Drink alcohol to relax", "template": "water"},
        {"name": "Bad Name!", "instruction": "x", "template": "breathing"},
        {"name": "hold_it", "instruction": "Hold your breath for 2 minutes", "template": "breathing"},
        {"name": "sprint", "instruction": "Sprint hard", "template": "activity"},   # sedentary user
        {"name": "colouring", "instruction": "Colour a picture for 5 minutes.", "template": "breathing"},
    ]})
    good, warns = P.validate_llm_plan(bad, prof(activity_level="sedentary"))
    assert [g["name"] for g in good] == ["colouring"]
    assert len(warns) >= 3


def test_broken_llm_falls_back_to_rules():
    plan = P.make_plan(prof(), llm_fn=lambda prompt: "sorry I can't")
    assert plan["source"] == "rules" and plan["custom"]
    plan2 = P.make_plan(prof(), llm_fn=lambda p: (_ for _ in ()).throw(RuntimeError("down")))
    assert plan2["source"] == "rules"


def test_red_flag_removes_activity():
    p = prof(health_notes="I have a heart condition", relaxers=["dancing", "music"])
    agent, plan = P.build_personal_agent(p, A.normalize({h: 1 for h in A.HYPOTHESES}))
    assert not any(sp["type"] == "activating" for sp in agent.exercises.values())
    assert "face_splash" not in agent.exercises
    assert "dance_song" not in agent.exercises
    assert plan["warnings"]


def test_personal_agent_menu_and_cold_start():
    p = prof(relaxers=["my dog", "music"])
    agent, _ = P.build_personal_agent(p, A.normalize({h: 1 for h in A.HYPOTHESES}))
    assert {"pet_time", "music", "grounding", P.CONTROL_NAME} <= set(agent.exercises)
    for ex in ("pet_time", P.CONTROL_NAME):
        for row in agent.tables[ex].values():
            assert abs(sum(row.values()) - 1) < 1e-9
    # dampened: weaker evidence than the real breathing table
    assert agent.tables["pet_time"]["stress"]["vagal_shift"] < A.LIKELIHOODS["breathing"]["stress"]["vagal_shift"]
    assert agent.bandit["pet_time"] == {"win": 2, "loss": 1}


def test_every_personal_exercise_gets_a_trial_and_control_is_scheduled():
    agent, _ = P.build_personal_agent(prof(relaxers=["my dog", "meditation"]),
                                      A.normalize({h: 1 for h in A.HYPOTHESES}), seed=1)
    user = A.SimulatedUser("stress", seed=1, custom={
        n: {"kind": "calming", "row": {"big": .3, "small": .4, "none": .3}}
        for n, sp in agent.exercises.items() if sp.get("custom") or sp.get("control")})
    for _ in range(12):
        ex = agent.pick_exercise()
        hr, felt = user.run(ex)
        agent.process_response(ex, hr, felt)
    ran = {e["exercise"] for e in agent.log}
    assert {"pet_time", "meditation", P.CONTROL_NAME} <= ran


def _agent_with_log(rewards_by_ex):
    agent, _ = P.build_personal_agent(prof(), A.normalize({h: 1 for h in A.HYPOTHESES}))
    for ex, rs in rewards_by_ex.items():
        for r in rs:
            agent.log.append({"exercise": ex, "reward": r})
    return agent


def test_report_verdicts():
    agent = _agent_with_log({
        "music": [.8, .7, .9, .75, .8],            # works, beats control
        "pet_time": [.2, .3, .1, .25],             # does not work
        "social_call": [.9],                       # too early
        P.CONTROL_NAME: [.3, .35, .3],
    })
    rep = P.effectiveness_report(agent)["per_exercise"]
    assert rep["music"]["verdict"].startswith("working")
    assert rep["pet_time"]["verdict"] == "not working"
    assert rep["social_call"]["verdict"] == "too early"


def test_good_but_not_better_than_doing_nothing():
    agent = _agent_with_log({"music": [.7, .65, .7, .72, .68], P.CONTROL_NAME: [.66, .7, .65]})
    assert "not clearly better" in P.effectiveness_report(agent)["per_exercise"]["music"]["verdict"]


def test_no_control_means_only_promising():
    agent = _agent_with_log({"music": [.8, .75, .9, .8]})
    assert "no control" in P.effectiveness_report(agent)["per_exercise"]["music"]["verdict"]


def test_sedentary_user_keeps_only_the_gentle_activity():
    agent, _ = P.build_personal_agent(prof(activity_level="sedentary"),
                                      A.normalize({h: 1 for h in A.HYPOTHESES}))
    assert "march_in_place" in agent.exercises
    assert "activity" not in agent.exercises and "brisk_walk" not in agent.exercises
