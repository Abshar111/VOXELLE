"""Run with: pytest -v test_v6.py   (no nagging at a normal heart rate, varied popups, own answers first,
and direct checks that the Bayesian and Thompson-sampling maths are right)"""
import os, random, statistics, tempfile
os.environ["AURALOOP_DB"] = os.path.join(tempfile.mkdtemp(), "t6.db")
os.environ["HUB_VOICE"] = "0"
for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
    os.environ.pop(k, None)
from fastapi.testclient import TestClient
import auraloop as A
import core as C
import server

ANSWERS = [{"q": "calm", "a": "Music"}, {"q": "happy", "a": "Painting"}, {"q": "place", "a": "In my room"},
           {"q": "who", "a": "My sister"}, {"q": "unwind", "a": "Watching cricket"}]
PROFILE = {"name": "T", "age": "21", "sex": "Female", "activity": "moderate", "answers": ANSWERS}


def feed(c, vals):
    for v in vals:
        c.post("/api/bpm", json={"bpm": v})


def fresh(c):
    c.post("/api/sim", json={"mode": "off"})
    c.post("/api/profile", json=PROFILE)
    return C.ENG["general"]


def test_no_nagging_when_resting_rate_is_simply_higher():
    with TestClient(server.app) as c:
        g = fresh(c)
        popups = 0
        for i in range(120):                       # resting rate 86 against a starting baseline of ~73
            g.last_alert -= 5
            feed(c, [86 + (i % 3) - 1])
            if g.phase == "checkin":
                popups += 1
                c.post("/api/dismiss", json={"engine": "general", "reason": "later"})
                g.memory.snooze_until = 0
        assert popups == 0 and abs(g.mu - 86) < 3   # warm-up + robust Bayesian update learned 86


def test_im_fine_closes_popup_without_touching_the_baseline():
    with TestClient(server.app) as c:
        g = fresh(c)
        feed(c, [74] * 11)
        feed(c, [round(g.mu + 14)] * 2)
        assert g.phase == "checkin"
        mu0 = g.mu
        c.post("/api/dismiss", json={"engine": "general", "reason": "fine"})
        assert abs(g.mu - mu0) < 1e-6 and g.phase == "monitoring"   # a skipped popup is NOT proof it was normal
        g.last_alert, g.memory.snooze_until = 0, 0
        feed(c, [round(g.mu + 15)] * 2)
        assert g.phase == "checkin"
        g.episode["t0"] -= 10
        feed(c, [round(g.mu)] * 2)                              # back to normal on its own
        assert g.phase == "monitoring" and g.toasts[-1]["text"].startswith("Your heart rate is back to normal")


def test_questions_and_options_change_and_tried_option_is_excluded():
    with TestClient(server.app) as c:
        g = fresh(c)
        feed(c, [74] * 11)
        seen_q, seen_chips, firsts = [], [], []
        for _ in range(4):
            g.last_alert, g.memory.snooze_until = 0, 0
            feed(c, [round(g.mu + 15)] * 2)
            assert g.phase == "checkin"
            seen_q.append(g.episode["question"]); seen_chips.append(tuple(x[0] for x in g.episode["chips"]))
            c.post("/api/say", json={"text": "I was rushing for a deadline", "engine": "general"})
            first = g.sugg[0]["id"]; firsts.append(first)
            assert first in g.preferred                          # slot 1 = from the onboarding answers
            c.post("/api/start", json={"id": first, "engine": "general"})
            c.post("/api/finish", json={"felt": 3, "engine": "general"})   # still high -> new round
            if g.phase == "suggest":
                assert first not in [x["id"] for x in g.sugg]     # the option just tried is never offered again
            c.post("/api/dismiss", json={"engine": "general", "reason": "later"})
        assert all(seen_q[i] != seen_q[i + 1] for i in range(3))   # never the same question twice in a row
        assert all(seen_chips[i] != seen_chips[i + 1] for i in range(3))
        assert any(lbl.startswith("Like last time") for lbl in seen_chips[-1])   # own past answers come back


def test_onboarding_answers_become_first_choice_options():
    with TestClient(server.app) as c:
        g = fresh(c)
        labels = {e: g.agent.exercises[e]["label"] for e in g.preferred}
        assert "music" in g.preferred
        assert any("Painting" in l for l in labels.values()) and any("cricket" in l.lower() for l in labels.values())
        assert any("my sister" in l.lower() for l in labels.values())
        assert all(g.agent.bandit[e]["win"] >= 2 for e in g.preferred)


def test_thompson_sampling_is_correct():
    random.seed(0)
    # Beta(9,1) vs Beta(1,9): the better option must be drawn first almost always
    assert sum(random.betavariate(9, 1) > random.betavariate(1, 9) for _ in range(2000)) > 1980
    # a loss moves an option DOWN, a win moves it UP (posterior mean wins / (wins + losses))
    ag = A.AuraLoop(A.normalize({h: 1 for h in A.HYPOTHESES}), seed=1)
    m0 = ag.bandit["breathing"]["win"] / sum(ag.bandit["breathing"].values())
    ag.process_response("breathing", {"baseline": 90, "after": 92}, 2)      # felt 2/10
    m1 = ag.bandit["breathing"]["win"] / sum(ag.bandit["breathing"].values())
    ag.process_response("breathing", {"baseline": 90, "after": 80}, 9)      # felt 9/10
    ag.process_response("breathing", {"baseline": 90, "after": 80}, 9)
    m2 = ag.bandit["breathing"]["win"] / sum(ag.bandit["breathing"].values())
    assert m1 < m0 < m2


def test_bayes_update_is_correct():
    ag = A.AuraLoop(A.normalize({h: 1 for h in A.HYPOTHESES}), seed=2, learn_tables=False)
    prior = dict(ag.belief)
    tab = ag.tables["water"]
    outcome, _ = ag.process_response("water", {"baseline": 90, "after": 80}, 7)
    expect = A.normalize({h: prior[h] * tab[h][outcome] for h in A.HYPOTHESES})   # posterior = prior x likelihood
    assert all(abs(ag.belief[h] - expect[h]) < 1e-9 for h in A.HYPOTHESES)
    assert abs(sum(ag.belief.values()) - 1) < 1e-9
    post, br = A.combine_evidence({h: .25 for h in A.HYPOTHESES}, {"stress": .7, "caffeine": .1, "sleep_debt": .1,
                                                                    "dehydration": .1})
    assert max(post, key=post.get) == "stress" and abs(sum(post.values()) - 1) < 1e-9
