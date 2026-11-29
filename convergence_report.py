"""
convergence_report.py - performance and convergence logs for AuraLoop.

    python convergence_report.py            (about 10 seconds; needs only numpy)

Writes into docs/:
  convergence_report.html       charts + tables (opened from the app: Learning logs -> Open performance report)
  convergence_sim_rounds.csv    every simulated round: condition, true cause, seed, round, option, outcome,
                                reward, P(each cause), entropy, correct?
  convergence_summary.csv       averages per condition and round
  convergence_live_<profile>.csv   belief after every real check-in / session, if the app has been used

PART A - simulated benchmark (ground truth known)
  Simulated users with a hidden cause (stress, caffeine, sleep_debt, dehydration) produce realistic 1 Hz BPM
  streams for each option tried (auraloop.SimulatedUser). The real engine (Bayes update + Thompson sampling
  + 8-feature labelling) runs unchanged. Three conditions:
    1. Bayes + Thompson, no words          - physiology only
    2. Bayes + Thompson + check-in sentence - the user's answer to the popup is added as evidence
    3. Random option order                 - same Bayes update, but options chosen at random (baseline)
PART B - live logs from this laptop (user_data.json / elder_data.json)
"""
import csv
import html
import json
import math
import os
import random
import time

import auraloop as A

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "docs")
ROUNDS, SEEDS = 10, 30
SENTENCES = {"stress": "I'm stressed about my exam and my mind is racing",
             "caffeine": "I just had two coffees and feel jittery",
             "sleep_debt": "I slept only 4 hours and I'm exhausted",
             "dehydration": "I haven't drunk water all day and it's really hot"}
CONDITIONS = [("thompson", "Bayes + Thompson (no words)"),
              ("thompson_text", "Bayes + Thompson + popup answer"),
              ("random", "Random option order (baseline)")]
COLORS = {"thompson": "#c2185b", "thompson_text": "#7b1fa2", "random": "#9e9e9e"}
CAUSE_COLORS = {"stress": "#c2185b", "caffeine": "#f48fb1", "sleep_debt": "#7b1fa2", "dehydration": "#ff7043"}


def entropy(b):
    return -sum(p * math.log2(p) for p in b.values() if p > 0)


def run_one(cond, cause, seed):
    prior = A.chat_to_prior(SENTENCES[cause]) if cond == "thompson_text" else A.normalize({h: 1 for h in A.HYPOTHESES})
    ag = A.AuraLoop(prior, seed=seed)
    user = A.SimulatedUser(cause, seed=seed)
    rng = random.Random(seed + 999)
    rows = [{"round": 0, "exercise": "", "outcome": "", "reward": None, **{f"P_{h}": prior[h] for h in A.HYPOTHESES},
             "P_true": prior[cause], "entropy": entropy(prior), "correct": int(max(prior, key=prior.get) == cause)}]
    for r in range(1, ROUNDS + 1):
        ex = rng.choice(list(ag.exercises)) if cond == "random" else ag.pick_exercise()
        hr, felt = user.run(ex)
        outcome, reward = ag.process_response(ex, hr, felt)
        b = ag.belief
        rows.append({"round": r, "exercise": ex, "outcome": outcome, "reward": round(reward, 4),
                     **{f"P_{h}": round(b[h], 4) for h in A.HYPOTHESES}, "P_true": round(b[cause], 4),
                     "entropy": round(entropy(b), 4), "correct": int(max(b, key=b.get) == cause)})
    return rows


def svg_lines(series, ymin=0.0, ymax=1.0, w=560, h=260, ylab="", xlab="round", xmax=ROUNDS):
    L, R, T, B = 46, 12, 12, 34
    X = lambda x: L + (w - L - R) * x / xmax
    Y = lambda y: h - B - (h - B - T) * (y - ymin) / (ymax - ymin)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" style="width:100%;max-width:{w}px">']
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        out.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#f3d6e2"/>'
                   f'<text x="4" y="{Y(v) + 4:.1f}" font-size="11" fill="#8a5a70">{v:.2f}</text>')
    for x in range(0, xmax + 1, max(1, xmax // 10)):
        out.append(f'<text x="{X(x) - 4:.1f}" y="{h - 16}" font-size="11" fill="#8a5a70">{x}</text>')
    out.append(f'<text x="{w / 2 - 20:.0f}" y="{h - 2}" font-size="11" fill="#8a5a70">{xlab}</text>')
    if ylab:
        out.append(f'<text x="{L}" y="{T + 2}" font-size="11" fill="#8a5a70">{html.escape(ylab)}</text>')
    for name, pts, col, dash in series:
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.6" {"stroke-dasharray=\"6 4\"" if dash else ""}/>')
    out.append("</svg>")
    leg = " ".join(f'<span style="margin-right:14px"><i style="display:inline-block;width:12px;height:12px;border-radius:50%;'
                   f'background:{c};margin-right:4px;vertical-align:-1px"></i>{html.escape(n)}</span>' for n, _, c, _ in series)
    return f'<div style="font-size:12px;color:#8a5a70">{leg}</div>' + "".join(out)


def live_section():
    parts = []
    for fname, label in (("user_data.json", "Everyday profile"), ("elder_data.json", "Elder care profile")):
        p = os.path.join(HERE, fname)
        if not os.path.exists(p):
            continue
        try:
            d = json.load(open(p))
        except Exception:
            continue
        hist, log = d.get("belief_history") or [], d.get("session_log") or []
        if len(hist) < 2:
            continue
        name = (d.get("profile") or {}).get("name", "")
        by = {f"#{e['round']} {e['exercise']}": e for e in log}
        rows = [["step", "event", *[f"P({h})" for h in A.HYPOTHESES], "top cause", "entropy", "exercise", "outcome", "felt", "reward"]]
        for i, hh in enumerate(hist):
            b = hh["belief"]
            e = by.get(hh["label"], {})
            rows.append([i, hh["label"], *[round(b[h], 3) for h in A.HYPOTHESES], max(b, key=b.get),
                         round(entropy(b), 3), e.get("exercise", ""), e.get("outcome", ""), e.get("felt", ""), e.get("reward", "")])
        out = os.path.join(DOCS, f"convergence_live_{fname.split('_')[0]}.csv")
        with open(out, "w", newline="") as f:
            csv.writer(f).writerows(rows)
        series = [(h.replace("_", " "), [(i, hh["belief"][h]) for i, hh in enumerate(hist)], CAUSE_COLORS[h], False)
                  for h in A.HYPOTHESES]
        table = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows[1:][-25:])
        parts.append(f"<h3>{label}: {html.escape(name)}</h3><p>How the four cause probabilities moved after each real popup "
                     f"answer and exercise ({len(hist) - 1} updates, {len(log)} sessions).</p>"
                     + svg_lines(series, xlab="update", xmax=max(len(hist) - 1, 1)) +
                     f'<div style="overflow-x:auto"><table><tr>{"".join(f"<th>{c}</th>" for c in rows[0])}</tr>{table}</table></div>'
                     f'<p class="n">Full log: {os.path.basename(out)}</p>')
    return "".join(parts) or "<p>No live sessions yet. Use the app (answer a popup and try an option), then run this script again.</p>"


def main():
    os.makedirs(DOCS, exist_ok=True)
    t0 = time.time()
    allrows = []
    for cond, _ in CONDITIONS:
        for cause in A.HYPOTHESES:
            for seed in range(SEEDS):
                for r in run_one(cond, cause, seed):
                    allrows.append({"condition": cond, "true_cause": cause, "seed": seed, **r})
    keys = list(allrows[0])
    with open(os.path.join(DOCS, "convergence_sim_rounds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(allrows)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    summ, by = [], {}
    for r in allrows:
        by.setdefault((r["condition"], r["round"]), []).append(r)
    for cond, label in CONDITIONS:
        for rd in range(ROUNDS + 1):
            g = by[(cond, rd)]
            summ.append({"condition": cond, "round": rd, "mean_P_true": round(mean([x["P_true"] for x in g]), 4),
                         "accuracy": round(mean([x["correct"] for x in g]), 4), "mean_entropy": round(mean([x["entropy"] for x in g]), 4),
                         "mean_reward": None if rd == 0 else round(mean([x["reward"] for x in g]), 4)})
    with open(os.path.join(DOCS, "convergence_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader(); w.writerows(summ)

    S = {(s["condition"], s["round"]): s for s in summ}
    ch_p = svg_lines([(l, [(r, S[(c, r)]["mean_P_true"]) for r in range(ROUNDS + 1)], COLORS[c], c == "random")
                      for c, l in CONDITIONS], ylab="probability given to the TRUE cause")
    ch_a = svg_lines([(l, [(r, S[(c, r)]["accuracy"]) for r in range(ROUNDS + 1)], COLORS[c], c == "random")
                      for c, l in CONDITIONS], ylab="share of users where the top guess is right")
    ch_e = svg_lines([(l, [(r, S[(c, r)]["mean_entropy"]) for r in range(ROUNDS + 1)], COLORS[c], c == "random")
                      for c, l in CONDITIONS], ymax=2.0, ylab="uncertainty (entropy, bits; 2 = no idea)")
    cum = {}
    for c, _ in CONDITIONS:
        acc, pts = 0.0, []
        for r in range(1, ROUNDS + 1):
            acc += S[(c, r)]["mean_reward"]
            pts.append((r, acc / r))
        cum[c] = pts
    ch_r = svg_lines([(l, cum[c], COLORS[c], c == "random") for c, l in CONDITIONS], ylab="average reward so far (0-1)")

    # per-cause table and rounds-to-converge
    trows = []
    for cond, label in CONDITIONS:
        for cause in A.HYPOTHESES:
            runs = {}
            for r in allrows:
                if r["condition"] == cond and r["true_cause"] == cause:
                    runs.setdefault(r["seed"], []).append(r)
            fin = [rs[-1] for rs in runs.values()]
            conv = []
            for rs in runs.values():
                hit = next((x["round"] for x in rs if x["P_true"] >= 0.8), None)
                conv.append(hit)
            got = [x for x in conv if x is not None]
            trows.append([label, cause.replace("_", " "), f"{mean([x['correct'] for x in fin]):.0%}",
                          f"{mean([x['P_true'] for x in fin]):.2f}",
                          f"{len(got) / len(conv):.0%}", f"{mean(got):.1f}" if got else "-",
                          f"{mean([x['reward'] for rs in runs.values() for x in rs if x['reward'] is not None]):.2f}"])
    table = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in trows)
    last = {c: S[(c, ROUNDS)] for c, _ in CONDITIONS}
    key = (f"After {ROUNDS} rounds the engine puts on average <b>{last['thompson']['mean_P_true']:.0%}</b> probability on the true "
           f"cause with physiology only, and <b>{last['thompson_text']['mean_P_true']:.0%}</b> when the popup answer is added "
           f"(random order: {last['random']['mean_P_true']:.0%}). The top guess is right for "
           f"<b>{last['thompson']['accuracy']:.0%}</b> / <b>{last['thompson_text']['accuracy']:.0%}</b> of simulated users "
           f"(random: {last['random']['accuracy']:.0%}).")
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AuraLoop performance and convergence logs</title><style>
body{{font-family:"Avenir Next",Nunito,"Segoe UI",sans-serif;background:#fff3f8;color:#4a1730;margin:0}}main{{max-width:1050px;margin:auto;padding:20px}}
h1{{color:#880e4f}}h2{{color:#c2185b;margin-top:34px}}.card{{background:#fff;border-radius:20px;padding:16px;border:1px solid #ffe3ee;margin:12px 0}}
.g{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}@media(max-width:800px){{.g{{grid-template-columns:1fr}}}}
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid #ffe3ee;padding:6px;text-align:left}}.n{{font-size:12.5px;color:#8a5a70}}
</style></head><body><main><h1>AuraLoop: performance and convergence logs</h1>
<p class="n">Generated {time.strftime('%Y-%m-%d %H:%M')} by convergence_report.py in {time.time() - t0:.1f} s.
{len(allrows):,} logged rounds: {len(CONDITIONS)} conditions × 4 hidden causes × {SEEDS} simulated users × {ROUNDS} rounds.</p>
<div class="card"><b>Key result.</b> {key}</div>
<h2>A. Simulated benchmark (the true cause is known)</h2>
<p>Each simulated user has a hidden cause and produces realistic heart-rate streams for every option tried. The real engine runs
unchanged: Bayes update of the 4 cause probabilities after each outcome, Thompson sampling to pick the next option.</p>
<div class="g"><div class="card"><b>Belief in the true cause</b><p class="n">Should rise towards 1 as evidence builds up.</p>{ch_p}</div>
<div class="card"><b>Top guess correct</b><p class="n">Share of users whose most likely cause is the real one.</p>{ch_a}</div>
<div class="card"><b>Uncertainty</b><p class="n">Entropy of the 4 probabilities; falls as the engine becomes sure.</p>{ch_e}</div>
<div class="card"><b>Reward</b><p class="n">How well chosen options worked on average (Thompson sampling vs random).</p>{ch_r}</div></div>
<div class="card"><b>Per cause</b><div style="overflow-x:auto"><table><tr><th>Condition</th><th>True cause</th><th>Top guess right (round {ROUNDS})</th>
<th>Mean P(true)</th><th>Reached 80% certainty</th><th>Rounds to 80%</th><th>Mean reward</th></tr>{table}</table></div>
<p class="n">Full logs: convergence_sim_rounds.csv (every round), convergence_summary.csv (averages).</p></div>
<h2>B. Live logs from this laptop</h2><div class="card">{live_section()}</div>
<p class="n">Limits: simulated users follow the same likelihood model the engine assumes, so part A shows the method converges as designed,
not clinical accuracy. Live numbers depend on how many popups were answered and options tried.</p></main></body></html>"""
    with open(os.path.join(DOCS, "convergence_report.html"), "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"Wrote docs/convergence_report.html, convergence_sim_rounds.csv ({len(allrows)} rows), convergence_summary.csv "
          f"in {time.time() - t0:.1f} s")
    print("Key result:", html.unescape(key.replace("<b>", "").replace("</b>", "")))


if __name__ == "__main__":
    main()
