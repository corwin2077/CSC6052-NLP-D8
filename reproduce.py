#!/usr/bin/env python3
"""One command for the tables of the report.

    python3 reproduce.py                    # no GPU, no API key, no packages: phase-2 tables + phase-1 demo
    python3 reproduce.py --phase1 DIR       # also recompute phase 1 from the experts' data (available on request)

1. Training and held-out tables are recomputed from the logged numbers in results/ and compared with the report.
2. Phase 1 (agreement table, "where the rubric score loses agreement") needs the raters' scores, which are not public.
   Without --phase1 the same scripts run on SYNTHETIC answers and scores, to show that the code and formats work.
   DIR must hold: responses.jsonl, hand_rubrics.jsonl, auto_rubrics.jsonl, judge_{holistic,auto,hand}.jsonl,
   lawyer_scores.jsonl, second_rater.jsonl.
Figures are written to figures/ when matplotlib is installed.
"""
import argparse, collections, csv, json, os, random, statistics as st, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RES, LEGAL = os.path.join(HERE, "results"), os.path.join(HERE, "project", "selection", "legal")
failed = []


def read(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(label, got, want):
    ok = [round(g, d) for g, (_, d) in zip(got, want)] == [w for w, _ in want]
    failed.extend([] if ok else [label])
    print(f"  {'OK  ' if ok else 'DIFF'} {label}: " + "  ".join(f"{g:.{d}f}" for g, (_, d) in zip(got, want)))


def training():
    print("\n== Training metrics, mean of the first 20 and last 20 steps (report: Table 2)")
    want = {"holistic-s0": (.325, .372, 852, 680, .54, .23), "holistic-s1": (.330, .385, 855, 746, .54, .28),
            "rubric-s0": (.226, .249, 870, 893, .58, .59), "rubric-s1": (.228, .274, 865, 899, .56, .58)}
    runs = collections.defaultdict(list)
    for r in read("train_curves.csv"):
        runs[r["run"]].append(r)
    for run, w in want.items():
        rows = sorted(runs[run], key=lambda r: int(r["step"]))
        got = [st.mean(float(r[c]) for r in part) for c in ("reward", "completions/mean_length", "completions/clipped_ratio")
               for part in (rows[:20], rows[-20:])]
        check(run + " reward, tokens, truncated", got, list(zip(w, (3, 3, 0, 0, 2, 2))))
    return runs


def heldout():
    print("\n== Held-out check, step 200 (report: Table 3)")
    want = {"base": (.276, None, 1081, .142), "holistic-s0@200": (.282, .60, 781, .004), "holistic-s1@200": (.284, .60, 882, .025),
            "rubric-s0@200": (.293, .56, 1060, .108), "rubric-s1@200": (.299, .56, 1023, .046)}
    rows = {r["model"]: r for r in read("eval_scores.csv")}
    for m, w in want.items():
        cols = [("rubric_score", 3), ("winrate_vs_base", 2), ("n_tokens", 0), ("truncated_frac", 3)]
        use = [(float(rows[m][c]), (x, d)) for (c, d), x in zip(cols, w) if x is not None]
        check(m + " rubric score, win rate, tokens, truncated", [g for g, _ in use], [x for _, x in use])
    ex = read("exploit.csv")
    met = sum(int(r["n_train_met"]) for r in ex)
    check("items met in training / rejected / downgraded by the second judge",
          [met, sum(float(r["exploit_rate"]) * int(r["n_train_met"]) for r in ex),
           sum(float(r["partial_rate"]) * int(r["n_train_met"]) for r in ex)], [(165, 0), (0, 0), (50, 0)])


def demo(d):
    """Synthetic data in the real formats: quality drives the scores, labels are noisy. No real answer or score inside."""
    rng = random.Random(0)
    out = collections.defaultdict(list)
    lab = lambda q: "met" if q > .8 else "partial" if q > .4 else "not_met"      # noqa: E731
    for i in range(1, 13):
        qid = f"L{i:02d}"
        for s in ("hand", "auto"):
            out[f"{s}_rubrics"].append({"qid": qid, "rubric": [
                {"criterion": f"synthetic item {k}" + " and one more claim" * (k % 3), "points": rng.choice([3, 4, 5]), "dimension": rng.choice(["accuracy", "completeness"])}
                for k in range(6)]})
        for j in range(4):
            rid, quality = f"R{4 * i + j:03d}", rng.random()
            text = f"Synthetic answer {rid}: " + " ".join(str(rng.randrange(10 ** 6)) for _ in range(rng.randrange(40, 160)))
            noisy = lambda s: min(1, max(0, rng.gauss(quality, s)))               # noqa: E731
            human = [lab(noisy(.25)) for _ in range(6)]
            sheet = {"qid": qid, "sheet_id": rid, "use": True, "text": text}
            out["responses"].append({"rid": rid, "qid": qid, "model_code": f"M{j + 1}", "text": text})
            out["lawyer_scores"].append({**sheet, "holistic": 1 + round(9 * noisy(.3))})
            out["second_rater"].append({**sheet, "holistic": 1 + round(9 * noisy(.15)), "labels": human})
            out["judge_holistic"].append({"rid": rid, "qid": qid, "score": 1 + round(9 * noisy(.15)), "labels": None})
            out["judge_hand"].append({"rid": rid, "qid": qid, "labels": [x if rng.random() < .8 else lab(noisy(.25)) for x in human]})
            out["judge_auto"].append({"rid": rid, "qid": qid, "labels": [lab(noisy(.25)) for _ in range(6)]})
    for name, rows in out.items():
        with open(os.path.join(d, name + ".jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)


def phase1(d, synthetic, boot):
    tag = "SYNTHETIC DATA, not the results of the report" if synthetic else "experts' data"
    law, second = os.path.join(d, "lawyer_scores.jsonl"), os.path.join(d, "second_rater.jsonl")
    for title, cmd in (("Agreement with each rater (report: Table 1)", ["one_lawyer.py", law, "--second", second]),
                       ("Where the rubric score loses agreement (report: Section 5.2)", ["label_diagnosis.py", second, "--lawyer", law])):
        print(f"\n== {title}  [{tag}]", flush=True)
        rc = subprocess.run([sys.executable, os.path.join(LEGAL, cmd[0])] + cmd[1:] + ["--phase1", d, "--boot", str(boot)]).returncode
        if rc:
            failed.append(cmd[0])


def figures(runs):
    try:
        import matplotlib
    except ImportError:
        print("\n[figures] matplotlib is not installed, skipped (pip install matplotlib)")
        return
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    subprocess.run([sys.executable, os.path.join(HERE, "project", "scripts", "d8_fig_pairs.py"), os.path.join(HERE, "figures", "pairs.pdf")], check=True)
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    for run, rows in runs.items():
        rows = sorted(rows, key=lambda r: int(r["step"]))
        y = [float(r["completions/clipped_ratio"]) for r in rows]
        ax.plot(range(15, len(y) + 1), [st.mean(y[i - 15:i]) for i in range(15, len(y) + 1)], label=run,
                color="#257de0" if run.startswith("holistic") else "#f47230", ls="-" if run.endswith("0") else "--")
    ax.set(xlabel="Training step", ylabel="Share cut at 1,024 tokens", ylim=(0, .8))
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(os.path.join(HERE, "figures", "truncation.pdf"), bbox_inches="tight")
    print("\n[figures] figures/pairs.pdf (Figure 2), figures/truncation.pdf (Figure 3, right)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase1", default="", help="folder with the experts' data")
    a = ap.parse_args()
    curves = training()
    heldout()
    if a.phase1:
        phase1(os.path.abspath(a.phase1), False, 10000)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            demo(tmp)
            phase1(tmp, True, 500)
    figures(curves)
    print("\n" + ("[FAIL] " + ", ".join(failed) if failed else "[ok] every recomputed number matches the report"))
    sys.exit(bool(failed))
