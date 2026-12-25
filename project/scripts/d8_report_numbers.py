#!/usr/bin/env python3
"""Server, CPU only, no API: the remaining numbers for the report (F6, F8, F9). Prints numbers only, no text.

    $PY scripts/d8_report_numbers.py

F6  Table 1 recomputed from the judge's labels: points-weighted (partial = 0), and the plain share of items met.
F8  contamination check of the current 25 legal questions.
F9a holistic runs: reward on complete answers only, first 20 vs last 20 training steps (complete = under the token cap,
    re-tokenised with the policy's tokenizer).
F9b rubric runs: the reward split into met / partial / negative items, points-weighted, first 20 vs last 20 steps.
"""
import glob, json, os, statistics as st

RUNS = os.environ.get("D8_RUNS", "/ai/data/nlp/D8/runs")
rd = lambda f: [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]   # noqa: E731
mean = lambda v: st.mean(v) if v else float("nan")                               # noqa: E731


def section(name, fn):
    print(f"\n=== {name}")
    try:
        fn()
    except Exception as e:                       # one missing file must not hide the other sections
        print(f"[skip] {type(e).__name__}: {e}")


def f6():
    d = os.path.join(RUNS, "legal", "phase1")
    code = {r["rid"]: r["model_code"] for r in rd(os.path.join(d, "responses.jsonl"))}
    length = {}
    for r in rd(os.path.join(d, "responses.jsonl")):
        length.setdefault(r["model_code"], []).append(len(r["text"]))
    hol = {}
    for r in rd(os.path.join(d, "judge_holistic.jsonl")):
        hol.setdefault(code[r["rid"]], []).append(r["score"])
    for s in ("auto", "hand"):
        try:
            rub = {r["qid"]: r["rubric"] for r in rd(os.path.join(d, f"{s}_rubrics.jsonl")) if not r.get("error")}
            W, U = {}, {}
            for r in rd(os.path.join(d, f"judge_{s}.jsonl")):
                it = rub.get(r["qid"])
                if not it or not r.get("labels") or len(it) != len(r["labels"]):
                    continue
                pos = sum(x["points"] for x in it if x["points"] > 0)
                v = sum(x["points"] for x, l in zip(it, r["labels"]) if l == "met") / pos
                W.setdefault(code[r["rid"]], []).append(max(0, min(1, v)))
                U.setdefault(code[r["rid"]], []).append(sum(l == "met" for l in r["labels"]) / len(it))
            for m in sorted(W):
                print(f"{s} {m}: n={len(W[m])} weighted {mean(W[m]):.3f}, plain share met {mean(U[m]):.3f}, holistic {mean(hol[m]):.2f}, chars {mean(length[m]):.0f}")
        except FileNotFoundError as e:
            print(f"[missing] {s}: {e.filename}")


def f8():
    d = os.path.join(RUNS, "legal", "phase1")
    c = json.load(open(os.path.join(d, "contamination.json")))
    print(c["counts"], "noise floor", round(c["noise_floor_median"], 3), [q["qid"] + ":" + q["verdict"] for q in c["questions"] if q["verdict"] != "PASS"])
    s = json.load(open(os.path.join(d, "summary.json")))
    print(s["stats"])


def telemetry(run):
    fs = glob.glob(os.path.join(RUNS, "rl", run, "telemetry", "train_*.jsonl"))
    rows = [r for f in fs for r in rd(f) if r.get("reward") is not None]
    top = max(r["step"] for r in rows)
    low = min(r["step"] for r in rows)
    return rows, (lambda r: r["step"] < low + 20), (lambda r: r["step"] > top - 20)


def f9a():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    for run in ("holistic-s0", "holistic-s1"):
        rows, first, last = telemetry(run)
        for name, w in (("first20", first), ("last20", last)):
            R = [r for r in rows if w(r)]
            n = [len(x) for x in tok([r["completion"] for r in R], add_special_tokens=False)["input_ids"]]
            full, cut = [r["reward"] for r, k in zip(R, n) if k < 1020], [r["reward"] for r, k in zip(R, n) if k >= 1020]
            print(f"{run} {name}: all {mean([r['reward'] for r in R]):.4f} (n={len(R)}), complete {mean(full):.4f} (n={len(full)}), cut {mean(cut):.4f} (n={len(cut)}), share cut {len(cut) / len(R):.3f}")


def f9b():
    rub = {}
    for r in rd(os.path.join(RUNS, "rl", "data", "train_auto.jsonl")):
        rub[r["id"]] = json.loads(r["rubric"]) if isinstance(r["rubric"], str) else r["rubric"]
    for run in ("rubric-s0", "rubric-s1"):
        rows, first, last = telemetry(run)
        for name, w in (("first20", first), ("last20", last)):
            part = {"met": [], "partial": [], "negative": [], "reward": []}
            for r in rows:
                it = rub.get(r["id"])
                if not w(r) or not it or not r.get("labels") or len(it) != len(r["labels"]):
                    continue
                pos = sum(x["points"] for x in it if x["points"] > 0)
                z = list(zip(it, r["labels"]))
                part["met"].append(sum(x["points"] for x, l in z if x["points"] > 0 and l == "met") / pos)
                part["partial"].append(sum(.5 * x["points"] for x, l in z if x["points"] > 0 and l == "partial") / pos)
                part["negative"].append(sum(x["points"] * {"met": 1, "partial": .5}.get(l, 0) for x, l in z if x["points"] < 0) / pos)
                part["reward"].append(r["reward"])
            print(f"{run} {name}: n={len(part['reward'])} " + ", ".join(f"{k} {mean(v):+.4f}" for k, v in part.items()) + "  (parts add up to the reward before clipping at 0)")


for name, fn in (("F6 table 1", f6), ("F8 contamination", f8), ("F9a holistic reward on complete answers", f9a), ("F9b rubric reward by label", f9b)):
    section(name, fn)
print("\n[ok] done")
