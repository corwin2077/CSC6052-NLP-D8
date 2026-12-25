#!/usr/bin/env python3
"""Phase 1 again with another judge from configs/rl/shared.toml (default: the same model with reasoning switched on).

    python3 selection/legal/rejudge.py [--judge quality_judge] [--settings holistic hand auto] [--phase1 DIR]

Same prompts, questions, answers and rubrics as `legal.py judge`; only the judge changes. Writes
DIR/rejudge_<judge>/judge_<setting>.jsonl and a zip with ids, scores and labels only (no text). Finished calls are
cached, so running the same command again only repeats failed ones.
"""
import argparse, json, os, sys, time, zipfile

ap = argparse.ArgumentParser()
ap.add_argument("--judge", default="quality_judge")
ap.add_argument("--settings", nargs="+", default=["holistic", "hand", "auto"])
ap.add_argument("--phase1", default=os.path.join(os.environ.get("D8_RUNS", "runs"), "legal", "phase1"))
ap.add_argument("--project", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ap.add_argument("--fake", action="store_true", help="rule-based judge, no API key")
a = ap.parse_args()
for x in ("", os.path.join("..", "common")):
    sys.path.insert(0, os.path.abspath(os.path.join(a.project, x)))
from d8.rl.config import build_reward, load_config      # noqa: E402
from d8.rl.contract import RubricItem                   # noqa: E402

P = lambda f: os.path.join(a.phase1, f)                                          # noqa: E731
rd = lambda f: [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]     # noqa: E731
cfg = load_config("rubric")
if a.fake:
    cfg["judges"][a.judge] = dict(cfg["judges"]["fake"])
    cfg["reward"]["cache"] = False
qs, resp = {r["qid"]: r["text"] for r in rd(P("questions.jsonl"))}, rd(P("responses.jsonl"))
out, bad = P(f"rejudge_{a.judge}"), 0
os.makedirs(out, exist_ok=True)
for s in a.settings:
    rub = None
    if s != "holistic":
        R = {r["qid"]: r["rubric"] for r in rd(P(f"{s}_rubrics.jsonl"))}
        rub = [[RubricItem(x["criterion"], x["points"], x.get("dimension", "")) for x in R[r["qid"]]] for r in resp]
    reward, t = build_reward(cfg, out, judge=a.judge, kind="holistic" if s == "holistic" else "rubric", tag=s), time.time()
    print(f"[run] {s}: {len(resp)} answers", flush=True)
    vs = reward.score_many([qs[r["qid"]] for r in resp], [r["text"] for r in resp], rub, ids=[r["rid"] for r in resp])
    summ = reward.summary()
    reward.close()
    with open(os.path.join(out, f"judge_{s}.jsonl"), "w", encoding="utf-8") as f:
        for r, v in zip(resp, vs):
            f.write(json.dumps({"rid": r["rid"], "qid": r["qid"], "setting": s, "judge": a.judge, "status": v.status,
                                "score": v.score, "labels": v.labels}) + "\n")
    fail = sum(v.status not in ("ok", "cached") for v in vs)
    bad += fail
    print(f"[{'FAIL' if fail else 'ok'}] {s}: {len(vs) - fail}/{len(vs)} judged, {time.time() - t:.0f} s, "
          f"est. cost ${summ.get('est_cost_usd', 0):.3f} (off-peak price)", flush=True)
z = P(f"rejudge_{a.judge}.zip")
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for s in a.settings:
        f.write(os.path.join(out, f"judge_{s}.jsonl"), f"judge_{s}.jsonl")
print(f"[{'FAIL, run the same command again' if bad else 'ok'}] {z}")
sys.exit(bool(bad))
