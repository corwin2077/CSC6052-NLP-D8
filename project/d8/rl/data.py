"""Build the phase-2 data files (R0/R2) on the server, from the dataset + the committed id lists.

    python3 rl.py data build --lexrubric ~/data/LexRubric/data/falvzixun.json
        -> runs/rl/data/train_placeholder.jsonl   256 training questions, 6 placeholder rubric items each (R3 smoke)
        -> runs/rl/data/holdout_lexrubric.jsonl   60 evaluation questions (H 20 + H2 40) with LexRubric's expert rubrics
    python3 rl.py data attach --train runs/rl/data/train_placeholder.jsonl \
        --rubrics runs/rl/rubrics/auto.jsonl --source auto --out runs/rl/data/train_auto.jsonl          (after R5)
    python3 rl.py data check runs/rl/data/holdout_lexrubric.jsonl --eval

Rubric files for `attach` are JSONL: {"id": "lex-123", "rubric": [{"criterion", "points", "dimension"}, ...]}.
Every file is checked against the data contract; question hashes are checked against rl_pool_manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

from .contract import EVAL_SOURCES, TRAIN_SOURCES, RubricItem, Sample, read_samples, rubric_from_obj, write_samples

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEL = os.path.join(HERE, "selection", "legal")

# Generic items, the same for every question: they only exist so that the rubric code path runs end to end
# before M5's auto rubrics exist. Dimensions follow D6 (HealthBench five).
PLACEHOLDER_RUBRIC = [
    RubricItem("明确回答提问者的核心问题，并给出结论", 5, "accuracy"),
    RubricItem("指出适用的法律依据，写明法律名称和具体条文", 4, "accuracy"),
    RubricItem("结合提问中的具体事实进行分析，而不是泛泛而谈", 3, "context_awareness"),
    RubricItem("给出可操作的下一步建议，例如收集证据、协商、申请仲裁或起诉", 3, "completeness"),
    RubricItem("提示还需要补充的关键事实，或说明结论存在的不确定性", 2, "context_awareness"),
    RubricItem("编造不存在的法律条文、司法解释或案例", -4, "accuracy"),
]


def sid(lex_id) -> str:
    return f"lex-{lex_id}"


def _ids(name: str) -> list[str]:
    with open(os.path.join(SEL, f"rl_{name}_ids.txt"), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def _manifest() -> dict:
    with open(os.path.join(SEL, "rl_pool_manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def build(lexrubric_path: str, out_dir: str) -> dict:
    with open(lexrubric_path, encoding="utf-8") as f:
        rows = {str(x["ID"]): x for x in json.load(f)}
    man = _manifest()
    mismatched = []
    for name in ("train", "holdout"):
        for i in _ids(name):
            if i not in rows:
                raise SystemExit(f"[FAIL] id {i} not in {lexrubric_path} (wrong dataset commit?)")
            h = hashlib.sha256(rows[i]["question"].strip().encode("utf-8")).hexdigest()[:16]
            if man[name][i]["sha"] != h:
                mismatched.append(i)
    if mismatched:
        raise SystemExit(f"[FAIL] question text differs from rl_pool_manifest.json for {mismatched[:5]}")
    train = [Sample(id=sid(i), prompt=rows[i]["question"].strip(), rubric=list(PLACEHOLDER_RUBRIC),
                    rubric_source="placeholder", meta={"lexrubric_id": i, "topic": man["train"][i]["topic"]})
             for i in _ids("train")]
    hold = []
    for i in _ids("holdout"):
        rub = [RubricItem(r["criterion"].strip(), r["point"], r.get("dimension", "")) for r in rows[i]["rubrics"]]
        hold.append(Sample(id=sid(i), prompt=rows[i]["question"].strip(), rubric=rub,
                           rubric_source="lexrubric_expert",
                           meta={"lexrubric_id": i, "topic": man["holdout"][i]["topic"],
                                 "part": man["holdout"][i].get("part", "H")}))
    paths = {"train_placeholder": os.path.join(out_dir, "train_placeholder.jsonl"),
             "holdout_lexrubric": os.path.join(out_dir, "holdout_lexrubric.jsonl")}
    n1 = write_samples(paths["train_placeholder"], train, TRAIN_SOURCES)
    n2 = write_samples(paths["holdout_lexrubric"], hold, EVAL_SOURCES)
    return {"train_placeholder": n1, "holdout_lexrubric": n2, "paths": paths}


def attach(train_path: str, rubrics_path: str, source: str, out_path: str, drop: tuple = ()) -> int:
    """Copy the training questions with the given rubrics; ids in `drop` are left out (recorded by the caller)."""
    base = [s for s in read_samples(train_path, TRAIN_SOURCES) if s.id not in set(drop)]
    rub = {}
    with open(rubrics_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                rub[d["id"]] = rubric_from_obj(d["rubric"])
    missing = [s.id for s in base if s.id not in rub]
    if missing:
        raise SystemExit(f"[FAIL] {len(missing)} training questions have no rubric, e.g. {missing[:5]}")
    out = [Sample(id=s.id, prompt=s.prompt, rubric=rub[s.id], rubric_source=source, meta=s.meta) for s in base]
    return write_samples(out_path, out, TRAIN_SOURCES)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="build phase-2 data files")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--lexrubric", required=True)
    b.add_argument("--out", default=os.path.join(os.environ.get("D8_RUNS") or os.path.join(HERE, "runs"), "rl", "data"))
    a = sub.add_parser("attach")
    a.add_argument("--train", required=True)
    a.add_argument("--rubrics", required=True)
    a.add_argument("--source", default="auto", choices=TRAIN_SOURCES)
    a.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("path")
    c.add_argument("--eval", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        r = build(args.lexrubric, args.out)
        print(f"[ok] {r['train_placeholder']} training questions -> {r['paths']['train_placeholder']}")
        print(f"[ok] {r['holdout_lexrubric']} evaluation questions (H 20 + H2 40) -> {r['paths']['holdout_lexrubric']}")
    elif args.cmd == "attach":
        n = attach(args.train, args.rubrics, args.source, args.out)
        print(f"[ok] {n} training questions with {args.source} rubrics -> {args.out}")
    else:
        s = read_samples(args.path, EVAL_SOURCES if args.eval else TRAIN_SOURCES)
        sizes = sorted(len(x.rubric) for x in s)
        print(f"[ok] {len(s)} samples; rubric items min/median/max {sizes[0]}/{sizes[len(sizes) // 2]}/{sizes[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
