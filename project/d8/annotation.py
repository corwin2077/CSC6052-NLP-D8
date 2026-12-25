"""Expert annotation sheets: export blinded CSVs, import filled ones.

Each expert gets one CSV. Rows are (response, hand criterion) pairs plus one holistic row per response.
Model identity is never shown. A small share of rows is duplicated to measure self-consistency;
the key file (kept in run_dir, not sent to experts) records which rows are duplicates.
"""
from __future__ import annotations

import csv
import json
import os
import random

from nlpr import io
from nlpr.schemas import Criterion, Judgment, Response

from .config import Config
from .stages import load_prompts

HOLISTIC = "__holistic__"
FIELDS = ["row_id", "prompt", "response", "criterion", "answer", "note"]
INSTRUCTIONS = ("answer: for criterion rows write 1 (satisfied), 0 (not satisfied) or NA (cannot judge); "
                "for HOLISTIC rows write an integer 1-10. Do not edit other columns.")


def export(cfg: Config) -> list[str]:
    experts = cfg.get("annotation", "experts", ["expert_1", "expert_2"])
    dup_rate = float(cfg.get("annotation", "duplicate_rate", 0.05))
    responses = io.read_jsonl(cfg.path("responses.jsonl"), Response)
    prompts = {p.id: p for p in load_prompts(cfg)}
    crits: dict = {}
    for c in io.read_jsonl(cfg.path("criteria_hand.jsonl"), Criterion):
        crits.setdefault(c.prompt_id, []).append(c)
    base = []
    for r in responses:
        base.append((r.id, HOLISTIC, "HOLISTIC: overall quality 1-10"))
        for c in crits.get(r.prompt_id, []):
            base.append((r.id, c.id, c.text))
    rtext = {r.id: r for r in responses}
    paths = []
    for e_i, expert in enumerate(experts):
        rng = random.Random(cfg.seed * 1000 + e_i)
        rows = list(base)
        dups = rng.sample(rows, max(1, int(dup_rate * len(rows)))) if rows else []
        rows += dups
        rng.shuffle(rows)
        key = []
        out_dir = os.path.join(cfg.run_dir, "annotation")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{expert}.csv")
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            for i, (rid, cid, ctext) in enumerate(rows, 1):
                row_id = f"{expert}-{i:05d}"
                key.append({"row_id": row_id, "response_id": rid, "criterion_id": cid})
                r = rtext[rid]
                w.writerow([row_id, prompts[r.prompt_id].text, r.text, ctext, "", ""])
        with open(os.path.join(out_dir, f"{expert}.key.json"), "w", encoding="utf-8") as f:
            json.dump({"instructions": INSTRUCTIONS, "rows": key}, f, ensure_ascii=False)
        paths.append(path)
    return paths


def import_filled(cfg: Config) -> tuple[str, dict]:
    """Read run_dir/annotation/<expert>.filled.csv (or <expert>.csv if already filled in place)."""
    experts = cfg.get("annotation", "experts", ["expert_1", "expert_2"])
    out_dir = os.path.join(cfg.run_dir, "annotation")
    judgments, consistency = [], {}
    for expert in experts:
        key = {k["row_id"]: k for k in json.load(open(os.path.join(out_dir, f"{expert}.key.json"), encoding="utf-8"))["rows"]}
        src = os.path.join(out_dir, f"{expert}.filled.csv")
        if not os.path.exists(src):
            src = os.path.join(out_dir, f"{expert}.csv")
        seen: dict = {}
        agree = total = 0
        with open(src, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                k = key[row["row_id"]]
                ans = (row.get("answer") or "").strip()
                if not ans:
                    continue
                pair = (k["response_id"], k["criterion_id"])
                if pair in seen:  # duplicate row: self-consistency only, do not double count
                    total += 1
                    agree += int(seen[pair] == ans)
                    continue
                seen[pair] = ans
                if k["criterion_id"] == HOLISTIC:
                    judgments.append(Judgment(response_id=k["response_id"], judge=expert, config="expert",
                                              score=float(ans), rationale=row.get("note", "")))
                else:
                    lab = True if ans == "1" else False if ans == "0" else None
                    judgments.append(Judgment(response_id=k["response_id"], judge=expert, config="expert",
                                              criterion_id=k["criterion_id"], label=lab, rationale=row.get("note", "")))
        consistency[expert] = {"duplicates_answered": total, "self_agreement": (agree / total) if total else None}
    path = cfg.path("judgments_experts.jsonl")
    io.write_jsonl(path, judgments)
    return path, consistency
