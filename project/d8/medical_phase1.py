"""D8 phase 1, medical line. Same steps, models, prompts and checks as the legal line (d8/legal_phase1.py); only this differs:

- questions come from a private JSONL ({"id", "prompt"} per line) instead of LexRubric; ids are kept (Q02..Q28);
- every question gets one fixed background sentence, because six of them do not say that the asker is pregnant or
  postpartum. It is part of `text`, so responders, rubric writers, judge and experts all read the same question;
  `raw_text` keeps the original wording (the contamination check uses it);
- the domain string and one phrase ("current clinical guidelines" instead of "the applicable law") in the prompts;
- everything lands in $D8_RUNS/medical/phase1 and medical-phase1-*.zip, so legal results are never touched.

Question text and answers never enter the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

from . import legal_phase1 as L
from . import templates as T

NAME, ENTRY = "medical", "medical.py"
DOMAIN = "Chinese obstetric consultation (pregnancy and postpartum)"
CONTEXT = "（提问者是孕期或产后女性。）"
SRC_DEFAULT = os.path.join(L.D8_HOME, "incoming", "medical_questions_v1.jsonl")
N_QUESTIONS = 25


def configure() -> None:
    """Point the shared phase-1 steps at the medical line (this process only)."""
    L.NAME, L.ENTRY, L.DOMAIN, L.KNOWLEDGE = NAME, ENTRY, DOMAIN, T.KNOWLEDGE_MEDICAL
    L.OUT = os.path.join(os.environ.get("D8_RUNS", os.path.join(L.HERE, "runs")), "medical", "phase1")


def build_questions(rows: list[dict], source: str, context: str = CONTEXT) -> list[dict]:
    out = []
    for r in rows:
        qid, raw = str(r["id"]).strip(), str(r["prompt"]).strip()
        if not qid or not raw:
            raise ValueError(f"empty id or prompt: {r}")
        out.append({"qid": qid, "source": source, "topic": "孕产", "type": "", "text": context + raw, "raw_text": raw,
                    "context": context})
    ids = [q["qid"] for q in out]
    if len(out) != N_QUESTIONS or len(set(ids)) != N_QUESTIONS or len({q["raw_text"] for q in out}) != N_QUESTIONS:
        raise ValueError(f"expected {N_QUESTIONS} different questions with different ids, got {len(out)} rows, "
                         f"{len(set(ids))} ids")
    return out


def cmd_questions(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog=f"{ENTRY} questions")
    ap.add_argument("--src", default=SRC_DEFAULT)
    a = ap.parse_args(argv)
    dst = L.p("questions.jsonl")
    if not os.path.exists(a.src):
        print(f"[FAIL] question file not found: {a.src}")
        return 1
    with open(a.src, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:12]
    try:
        qs = build_questions(L.read_jsonl(a.src), f"{os.path.basename(a.src)}:{sha}")
    except (KeyError, ValueError) as e:
        print(f"[FAIL] {a.src}: {e}")
        return 1
    if os.path.exists(dst) and L.read_jsonl(dst) != qs and os.path.isdir(L.p("gen")) and os.listdir(L.p("gen")):
        print(f"[FAIL] answers for a different question file already exist in {L.OUT}; not overwriting")
        return 1
    L.write_jsonl(dst, qs)
    print(f"[ok] {len(qs)} questions (source sha256 {sha}) -> {dst}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    configure()
    if argv and argv[0] == "questions":
        return cmd_questions(argv[1:])
    return L.main(argv)
