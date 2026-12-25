"""Text-free result zip for the Mac: /ai/data/nlp/D8/outbox/d8rl-results.zip (+ .sha256). Run from the D8 project dir.

    $PY rl.py pack            # the queue also calls this after the smoke, after training and at the end

What goes in (numbers, ids, configs, short log tails); what never does (question text, model answers, judge
evidence, weights). Every file is screened: a JSON/CSV/log line holding a long run of Chinese text is dropped,
because question and answer text in this project is Chinese. Exceptions, on purpose: config.resolved.json (our own
prompt templates) and rubric_audit.md (rubric items only, no question text; for the rubric review).
The previous zip is kept as d8rl-results-<time>.zip.
"""
from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import os
import re
import sys
import zipfile

from .config import code_version, runs_root

CJK_RUN = re.compile(r"[一-鿿]{12,}")
RUN_FILES = ["summary.json", "metrics.jsonl", "config.resolved.json", "phase.txt", "exit_code.txt", "failure.json"]
EXEMPT = {"config.resolved.json", "rubric_audit.md"}
LOG_TAIL = 80


def outbox() -> str:
    return os.path.join(os.path.dirname(runs_root().rstrip("/")), "outbox")


def _clean_lines(text: str) -> tuple[str, int]:
    keep, dropped = [], 0
    for line in text.splitlines():
        if CJK_RUN.search(line):
            dropped += 1
            keep.append("[line with long Chinese text removed]")
        else:
            keep.append(line)
    return "\n".join(keep) + "\n", dropped


def collect() -> list[tuple[str, str]]:
    """[(path on disk, path in zip)]"""
    rl = os.path.join(runs_root(), "rl")
    out = []
    for d in sorted(glob.glob(os.path.join(rl, "*"))):
        name = os.path.basename(d)
        if not os.path.isdir(d) or name in ("data", "cache", "eval", "queue", "results", "rubrics") \
                or ".prev-" in name or name.startswith("eval-"):
            continue
        for f in RUN_FILES:
            p = os.path.join(d, f)
            if os.path.exists(p):
                out.append((p, f"runs/{name}/{f}"))
    for p in sorted(glob.glob(os.path.join(rl, "results", "**", "*"), recursive=True)):
        if os.path.isfile(p):
            out.append((p, "results/" + os.path.relpath(p, os.path.join(rl, "results"))))
    for f in ("stages.json", "active.json", "phase.txt", "exit_code.txt", "failure.json"):
        p = os.path.join(rl, "queue", f)
        if os.path.exists(p):
            out.append((p, f"queue/{f}"))
    for p in sorted(glob.glob(os.path.join(rl, "queue", "logs", "*.log"))):
        out.append((p, f"queue/logs/{os.path.basename(p)}"))
    for p in (os.path.join(rl, "ledger.jsonl"), os.path.join(rl, "rubrics", "dropped.json")):
        if os.path.exists(p):
            out.append((p, os.path.basename(p)))
    return out


def main(argv=None) -> int:
    box = outbox()
    os.makedirs(box, exist_ok=True)
    target = os.path.join(box, "d8rl-results.zip")
    if os.path.exists(target):
        stamp = dt.datetime.fromtimestamp(os.path.getmtime(target)).strftime("%m%d-%H%M%S")
        os.replace(target, os.path.join(box, f"d8rl-results-{stamp}.zip"))
    manifest = {"created": dt.datetime.now().isoformat(timespec="seconds"), "code": code_version(), "files": [],
                "lines_removed": {}}
    tmp = target + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in collect():
            with open(src, encoding="utf-8", errors="replace") as f:
                text = f.read()
            if arc.endswith(".log"):
                text = "\n".join(text.splitlines()[-LOG_TAIL:]) + "\n"
            if os.path.basename(arc) not in EXEMPT:
                text, dropped = _clean_lines(text)
                if dropped:
                    manifest["lines_removed"][arc] = dropped
            z.writestr(arc, text)
            manifest["files"].append(arc)
        z.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=1))
    os.replace(tmp, target)
    with open(target, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(target + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{digest}  d8rl-results.zip\n")
    print(f"[ok] {len(manifest['files'])} files -> {target} (sha256 {digest[:16]}...)")
    if manifest["lines_removed"]:
        print(f"[info] lines with long Chinese text removed: {manifest['lines_removed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
