"""Budget ledger: every run appends one RunRecord. Matched-budget claims are checked from here."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from collections import defaultdict

from .io import append_jsonl, read_jsonl
from .schemas import RunRecord


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class Ledger:
    def __init__(self, path: str):
        self.path = path

    def append(self, rec: RunRecord) -> None:
        if not rec.run_id or not rec.project or not rec.stage:
            raise ValueError("RunRecord needs run_id, project and stage")
        append_jsonl(self.path, rec)

    def records(self) -> list[RunRecord]:
        try:
            return read_jsonl(self.path, RunRecord)
        except FileNotFoundError:
            return []

    def totals(self, by: str = "condition") -> dict:
        agg: dict = defaultdict(lambda: defaultdict(float))
        for r in self.records():
            key = getattr(r, by)
            for f in ("gpu_hours", "steps", "samples_seen", "train_tokens", "gen_tokens", "api_calls", "api_cost_usd"):
                agg[key][f] += getattr(r, f)
        return {k: dict(v) for k, v in agg.items()}

    def check_matched(self, conditions: list[str], field: str = "gpu_hours", rel_tol: float = 0.10) -> tuple[bool, dict]:
        """True if every listed condition's total `field` is within rel_tol of their mean."""
        t = self.totals("condition")
        vals = {c: t.get(c, {}).get(field, 0.0) for c in conditions}
        mean = sum(vals.values()) / max(len(vals), 1)
        ok = mean > 0 and all(abs(v - mean) <= rel_tol * mean for v in vals.values())
        return ok, vals
