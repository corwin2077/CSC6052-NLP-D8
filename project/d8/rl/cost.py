"""Where the API money went: sums the judge telemetry (one line per judged completion) by run and judge.

    python3 rl.py cost                 # table on stdout + runs/rl/results/api_cost.csv (numbers only)

Telemetry cost_usd is computed at the OFF-PEAK price in [prices]. Calls made inside a peak window
([pricing.peak]) are billed at `multiplier` times that, so the table shows both: the off-peak estimate and the
estimate of what was actually billed. The provider's console is the ground truth; this is for "which part cost what".
Not covered: calls without judge telemetry (R5 training rubrics, judge-check, phase-1 legal/medical commands).
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import sys

from .config import get_dotted, load_config, project_path
from .offpeak import is_peak, peak_spec


def collect(run_root: str, spec: dict) -> list[dict]:
    agg = collections.defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "cached_tokens": 0,
                                           "completion_tokens": 0, "usd_offpeak": 0.0, "usd_billed": 0.0,
                                           "usd_at_peak": 0.0, "first_ts": None, "last_ts": None})
    mult = float(spec["multiplier"])
    for path in sorted(glob.glob(os.path.join(run_root, "**", "telemetry", "*.jsonl"), recursive=True)):
        group = os.path.relpath(os.path.dirname(os.path.dirname(path)), run_root)
        part = os.path.basename(path)[:-6]                       # e.g. train_train_judge_rubric, eval_quality_judge_holistic
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("status") == "cached":                    # cache hits cost nothing
                    continue
                a = agg[(group, part)]
                c = float(r.get("cost_usd") or 0.0)
                peak = is_peak(float(r.get("ts") or 0), spec)
                a["calls"] += int(r.get("attempts") or 1)
                for k in ("prompt_tokens", "cached_tokens", "completion_tokens"):
                    a[k] += int(r.get(k) or 0)
                a["usd_offpeak"] += c
                a["usd_billed"] += c * (mult if peak else 1.0)
                a["usd_at_peak"] += c * mult if peak else 0.0
                ts = r.get("ts")
                if ts:
                    a["first_ts"] = ts if a["first_ts"] is None else min(a["first_ts"], ts)
                    a["last_ts"] = ts if a["last_ts"] is None else max(a["last_ts"], ts)
    rows = []
    for (group, part), a in sorted(agg.items()):
        rows.append({"group": group, "part": part, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                     for k, v in a.items() if not k.endswith("_ts")},
                     "peak_share": round(a["usd_at_peak"] / a["usd_billed"], 3) if a["usd_billed"] else 0.0})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="API cost by run and judge, from judge telemetry")
    ap.add_argument("--condition", default="rubric")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    cfg = load_config(a.condition, overrides=a.set)
    rows = collect(project_path(cfg, cfg["project"]["run_root"]), peak_spec(cfg))
    if not rows:
        print("[warn] no judge telemetry found")
        return 0
    res = project_path(cfg, get_dotted(cfg, "project.results_dir", "runs/rl/results"))
    os.makedirs(res, exist_ok=True)
    with open(os.path.join(res, "api_cost.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'group':28s} {'part':40s} {'calls':>7s} {'off-peak $':>10s} {'billed $':>9s} {'peak':>5s}")
    for r in rows:
        print(f"{r['group']:28s} {r['part']:40s} {r['calls']:7d} {r['usd_offpeak']:10.3f} {r['usd_billed']:9.3f} "
              f"{r['peak_share']:5.0%}")
    tot_o, tot_b = sum(r["usd_offpeak"] for r in rows), sum(r["usd_billed"] for r in rows)
    print(f"{'TOTAL':69s} {sum(r['calls'] for r in rows):7d} {tot_o:10.3f} {tot_b:9.3f}")
    print(f"[ok] {os.path.join(res, 'api_cost.csv')} (judge telemetry only; R5 rubrics and phase-1 calls not included)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
