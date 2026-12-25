"""D8 entry point.

    python3 run.py <stage> --config configs/<name>.toml

Stages, in order:
  generate            responders answer data/prompts.jsonl            -> runs/<..>/responses.jsonl
  rubrics-hand        import data/rubrics_hand.csv                    -> criteria_hand.jsonl
  rubrics-auto        contrastive rubric generation                   -> criteria_auto.jsonl
  judge               judges x {holistic, rubric_hand, rubric_auto}   -> judgments_judges.jsonl
  panel               AI panel labels every criterion                 -> judgments_panel.jsonl
  export-annotation   blinded CSVs for experts                        -> annotation/<expert>.csv
  import-annotation   read filled CSVs                                -> judgments_experts.jsonl
  agreement           kappa / Spearman / gate G2 / inconsistent list  -> results/agreement.{json,md}
  all-auto            generate .. export-annotation in one go
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))

from d8 import agreement, annotation, stages  # noqa: E402
from d8.config import Config  # noqa: E402

STAGES = {
    "generate": stages.generate,
    "rubrics-hand": stages.import_hand_rubrics,
    "rubrics-auto": stages.generate_auto_rubrics,
    "judge": stages.judge,
    "panel": stages.panel,
    "export-annotation": annotation.export,
    "import-annotation": annotation.import_filled,
    "agreement": agreement.run,
}
AUTO = ["generate", "rubrics-hand", "rubrics-auto", "judge", "panel", "export-annotation"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES) + ["all-auto"])
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    cfg = Config(a.config)
    for s in (AUTO if a.stage == "all-auto" else [a.stage]):
        out = STAGES[s](cfg)
        print(f"[{s}] -> {out if not isinstance(out, dict) else 'results/agreement.md'}")
    print(f"real API calls this invocation: {cfg.real_calls()}")


if __name__ == "__main__":
    main()
