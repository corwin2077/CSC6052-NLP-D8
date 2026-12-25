"""D8 phase 2 (GRPO with rubric vs holistic rewards): one entry point, run from this directory.

    python3 rl.py data build --lexrubric ~/data/LexRubric/data/falvzixun.json     # R2: build data files
    python3 rl.py judge-check [--load 64] [--telemetry ...]                       # R4: real judges ready?
    python3 rl.py rubrics all                                                      # R5: auto rubrics -> train_auto.jsonl
    python3 rl.py train --condition rubric --profile smoke [--dry-run]             # R3 smoke / R6 runs
    python3 rl.py data check runs/rl/data/holdout_lexrubric.jsonl --eval
    python3 rl.py eval plan|sample|score|exploit|export|top --runs rubric-s0 holistic-s0   # R7
    python3 rl.py queue start|status|stop                                         # everything above, unattended
    python3 rl.py pack                                                             # text-free result zip for the Mac
    python3 rl.py cost                                                             # API spend by run and judge

See the README for the order of the commands.
"""
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
os.chdir(HERE)

COMMANDS = {"data": "d8.rl.data", "train": "d8.rl.train_grpo", "eval": "d8.rl.evaluate",
            "rubrics": "d8.rl.rubrics", "judge-check": "d8.rl.judge_check", "queue": "d8.rl.queue",
            "pack": "d8.rl.pack", "cost": "d8.rl.cost"}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        sys.exit(2)
    import importlib
    mod = importlib.import_module(COMMANDS[sys.argv[1]])
    sys.exit(mod.main(sys.argv[2:]))
