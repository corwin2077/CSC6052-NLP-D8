"""D8 phase 1, legal line (questions -> 100 responses -> contamination -> private bundle). See d8/legal_phase1.py.

    python3 legal.py questions | generate --gpu 0 | finalize | rubrics | judge --setting holistic|auto|hand | pack | status
"""
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
os.chdir(HERE)

if __name__ == "__main__":
    from d8 import legal_phase1
    sys.exit(legal_phase1.main())
