"""D8 phase 1, medical line (25 obstetrics questions -> 100 responses -> auto rubrics -> judge). See d8/medical_phase1.py.

    python3 medical.py questions --src FILE | generate --gpu 0 | finalize | rubrics | judge --setting holistic|auto|hand | pack | status
"""
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
os.chdir(HERE)

if __name__ == "__main__":
    from d8 import medical_phase1
    sys.exit(medical_phase1.main())
