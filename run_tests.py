"""Run every unit test (standard library unittest; no GPU, no API key):  python3 run_tests.py"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = ["common", "project"]
for p in PARTS:
    sys.path.insert(0, os.path.join(HERE, p))

if __name__ == "__main__":
    suite, loader = unittest.TestSuite(), unittest.TestLoader()
    for p in PARTS:
        t = os.path.join(HERE, p, "tests")
        suite.addTests(loader.discover(t, top_level_dir=t))
    sys.exit(0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1)
