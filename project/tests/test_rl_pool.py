"""R2: the committed phase-2 id lists are disjoint from the phase-1 candidates and from each other,
including near-duplicate "case clusters". Runs without the dataset (ids and hashes only)."""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEL = os.path.join(HERE, "selection", "legal")
sys.path.insert(0, SEL)
import rl_pool  # noqa: E402


class TestRLPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = rl_pool.read_ids("train")
        cls.holdout = rl_pool.read_ids("holdout")
        with open(os.path.join(SEL, "rl_pool_manifest.json"), encoding="utf-8") as f:
            cls.m = json.load(f)
        cls.cands = rl_pool.candidate_ids()

    def test_sizes(self):
        self.assertEqual(len(self.cands), 32)
        self.assertEqual(len(self.holdout), 60)
        self.assertEqual(sum(e["part"] == "H" for e in self.m["holdout"].values()), 20)
        self.assertEqual(sum(e["part"] == "H2" for e in self.m["holdout"].values()), 40)
        self.assertEqual(len(self.train), 216)
        self.assertEqual(len(set(self.train)), len(self.train))

    def test_disjoint(self):
        self.assertFalse(set(self.train) & self.cands)
        self.assertFalse(set(self.holdout) & self.cands)
        self.assertFalse(set(self.train) & set(self.holdout))
        self.assertFalse(set(self.train) & rl_pool.manual_duplicates())

    def test_case_clusters_disjoint(self):
        tr = {e["cluster"] for e in self.m["train"].values()}
        ho = {e["cluster"] for e in self.m["holdout"].values()}
        self.assertFalse(tr & ho)
        self.assertFalse(tr & set(self.m["candidate_clusters"]))
        self.assertFalse(ho & set(self.m["candidate_clusters"]))

    def test_manifest_matches_lists(self):
        self.assertEqual(list(self.m["train"]), self.train)
        self.assertEqual(list(self.m["holdout"]), self.holdout)
        for e in list(self.m["train"].values()) + list(self.m["holdout"].values()):
            self.assertNotIn("docs_heavy", e["flags"])
            self.assertLessEqual(e["len"], rl_pool.MAX_LEN)
            self.assertNotIn("question", e)            # no dataset text in git

    def test_holdout_mirrors_candidates(self):
        for i, e in self.m["holdout"].items():
            if e["part"] != "H":
                continue
            self.assertIn(e["topic"], rl_pool.HOLDOUT_QUOTA)
            self.assertFalse(set(e["flags"]) & rl_pool.EXCLUDED_FLAGS)
            self.assertNotIn(i, rl_pool.HOLDOUT_MANUAL_EXCLUDE)

    def test_h2_questions_are_alone_in_their_case(self):
        ho = [e["cluster"] for e in self.m["holdout"].values()]
        self.assertEqual(len(ho), len(set(ho)))                 # no two evaluation questions share a case


if __name__ == "__main__":
    unittest.main()
