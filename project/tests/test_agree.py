import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "selection", "legal"))

try:
    import openpyxl  # noqa: F401
    HAVE_XL = True
except ImportError:
    HAVE_XL = False


@unittest.skipUnless(HAVE_XL, "openpyxl not installed")
class TestAgree(unittest.TestCase):
    def test_simulated_pipeline(self):
        import agree as G
        with tempfile.TemporaryDirectory() as d:
            p1, rt = G.simulate(d)
            res = G.analyse(p1, rt, "legal", n_boot=200)
            rl = res["response_level"]
            self.assertEqual(rl["n_answers"], 100)
            self.assertTrue(rl["tests"]["H1 hand > holistic"]["supported"])      # simulated: hand rubric is best
            self.assertGreater(rl["rho"]["hand"]["rho_mean_vs_experts"], rl["rho"]["holistic"]["rho_mean_vs_experts"])
            self.assertEqual(res["expert_repeats"]["LAW-A"]["n"], 5)
            it = res["item_level"]["hand"]
            self.assertEqual(set(it["by_dimension"]) - {"all"}, {"准确", "完整", "情境意识", "表达", "遵从指令"})
            self.assertIn("H3 supported", it)
            self.assertNotIn("H3 supported", res["item_level"]["auto"])               # auto: descriptive only
            G.write_outputs(res, os.path.join(d, "res"))
            self.assertTrue(os.path.exists(os.path.join(d, "res", "fig2_legal.csv")))
            txt = open(os.path.join(d, "res", "agreement_legal.json"), encoding="utf-8").read()
            self.assertNotIn("simulated answer", txt)                                 # no text in results

    def test_holistic_only_return(self):
        import agree as G
        with tempfile.TemporaryDirectory() as d:
            p1, rt = G.simulate(d, hand_only_holistic=True)
            res = G.analyse(p1, rt, "legal", n_boot=100)
            self.assertIsNotNone(res["response_level"])
            self.assertEqual(res["item_level"], {})
            self.assertTrue(any("item labels" in m for m in res["missing"]))

    def test_stats(self):
        import agree as G
        self.assertAlmostEqual(G.kappa2([10, 0, 0, 10]), 1.0)
        self.assertAlmostEqual(G.kappa2([5, 5, 5, 5]), 0.0)
        self.assertEqual(G.holm({"a": 0.01, "b": 0.04}), {"a": 0.02, "b": 0.04})
        self.assertAlmostEqual(G.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)


if __name__ == "__main__":
    unittest.main()
