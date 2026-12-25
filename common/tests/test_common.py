import os
import tempfile
import unittest

from nlpr import io, llm, stats
from nlpr.ledger import Ledger
from nlpr.schemas import Criterion, RunRecord


class TestStats(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(stats.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]), 1.0)
        self.assertAlmostEqual(stats.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]), -1.0)
        # po=0.8, pe=0.5 -> 0.6
        a = [1] * 5 + [0] * 5
        b = [1, 1, 1, 1, 0, 0, 0, 0, 0, 1]
        self.assertAlmostEqual(stats.cohen_kappa(a, b), 0.6)

    def test_spearman_ties(self):
        self.assertAlmostEqual(stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(stats.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertTrue(-1 <= stats.spearman([1, 1, 2, 3], [1, 2, 2, 3]) <= 1)

    def test_pass_at_k(self):
        self.assertAlmostEqual(stats.pass_at_k(10, 0, 1), 0.0)
        self.assertAlmostEqual(stats.pass_at_k(10, 10, 5), 1.0)
        self.assertAlmostEqual(stats.pass_at_k(10, 3, 1), 0.3)
        self.assertAlmostEqual(stats.pass_at_k(4, 1, 2), 0.5)

    def test_bootstrap(self):
        p, lo, hi = stats.bootstrap_ci(lambda xs: sum(xs) / len(xs), [0, 1] * 50, n_boot=200)
        self.assertAlmostEqual(p, 0.5)
        self.assertTrue(lo <= 0.5 <= hi)


class TestIOAndLedger(unittest.TestCase):
    def test_roundtrip_and_strict(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.jsonl")
            io.write_jsonl(path, [Criterion(id="c1", prompt_id="p1", text="mentions X", ctype="presence")])
            back = io.read_jsonl(path, Criterion)
            self.assertEqual(back[0].ctype, "presence")
            with open(path, "a") as f:
                f.write('{"id": "c2", "prompt_id": "p1", "text": "t", "bogus": 1}\n')
            with self.assertRaises(ValueError):
                io.read_jsonl(path, Criterion)

    def test_ledger_matched(self):
        with tempfile.TemporaryDirectory() as d:
            led = Ledger(os.path.join(d, "ledger.jsonl"))
            led.append(RunRecord(run_id="a", project="B6", stage="grpo", condition="C4", gpu_hours=10))
            led.append(RunRecord(run_id="b", project="B6", stage="sft", condition="C2", gpu_hours=10.5))
            ok, vals = led.check_matched(["C4", "C2"])
            self.assertTrue(ok, vals)
            led.append(RunRecord(run_id="c", project="B6", stage="sft", condition="C2", gpu_hours=5))
            self.assertFalse(led.check_matched(["C4", "C2"])[0])


class TestLLM(unittest.TestCase):
    def test_extract_json(self):
        self.assertEqual(llm.extract_json('Sure:\n```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(llm.extract_json('x [ {"a": 1}, {"b": "}"} ] y'), [{"a": 1}, {"b": "}"}])
        with self.assertRaises(ValueError):
            llm.extract_json("no json here")

    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            inner = llm.MockBackend(lambda m, model: "hi " + model)
            c = llm.CachedBackend(inner, os.path.join(d, "cache.jsonl"))
            msgs = [{"role": "user", "content": "x"}]
            self.assertEqual(c.complete(msgs, model="m"), "hi m")
            self.assertEqual(c.complete(msgs, model="m"), "hi m")
            self.assertEqual((inner.calls, c.calls, c.hits), (1, 1, 1))
            c2 = llm.CachedBackend(inner, os.path.join(d, "cache.jsonl"))
            c2.complete(msgs, model="m")
            self.assertEqual(inner.calls, 1)


if __name__ == "__main__":
    unittest.main()
