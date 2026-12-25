"""End-to-end dry run on the mock backend: every stage runs and the analysis produces all blocks."""
import csv
import json
import os
import shutil
import tempfile
import unittest

from d8 import agreement, annotation, stages
from d8.config import Config
from nlpr import io

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        src = open(os.path.join(HERE, "configs", "mock.toml")).read()
        src = src.replace('run_dir = "runs/mock"', f'run_dir = "{self.tmp}/run"')
        src = src.replace('results_dir = "runs/mock/results"', f'results_dir = "{self.tmp}/results"')
        src = src.replace('data_dir = "data/example"', f'data_dir = "{os.path.join(HERE, "data", "example")}"')
        os.makedirs(os.path.join(self.tmp, "configs"))
        self.cfg_path = os.path.join(self.tmp, "configs", "t.toml")
        open(self.cfg_path, "w").write(src)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _fill(self, cfg, expert, flip):
        path = os.path.join(cfg.run_dir, "annotation", f"{expert}.csv")
        rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        for i, r in enumerate(rows):
            if r["criterion"].startswith("HOLISTIC"):
                r["answer"] = str(3 + 3 * int("quality 2" in r["response"]) + int("quality 1" in r["response"]))
            else:
                good = "quality 0" not in r["response"]
                r["answer"] = "1" if (good ^ (flip and i % 7 == 0)) else "0"
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def test_end_to_end(self):
        cfg = Config(self.cfg_path)
        stages.generate(cfg)
        stages.import_hand_rubrics(cfg)
        stages.generate_auto_rubrics(cfg)
        stages.judge(cfg)
        stages.panel(cfg)
        paths = annotation.export(cfg)
        self.assertEqual(len(paths), 2)
        # model identity never leaks into expert sheets
        sheet = open(paths[0], encoding="utf-8-sig").read()
        self.assertNotIn(",m1,", sheet)
        self._fill(cfg, "expert_1", flip=False)
        self._fill(cfg, "expert_2", flip=True)
        _, cons = annotation.import_filled(cfg)
        self.assertIsNotNone(cons["expert_1"]["self_agreement"])
        res = agreement.run(cfg)
        self.assertEqual(res["n_responses"], 12)
        self.assertIn("expert_vs_expert (ceiling)", res["kappa"])
        self.assertIn("judge:small_open vs expert_consensus", res["kappa"])
        self.assertIn("gate_G2_panel_as_gold", res)
        self.assertTrue(os.path.exists(os.path.join(cfg.results_dir, "agreement.md")))
        led = io.read_jsonl(cfg.path("ledger.jsonl"))
        self.assertTrue(any(r["stage"] == "judge" and r["api_calls"] > 0 for r in led))


if __name__ == "__main__":
    unittest.main()
