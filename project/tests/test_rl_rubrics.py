"""R5 auto rubrics with the fake judge (no GPU, no API): strong -> write -> audit -> attach; validation rules;
R4 judge-check plumbing."""
import json
import os
import shutil
import tempfile
import unittest

os.environ["D8_RL_NO_LOCAL"] = "1"

from d8.rl import config as C
from d8.rl import judge_check, rubrics
from d8.rl.contract import RubricItem, Sample, read_samples, write_samples
from d8.rl.data import PLACEHOLDER_RUBRIC


class TestRubrics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.old = os.environ.get("D8_RUNS")
        os.environ["D8_RUNS"] = os.path.join(self.tmp, "runs")
        d = os.path.join(self.tmp, "runs", "rl", "data")
        write_samples(os.path.join(d, "train_placeholder.jsonl"),
                      [Sample(f"lex-{i}", f"公司拖欠工资{i}个月怎么办？", list(PLACEHOLDER_RUBRIC), "placeholder")
                       for i in range(1, 6)])
        write_samples(os.path.join(d, "holdout_lexrubric.jsonl"),
                      [Sample("lex-99", "借款不还怎么办？", [RubricItem("建议保存借条", 3), RubricItem("编造法条", -2)],
                              "lexrubric_expert")])
        os.makedirs(rubrics.rdir(), exist_ok=True)
        with open(os.path.join(rubrics.rdir(), "weak.jsonl"), "w", encoding="utf-8") as f:   # as `rubrics weak` writes
            for i in range(1, 6):
                f.write(json.dumps({"id": f"lex-{i}", "k": 0, "completion": "不清楚，建议咨询律师。"},
                                   ensure_ascii=False) + "\n")
        self.args = ["--set", "judges.strong_answerer.backend=fake", "--set", "judges.rubric_writer.backend=fake",
                     "--set", f"project.results_dir={self.tmp}/results", "--set", f"project.ledger={self.tmp}/ledger.jsonl"]

    def tearDown(self):
        if self.old is None:
            os.environ.pop("D8_RUNS", None)
        else:
            os.environ["D8_RUNS"] = self.old
        shutil.rmtree(self.tmp)

    def test_pipeline(self):
        for step in ("strong", "write", "audit", "attach"):
            self.assertEqual(rubrics.main([step] + self.args), 0, step)
        out = read_samples(os.path.join(self.tmp, "runs", "rl", "data", "train_auto.jsonl"))
        self.assertEqual(len(out), 5)
        self.assertTrue(all(s.rubric_source == "auto" and 6 <= len(s.rubric) <= 10 for s in out))
        audit = open(os.path.join(self.tmp, "results", "rubric_audit.md"), encoding="utf-8").read()
        self.assertNotIn("公司拖欠工资1个月怎么办", audit)                  # criteria only, no question text
        self.assertEqual(rubrics.main(["strong"] + self.args), 0)            # resumes: nothing left to do
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "ledger.jsonl")))

    def test_validation(self):
        cfg = C.load_config("rubric")
        good = {"items": [{"criterion": f"要点{i}", "points": p, "dimension": "accuracy"}
                          for i, p in enumerate([5, 4, 3, 2, 1, -3])]}
        self.assertEqual(len(rubrics.validate_rubric(good, cfg)), 6)
        for bad in (
            {"items": good["items"][:4]},                                                       # too few
            {"items": [dict(x, points=2.5) for x in good["items"]]},                            # non-integer
            {"items": [dict(x, points=abs(x["points"])) for x in good["items"]]},               # no negative item
            {"items": good["items"][:5] + [{"criterion": "像回答A那样引用法条", "points": 3, "dimension": "accuracy"}]},
            {"items": good["items"][:5] + [{"criterion": "x", "points": -1, "dimension": "style"}]},
        ):
            with self.assertRaises(ValueError):
                rubrics.validate_rubric(bad, cfg)

    def test_judge_check_with_fake(self):
        args = ["--set", "judges.train_judge.backend=fake", "--set", "judges.quality_judge.backend=fake",
                "--set", "judges.rubric_writer.backend=fake", "--load", "8",
                "--set", f"project.cache_dir={self.tmp}/cache"]
        self.assertEqual(judge_check.main(args), 0)


if __name__ == "__main__":
    unittest.main()
