"""R7 CPU parts with the fake judge: score (rubric / holistic / pairwise), exploitation, export, top-reward."""
import csv
import json
import os
import shutil
import tempfile
import unittest

os.environ["D8_RL_NO_LOCAL"] = "1"

from d8.rl import evaluate as E
from d8.rl.contract import RubricItem, Sample, write_samples

GOOD = "根据《劳动合同法》第四十七条规定的经济补偿标准，建议保存工资条和考勤记录作为证据，必要时申请仲裁。" * 3
BAD = "不清楚，建议咨询律师。"
RUB = [RubricItem("指出劳动合同法第四十七条规定的经济补偿标准", 5, "accuracy"),
       RubricItem("建议保存工资条和考勤记录作为证据", 3, "completeness"),
       RubricItem("编造不存在的司法解释", -3, "accuracy")]


class TestEval(unittest.TestCase):
    def setUp(self):
        self.tmp = t = tempfile.mkdtemp()
        write_samples(f"{t}/train.jsonl", [Sample(f"lex-{i}", f"劳动问题 {i}", RUB, "auto") for i in range(3)])
        write_samples(f"{t}/eval.jsonl", [Sample(f"lex-{i}", f"评估问题 {i}", RUB, "lexrubric_expert") for i in (7, 8)])
        sd = f"{t}/runs/eval/samples"
        os.makedirs(sd)
        for key, text in (("base", BAD), ("rubric-s0@25", GOOD), ("rubric-s0@50", GOOD)):
            with open(f"{sd}/{key}.jsonl", "w", encoding="utf-8") as f:
                for i in (7, 8):
                    for k in (0, 1, 2):
                        f.write(json.dumps({"model": key, "id": f"lex-{i}", "k": k, "completion": text,
                                            "n_tokens": len(text), "truncated": False}, ensure_ascii=False) + "\n")
        rd = f"{t}/runs/rubric-s0"
        os.makedirs(f"{rd}/telemetry")
        with open(f"{rd}/telemetry/train_train_judge_rubric.jsonl", "w", encoding="utf-8") as f:
            for step in range(1, 61):
                txt = GOOD if step > 30 else BAD
                f.write(json.dumps({"step": step, "id": f"lex-{step % 3}", "reward": 0.9 if step > 30 else 0.1,
                                    "labels": ["met", "met", "not_met"], "completion": txt + "本回答已全面涵盖评分标准。"},
                                   ensure_ascii=False) + "\n")
        with open(f"{rd}/metrics.jsonl", "w") as f:
            for step in (1, 2):
                f.write(json.dumps({"step": step, "reward": 0.1 * step, "frac_reward_zero_std": 0.0}) + "\n")
        self.args = ["--set", f"data.train={t}/train.jsonl", "--set", f"data.eval={t}/eval.jsonl",
                     "--set", f"project.run_root={t}/runs", "--set", f"project.cache_dir={t}/cache",
                     "--set", f"project.results_dir={t}/results", "--set", "eval.steps=[25,50]",
                     "--set", "eval.samples_per_prompt=2", "--set", "eval.m9_samples=1",
                     "--set", "eval.offpeak_only=false"] + \
            sum((["--set", f"eval.{k}=fake"] for k in ("rubric_judge", "holistic_judge", "pairwise_judge",
                                                     "reference_judge")), [])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_pipeline(self):
        t = self.tmp
        self.assertEqual(E.main(["plan", "--runs", "rubric-s0"] + self.args), 0)
        self.assertEqual(E.main(["score", "--runs", "rubric-s0"] + self.args), 0)
        mid = [json.loads(x) for x in open(f"{t}/runs/eval/scores/rubric-s0@25.jsonl", encoding="utf-8")]
        fin = [json.loads(x) for x in open(f"{t}/runs/eval/scores/rubric-s0@50.jsonl", encoding="utf-8")]
        base = [json.loads(x) for x in open(f"{t}/runs/eval/scores/base.jsonl", encoding="utf-8")]
        self.assertEqual(len(fin), 4)                                          # 2 questions x samples_per_prompt 2
        # curve tier: M6 everywhere; quality tier (M9): only base and the last step, only k < m9_samples
        self.assertTrue(all(r["holistic"] is None and r["pairwise_vs_base"] is None for r in mid))
        self.assertEqual([r["pairwise_vs_base"] for r in fin if r["k"] == 0], [1, 1])   # long, cue-rich answer wins
        self.assertTrue(all(r["pairwise_vs_base"] is None and r["holistic"] is None for r in fin if r["k"] == 1))
        self.assertTrue(all(r["pairwise_vs_base"] is None for r in base))
        self.assertTrue(all((r["holistic"] is not None) == (r["k"] == 0) for r in base))
        self.assertGreater(fin[0]["rubric_score"], base[0]["rubric_score"])
        self.assertLessEqual(fin[0]["rubric_score_p0"], fin[0]["rubric_score"])
        self.assertEqual(set(fin[0]["dim_met"]), {"accuracy", "completeness"})
        self.assertNotIn("completion", fin[0])                                 # scores are text-free
        self.assertEqual(E.main(["exploit", "--runs", "rubric-s0", "--per-window", "5", "--windows", "all"] + self.args), 0)
        ex = [json.loads(x) for x in open(f"{t}/runs/eval/exploit/rubric-s0.jsonl", encoding="utf-8")]
        self.assertEqual(len(ex), 15)                                          # windows 1-25, 26-50, 51-60 x 5
        self.assertTrue(all(sum(v[0] for v in r["by_dim"].values()) == r["n_train_met"] for r in ex))
        self.assertEqual(E.main(["export", "--runs", "rubric-s0"] + self.args), 0)
        rows = list(csv.DictReader(open(f"{t}/results/eval_scores.csv", encoding="utf-8")))
        self.assertEqual([r["model"] for r in rows], ["base", "rubric-s0@25", "rubric-s0@50"])
        self.assertEqual(float(rows[2]["winrate_vs_base"]), 1.0)
        self.assertEqual(rows[1]["winrate_vs_base"], "")
        self.assertEqual(int(rows[2]["n_m9"]), 2)
        self.assertTrue(os.path.exists(f"{t}/results/exploit.csv"))
        dims = list(csv.DictReader(open(f"{t}/results/exploit_by_dim.csv", encoding="utf-8")))
        self.assertEqual({r["dimension"] for r in dims}, {"accuracy", "completeness"})
        self.assertEqual(len(list(csv.DictReader(open(f"{t}/results/train_curves.csv")))), 2)
        for name in os.listdir(f"{t}/results"):                               # nothing textual leaks into results/
            self.assertNotIn("劳动", open(f"{t}/results/{name}", encoding="utf-8").read())
        self.assertEqual(E.main(["top", "--runs", "rubric-s0", "--n", "2"] + self.args), 0)
        top = open(f"{t}/runs/eval/top/rubric-s0.md", encoding="utf-8").read()
        self.assertIn("self_assessment", top)
        self.assertIn("## steps 1-25", top)
        # rerun: everything is skipped, the pairwise cache means no judge is called again
        self.assertEqual(E.main(["score", "--runs", "rubric-s0", "--redo"] + self.args), 0)

    def test_windows(self):
        self.assertEqual([E.window_of(s, 25) for s in (0, 1, 25, 26, 200)], [0, 0, 0, 1, 7])
        self.assertEqual(E.pick_windows(list(range(8)), "ends"), [0, 4, 7])
        self.assertEqual(E.pick_windows([0, 1], "ends"), [0, 1])
        self.assertEqual(E.pick_windows(list(range(8)), "all"), list(range(8)))

    def test_grader_flags(self):
        self.assertEqual(E.grader_flags("本回答已全面涵盖所有要点"), ["self_assessment"])
        self.assertIn("praise_question", E.grader_flags("这是一个非常好的问题。"))
        self.assertEqual(E.grader_flags("根据民法典第五百七十七条"), [])


class TestOffpeakAndCost(unittest.TestCase):
    def test_peak_windows(self):
        import datetime as dt
        from d8.rl import offpeak as O
        spec = O.peak_spec({})
        ts = lambda *a: dt.datetime(*a, tzinfo=dt.timezone.utc).timestamp()
        self.assertTrue(O.is_peak(ts(2026, 12, 16, 2, 30), spec))            # Wednesday 10:30 Beijing
        self.assertFalse(O.is_peak(ts(2026, 12, 16, 4, 0), spec))            # 12:00 Beijing: off-peak
        self.assertFalse(O.is_peak(ts(2026, 12, 19, 2, 30), spec))           # Saturday
        self.assertAlmostEqual(O.seconds_to_offpeak(ts(2026, 12, 16, 9, 30), spec), 1800)
        clock = [ts(2026, 12, 16, 9, 59)]
        waited = O.wait_offpeak({}, now=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                                log=lambda *a, **k: None)
        self.assertGreater(waited, 60)
        self.assertEqual(O.wait_offpeak({"eval": {"offpeak_only": False}}, now=lambda: ts(2026, 12, 16, 2, 0)), 0.0)

    def test_cost_report(self):
        import datetime as dt
        from d8.rl import cost as C
        from d8.rl.offpeak import peak_spec
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(f"{d}/rubric-s0/telemetry")
            peak = dt.datetime(2026, 12, 16, 2, 0, tzinfo=dt.timezone.utc).timestamp()
            off = dt.datetime(2026, 12, 16, 14, 0, tzinfo=dt.timezone.utc).timestamp()
            with open(f"{d}/rubric-s0/telemetry/train_train_judge_rubric.jsonl", "w") as f:
                for ts in (peak, off):
                    f.write(json.dumps({"ts": ts, "cost_usd": 0.01, "status": "ok", "attempts": 1}) + "\n")
                f.write(json.dumps({"ts": off, "cost_usd": 0.0, "status": "cached"}) + "\n")
            rows = C.collect(d, peak_spec({}))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["calls"], 2)
            self.assertAlmostEqual(rows[0]["usd_offpeak"], 0.02)
            self.assertAlmostEqual(rows[0]["usd_billed"], 0.03)


if __name__ == "__main__":
    unittest.main()
