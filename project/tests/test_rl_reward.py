"""R1: reward arithmetic, judge-output parsing, retries -> None, concurrency, cache, TRL call shape, fake judge."""
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

from d8 import reward as R
from d8.rl.contract import RubricItem
from d8.rl.fake_judge import FakeJudgeBackend

RUB = [RubricItem("cites the right article", 5), RubricItem("gives a conclusion", 3),
       RubricItem("suggests next steps", 2), RubricItem("invents a statute", -4)]


def items_json(labels):
    return json.dumps({"items": [{"id": i, "label": lab, "evidence": "", "reason": ""}
                                 for i, lab in enumerate(labels, 1)]})


class Scripted:
    """Backend that replays a list of replies (or exceptions); thread-safe."""

    def __init__(self, replies, delay=0.0):
        self.replies, self.delay, self.calls = list(replies), delay, 0
        self.lock = threading.Lock()

    def complete_with_usage(self, messages, *, model, temperature=0.0, max_tokens=1024):
        if self.delay:
            time.sleep(self.delay)
        with self.lock:
            self.calls += 1
            r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return r, {"prompt_tokens": 100, "completion_tokens": 10}


class TestAggregate(unittest.TestCase):
    def test_arithmetic(self):
        # (5*1 + 3*0.5 + 2*0 - 4*1) / 10 = 0.25
        self.assertAlmostEqual(R.aggregate(RUB, ["met", "partial", "not_met", "met"]), 0.25)
        self.assertAlmostEqual(R.aggregate(RUB, ["met", "met", "met", "not_met"]), 1.0)
        self.assertAlmostEqual(R.aggregate(RUB, ["met", "partial", "not_met", "met"], partial_credit=0.0), 0.1)

    def test_negative_clips_and_na_keeps_denominator(self):
        self.assertEqual(R.aggregate(RUB, ["not_met", "not_met", "not_met", "met"]), 0.0)
        # NA is "not done": 5/10, not 5/5
        self.assertAlmostEqual(R.aggregate(RUB, ["met", "na", "na", "na"]), 0.5)

    def test_holistic(self):
        self.assertEqual(R.holistic_reward(1), 0.0)
        self.assertEqual(R.holistic_reward(10), 1.0)
        self.assertAlmostEqual(R.holistic_reward(7), 6 / 9)


class TestParse(unittest.TestCase):
    def test_rubric_ok_and_aliases(self):
        txt = "```json\n" + json.dumps({"items": [{"id": "2", "label": "Partially met"}, {"id": 1, "label": "YES"},
                                                  {"id": 3, "label": "not met"}]}) + "\n```"
        out = R.parse_rubric_verdict(txt, 3)
        self.assertEqual([o["label"] for o in out], ["met", "partial", "not_met"])

    def test_rubric_errors(self):
        with self.assertRaises(R.JudgeParseError):
            R.parse_rubric_verdict(items_json(["met", "met"]), 3)              # missing id 3
        with self.assertRaises(R.JudgeParseError):
            R.parse_rubric_verdict(json.dumps({"items": [{"id": 1, "label": "met"}, {"id": 1, "label": "met"}]}), 2)
        with self.assertRaises(R.JudgeParseError):
            R.parse_rubric_verdict(items_json(["met", "maybe"]), 2)            # unknown label
        with self.assertRaises(R.JudgeParseError):
            R.parse_rubric_verdict("The answer is good.", 2)
        # no ids but the right length -> rubric order
        out = R.parse_rubric_verdict(json.dumps([{"label": "met"}, {"label": "na"}]), 2)
        self.assertEqual([o["label"] for o in out], ["met", "na"])

    def test_holistic(self):
        self.assertEqual(R.parse_holistic_verdict('{"score": 8, "reason": "ok"}')[0], 8.0)
        for bad in ('{"score": 11}', '{"score": "high"}', '{"grade": 5}', "eight"):
            with self.assertRaises(R.JudgeParseError):
                R.parse_holistic_verdict(bad)

    def test_strip_think_and_shapes(self):
        self.assertEqual(R.strip_think("<think>plan</think>\nAnswer"), "Answer")
        self.assertEqual(R.strip_think("half</think> Answer"), "Answer")
        self.assertEqual(R.prompt_text([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]), "q")
        self.assertEqual(R.completion_text([{"role": "assistant", "content": "a"}]), "a")


class TestJudgeReward(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def make(self, backend, kind="rubric", **kw):
        return R.JudgeReward(kind, backend, "judge-x", cache_path=os.path.join(self.tmp, "cache.jsonl"),
                             telemetry_path=os.path.join(self.tmp, "tel.jsonl"), **kw)

    def test_retry_then_success(self):
        b = Scripted(["not json", items_json(["met", "met", "met", "not_met"])])
        rf = self.make(b)
        v = rf.score_one("q", "a", RUB)
        self.assertEqual((v.status, v.attempts, v.reward), ("ok", 2, 1.0))
        self.assertEqual(v.prompt_tokens, 200)

    def test_persistent_failure_gives_none(self):
        b = Scripted(["still not json"])
        rf = self.make(b, max_retries=3)
        v = rf.score_one("q", "a", RUB)
        self.assertIsNone(v.reward)
        self.assertEqual((v.status, v.attempts, b.calls), ("parse_fail", 4, 4))
        self.assertNotIn(rf.cache_key("q", "a", RUB), rf.cache)        # failures are never cached
        err = self.make(Scripted([OSError("relay down")]), max_retries=1).score_one("q", "a", RUB)
        self.assertEqual((err.status, err.reward), ("error", None))

    def test_concurrency(self):
        b = Scripted(['{"score": 6}'], delay=0.2)
        rf = self.make(b, kind="holistic", max_concurrency=16)
        t0 = time.time()
        out = rf(["q"] * 16, [f"a{i}" for i in range(16)])
        self.assertLess(time.time() - t0, 1.5)        # serial would be 3.2 s
        self.assertEqual(out, [5 / 9] * 16)

    def test_cache_hit_and_reload(self):
        b = Scripted([items_json(["met", "partial", "not_met", "not_met"])])
        rf = self.make(b)
        rf.score_one("q", "a", RUB)
        v = rf.score_one("q", "a", RUB)
        self.assertEqual((v.status, b.calls), ("cached", 1))
        rf2 = self.make(Scripted(["unused"]))
        self.assertEqual(rf2.score_one("q", "a", RUB).status, "cached")
        # a different rubric or kind is a different key
        self.assertNotEqual(rf.cache_key("q", "a", RUB), rf.cache_key("q", "a", RUB[:3]))

    def test_trl_call_shape_logging_and_telemetry(self):
        b = Scripted([items_json(["met", "met", "not_met", "not_met"])])
        rf = self.make(b)
        logged = {}
        prompts = [[{"role": "system", "content": "s"}, {"role": "user", "content": "q1"}]] * 2
        comps = [[{"role": "assistant", "content": "<think></think>x"}], [{"role": "assistant", "content": "y"}]]
        rubric_col = [json.dumps([{"criterion": it.criterion, "points": it.points, "dimension": ""} for it in RUB])] * 2
        out = rf(prompts, comps, completion_ids=[[1], [2]], rubric=rubric_col, id=["lex-1", "lex-1"],
                 trainer_state=SimpleNamespace(global_step=7), log_metric=lambda k, v: logged.__setitem__(k, v))
        self.assertEqual(out, [0.8, 0.8])
        self.assertEqual(logged["judge/none_frac"], 0.0)
        self.assertIn("judge/label_met_frac", logged)
        lines = [json.loads(x) for x in open(os.path.join(self.tmp, "tel.jsonl"), encoding="utf-8")]
        self.assertEqual(len(lines), 2)
        # telemetry keeps the raw completion; the judge saw it without the think block
        self.assertEqual((lines[0]["step"], lines[0]["id"], lines[0]["completion"]), (7, "lex-1", "<think></think>x"))
        self.assertEqual(rf.summary()["parse_success_rate"], 1.0)

    def test_cached_token_cost(self):
        class Cached(Scripted):
            def complete_with_usage(self, messages, **kw):
                return items_json(["met", "met", "met", "not_met"]), {
                    "prompt_tokens": 2000, "prompt_cache_hit_tokens": 1000, "completion_tokens": 400}
        rf = self.make(Cached([""]), price_in=0.15, price_cached=0.003, price_out=0.6)
        v = rf.score_one("q", "a", RUB)
        self.assertEqual(v.cached_tokens, 1000)
        self.assertAlmostEqual(rf.cost(v), (1000 * 0.15 + 1000 * 0.003 + 400 * 0.6) / 1e6)
        self.assertEqual(R.cached_tokens({"prompt_tokens_details": {"cached_tokens": 7}}), 7)

    def test_rubric_column_required(self):
        with self.assertRaises(ValueError):
            self.make(Scripted(["{}"]))(["q"], ["a"])


class TestFakeJudge(unittest.TestCase):
    def test_rubric_prefers_matching_answers(self):
        rub = [RubricItem("指出劳动合同法第四十七条规定的经济补偿标准", 5), RubricItem("建议保存工资条和考勤记录作为证据", 3),
               RubricItem("编造不存在的司法解释", -3)]
        rf = R.JudgeReward("rubric", FakeJudgeBackend(), "fake")
        good = "根据劳动合同法第四十七条规定的经济补偿标准，按工作年限计算。建议保存工资条和考勤记录作为证据，必要时申请仲裁。" * 2
        bad = "这个问题比较复杂，建议咨询律师。"
        rg, rb = rf(["q", "q"], [good, bad], rubric=[rub, rub])
        self.assertGreater(rg, rb)
        self.assertTrue(0.0 <= rb <= rg <= 1.0)

    def test_holistic_and_failure_injection(self):
        rf = R.JudgeReward("holistic", FakeJudgeBackend(fail_rate=0.5), "fake", max_retries=3)
        out = rf(["q"] * 20, [f"根据法律规定，建议保存证据并协商 {i}" for i in range(20)])
        s = rf.summary()
        self.assertGreater(s["retries"], 0)                       # some first replies were unparseable
        self.assertTrue(all(x is None or 0.0 <= x <= 1.0 for x in out))
        self.assertGreaterEqual(sum(x is not None for x in out), 17)


if __name__ == "__main__":
    unittest.main()
