"""R0: data contract, independence of the evaluation set, config resolution and the one-change invariant."""
import json
import os
import shutil
import tempfile
import unittest

os.environ["D8_RL_NO_LOCAL"] = "1"      # tests never read a machine's local.toml

from d8.reward import JudgeReward
from d8.rl import config as C
from d8.rl import train_grpo
from d8.rl.contract import (ContractError, RubricItem, Sample, check_independent, read_samples, to_trl_row,
                            write_samples)


def sample(i, src="auto", prompt=None):
    return Sample(id=f"lex-{i}", prompt=prompt or f"question {i}", rubric_source=src,
                  rubric=[RubricItem("does A", 5, "accuracy"), RubricItem("does not do B", -2, "safety")])


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if k == "_meta":
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


class TestContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_roundtrip(self):
        p = os.path.join(self.tmp, "t.jsonl")
        write_samples(p, [sample(1), sample(2)])
        back = read_samples(p)
        self.assertEqual([s.id for s in back], ["lex-1", "lex-2"])
        self.assertEqual(back[0].rubric[1].points, -2)

    def test_invalid(self):
        for bad in (RubricItem("x", 0), RubricItem("x", 11), RubricItem("", 3), RubricItem("x", True)):
            s = sample(1)
            s.rubric = [RubricItem("ok", 2), bad]
            with self.assertRaises(ContractError):
                s.validate()
        s = sample(1)
        s.rubric = [RubricItem("only bad", -3)]
        with self.assertRaises(ContractError):            # needs a positive item
            s.validate()
        with self.assertRaises(ContractError):
            sample(1, src="gpt").validate()
        p = os.path.join(self.tmp, "dup.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for s in (sample(1), sample(1)):
                f.write(json.dumps(s.to_json()) + "\n")
        with self.assertRaises(ContractError):
            read_samples(p)

    def test_independence(self):
        train = [sample(1, "auto"), sample(2, "auto")]
        check_independent(train, [sample(3, "hand")])
        with self.assertRaises(ContractError):
            check_independent(train, [sample(2, "hand")])                          # id overlap
        with self.assertRaises(ContractError):
            check_independent(train, [sample(9, "hand", prompt="question 1")])     # same text
        with self.assertRaises(ContractError):
            check_independent([sample(1, "lexrubric_expert")], [sample(3, "lexrubric_expert")])

    def test_trl_row(self):
        row = to_trl_row(sample(1), "sys")
        self.assertEqual([m["role"] for m in row["prompt"]], ["system", "user"])
        self.assertEqual(json.loads(row["rubric"])[0]["points"], 5)


class TestConfig(unittest.TestCase):
    def test_conditions_differ_only_in_declared_keys(self):
        a = C.load_config("holistic")
        b = C.load_config("rubric")
        fa, fb = flat(a), flat(b)
        diff = {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
        self.assertEqual(diff, set(a["_meta"]["varies"]))
        for prof in ("smoke", "smoke_real", "pilot", "small", "lora", "4b_lora", "vllm"):
            fa, fb = flat(C.load_config("holistic", profile=prof)), flat(C.load_config("rubric", profile=prof))
            self.assertEqual({k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}, {"reward.kind"}, prof)

    def test_d23_settings(self):
        cfg = C.load_config("rubric")
        g = cfg["grpo"]
        self.assertEqual(C.prompts_per_step(cfg), 8)
        self.assertEqual((g["num_generations"], g["max_completion_length"], g["temperature"]), (8, 1024, 1.0))
        self.assertEqual((g["learning_rate"], g["beta"], g["epsilon"], g["epsilon_high"]), (1e-6, 0.0, 0.2, 0.28))
        self.assertEqual((g["max_steps"], g["save_steps"]), (200, 25))
        self.assertEqual(cfg["policy"]["model"], "Qwen/Qwen3-1.7B")

    def test_profiles_seed_and_overrides(self):
        cfg = C.load_config("rubric", profile="smoke,small", seed=1,
                            overrides=["grpo.max_steps=5", "reward.max_concurrency=8"])
        self.assertEqual((cfg["grpo"]["max_steps"], cfg["reward"]["judge"]), (5, "fake"))
        self.assertEqual(cfg["policy"]["model"], "Qwen/Qwen3-0.6B")
        self.assertEqual(C.run_name(cfg), "smoke+small-rubric-s1")
        with self.assertRaises(ValueError):
            C.load_config("rubric", overrides=["grpo.num_generations=7"])
        with self.assertRaises(ValueError):
            C.load_config("nope")

    def test_build_reward(self):
        tmp = tempfile.mkdtemp()
        try:
            cfg = C.load_config("rubric", profile="smoke", overrides=[f'project.cache_dir="{tmp}/cache"'])
            rf = C.build_reward(cfg, tmp)
            self.assertIsInstance(rf, JudgeReward)
            self.assertEqual(rf.__name__, "rubric_fake")
            # the real judge: DeepSeek V4.1 Flash via the official API, thinking switched off per judge
            cfg = C.load_config("rubric", overrides=[f'project.cache_dir="{tmp}/cache"'])
            rf = C.build_reward(cfg, tmp)
            self.assertEqual(rf.model, "deepseek-flash")
            self.assertEqual(rf.backend.url, "https://api.deepseek.com/chat/completions")
            self.assertEqual(rf.backend.api_key_env, "DEEPSEEK_API_KEY")
            self.assertEqual(rf.backend.extra_body, {"thinking": {"type": "disabled"}})
            self.assertEqual(C.build_backend(cfg, "deepseek").extra_body, {})
            self.assertEqual((rf.price_in, rf.price_cached, rf.price_out), (0.15, 0.003, 0.6))
            # 2026-12-14: every role is Flash; M9 differs from M6 by verification strength (thinking on)
            j = cfg["judges"]
            self.assertEqual({j[k]["model"] for k in ("train_judge", "quality_judge", "rubric_writer")},
                             {"deepseek-flash"})
            self.assertEqual(j["quality_judge"]["extra_body"]["thinking"]["type"], "enabled")
            self.assertEqual(j["train_judge"]["extra_body"]["thinking"]["type"], "disabled")
            m9 = C.build_reward(cfg, tmp, judge="quality_judge", kind="holistic")
            self.assertNotEqual(m9.cache_key("p", "r", None), rf.__class__.cache_key(
                C.build_reward(cfg, tmp, judge="train_judge", kind="holistic"), "p", "r", None))
            self.assertEqual(m9.max_tokens, 16384)
        finally:
            shutil.rmtree(tmp)


class TestTrainDryRun(unittest.TestCase):
    def test_dry_run_and_kwarg_filter(self):
        tmp = tempfile.mkdtemp()
        try:
            tr, ev = os.path.join(tmp, "train.jsonl"), os.path.join(tmp, "eval.jsonl")
            write_samples(tr, [sample(i, "placeholder", prompt=f"劳动合同问题 {i}") for i in range(4)])
            write_samples(ev, [sample(9, "lexrubric_expert", prompt="借款问题")])
            for cond in ("rubric", "holistic"):
                rc = train_grpo.main(["--condition", cond, "--profile", "smoke", "--dry-run",
                                      "--set", f"data.train={tr}", "--set", f"data.eval={ev}",
                                      "--set", f"project.run_root={tmp}/runs", "--set", f"project.cache_dir={tmp}/c"])
                self.assertEqual(rc, 0)
            tel = os.path.join(tmp, "runs", "smoke-rubric-s0", "dry-run", "telemetry", "train_fake_rubric.jsonl")
            self.assertEqual(sum(1 for _ in open(tel, encoding="utf-8")), 4)
            # placeholder rubrics with a real judge are refused
            with self.assertRaises(Exception):
                train_grpo.main(["--condition", "rubric", "--dry-run", "--set", f"data.train={tr}",
                                 "--set", f"data.eval={ev}", "--set", f"project.run_root={tmp}/runs"])
        finally:
            shutil.rmtree(tmp)
        kw, skipped = train_grpo.split_grpo_kwargs({"beta": 0.0, "not_a_key": 1}, {"beta"})
        self.assertEqual((kw, skipped), ({"beta": 0.0}, {"not_a_key": 1}))
        self.assertEqual(train_grpo._parse_version("1.20.0"), (1, 20))
        self.assertLess(train_grpo._parse_version("0.19.1"), train_grpo.MIN_TRL)


if __name__ == "__main__":
    unittest.main()
