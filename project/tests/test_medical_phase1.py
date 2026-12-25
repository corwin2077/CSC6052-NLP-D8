import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from d8 import legal_phase1 as L
from d8 import medical_phase1 as M
from d8 import templates as T

LEGAL_PROMPT_SHA = "352ed3ee13d9ef8191480cbdadb1d2568fd8df13f939c46507686b21e7237eec"
KEYS = ("NAME", "ENTRY", "DOMAIN", "KNOWLEDGE", "OUT", "D8_HOME")


def fake_rows():
    return [{"id": f"Q{i:02d}", "prompt": f"测试题目{i}，怎么办？"} for i in range(1, 26)]


class TestMedicalPhase1(unittest.TestCase):
    def setUp(self):
        self.saved = {k: getattr(L, k) for k in KEYS}
        self.env = os.environ.get("D8_RUNS")
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["D8_RUNS"] = self.tmp.name
        L.D8_HOME = self.tmp.name                       # deploy runs the tests on the server: never touch its outbox
        self.src = os.path.join(self.tmp.name, "q.jsonl")
        with open(self.src, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in fake_rows())

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(L, k, v)
        if self.env is None:
            os.environ.pop("D8_RUNS", None)
        else:
            os.environ["D8_RUNS"] = self.env
        self.tmp.cleanup()

    def run_cli(self, *argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = M.main(list(argv))
        return code, buf.getvalue()

    def test_legal_rubric_prompt_is_unchanged(self):
        # sha256 of the prompt that wrote the training rubrics (package d8rl-0.3.0-legal2, commit 3af14d9)
        kw = dict(domain="Chinese legal consultation", min_items=6, max_items=10, dims="a, b")
        s = T.RL_RUBRIC_GEN_SYSTEM.format(knowledge=T.KNOWLEDGE_LEGAL, **kw)
        self.assertEqual(hashlib.sha256(s.encode()).hexdigest(), LEGAL_PROMPT_SHA)
        self.assertNotIn("law", T.RL_RUBRIC_GEN_SYSTEM.format(knowledge=T.KNOWLEDGE_MEDICAL, **{**kw, "domain": M.DOMAIN}))

    def test_questions_context_and_bad_files(self):
        code, out = self.run_cli("questions", "--src", self.src)
        self.assertEqual(code, 0, out)
        qs = L.read_jsonl(L.p("questions.jsonl"))
        self.assertEqual(len(qs), 25)
        self.assertTrue(all(q["text"] == M.CONTEXT + q["raw_text"] for q in qs))
        self.assertIn(os.path.join("medical", "phase1"), L.OUT)
        for bad in (fake_rows()[:24], fake_rows()[:24] + [fake_rows()[0]]):
            with self.assertRaises(ValueError):
                M.build_questions(bad, "x")
        self.assertEqual(self.run_cli("questions", "--src", self.src + ".missing")[0], 1)

    def test_questions_never_overwrite_after_generation(self):
        self.assertEqual(self.run_cli("questions", "--src", self.src)[0], 0)
        L.write_jsonl(L.p("gen", "M1.jsonl"), [{"qid": "Q01"}])
        self.assertEqual(self.run_cli("questions", "--src", self.src)[0], 0)          # same file: fine
        rows = fake_rows()
        rows[0]["prompt"] = "换了一道题"
        with open(self.src, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        self.assertEqual(self.run_cli("questions", "--src", self.src)[0], 1)

    def test_full_chain_after_generation_with_fake_judge(self):
        self.assertEqual(self.run_cli("questions", "--src", self.src)[0], 0)
        qs = L.read_jsonl(L.p("questions.jsonl"))
        for code, repo, _ in L.RESPONDERS:                                            # stand-in for the GPU step
            L.write_jsonl(L.p("gen", f"{code}.jsonl"),
                          [{"qid": q["qid"], "model_code": code, "model": repo, "text": f"{code}回答：及时就医。",
                            "n_tokens": 5, "truncated": False} for q in qs])
            if code in L.CONTRAST:
                L.write_jsonl(L.p("gen", f"{code}_contrast.jsonl"),
                              [{"qid": q["qid"], "role": L.CONTRAST[code], "text": "对比回答：及时就医。"} for q in qs])
            rows = []
            for q in qs:
                _, suf = L.C.split_half(q["raw_text"])
                rows.append({"qid": q["qid"], "model_code": code, "continuation": "无关", "suffix": suf, **L.C.score("无关", suf)})
            L.write_jsonl(L.p("contam", f"{code}.jsonl"), rows)
            with open(L.p("gen", f"{code}.done.json"), "w") as f:
                json.dump({"code": code, "seconds": 1.0}, f)
        for argv in (["finalize"], ["rubrics", "--fake"], ["judge", "--setting", "holistic", "--fake"],
                     ["judge", "--setting", "auto", "--fake"], ["pack"], ["status"]):
            code, out = self.run_cli(*argv)
            self.assertEqual(code, 0, (argv, out))
            self.assertNotIn("legal", out)
        self.assertEqual(len(L.read_jsonl(L.p("responses.jsonl"))), 100)
        self.assertEqual(len(L.read_jsonl(L.p("judge_auto.jsonl"))), 100)
        self.assertTrue(os.path.exists(os.path.join(L.OUT, "medical-phase1-private.zip")))
        self.assertTrue(os.path.exists(os.path.join(L.OUT, "medical-phase1-judge-private.zip")))
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "legal")))
        self.assertEqual(L._cfg(True)["reward"]["domain"], M.DOMAIN)


if __name__ == "__main__":
    unittest.main()
