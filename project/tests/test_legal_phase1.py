import json
import os
import tempfile
import unittest

from d8 import legal_phase1 as L


def fake_candidates():
    ids = {s for s, _, _ in L.PLAN if s.startswith("LC")}
    return [{"cid": c, "lexrubric_id": 1000 + i, "question": f"题目{c}" * 10, "edits": []} for i, c in enumerate(sorted(ids))]


class TestLegalPhase1(unittest.TestCase):
    def test_plan_shape(self):
        qs = L.build_questions(fake_candidates())
        self.assertEqual([q["qid"] for q in qs], [f"L{i:02d}" for i in range(1, 26)])
        self.assertEqual(sum(q["type"] == "信息不足" for q in qs), 3)
        self.assertTrue(all(q["text"] for q in qs))
        self.assertEqual({q["source"] for q in qs if q["lexrubric_id"] is None}, {"V1", "V2", "V3"})

    def test_assign_ids_is_deterministic_and_complete(self):
        rows = [{"qid": f"L{q:02d}", "model_code": m} for q in range(1, 26) for m in ("M1", "M2", "M3", "M4")]
        a, b = L.assign_ids(rows), L.assign_ids(list(reversed(rows)))
        self.assertEqual(a, b)
        self.assertEqual([r["rid"] for r in a], [f"R{i:03d}" for i in range(1, 101)])
        self.assertEqual(len({(r["qid"], r["model_code"]) for r in a}), 100)
        self.assertNotEqual([r["qid"] for r in a[:8]], ["L01"] * 4 + ["L02"] * 4)   # actually shuffled

    def test_clean_strips_empty_think(self):
        self.assertEqual(L.clean("<think>\n\n</think>\n\n答案"), "答案")

    def test_contamination_report(self):
        rows = []
        for q in ("L01", "L02", "L03"):
            for m in ("M1", "M2"):
                suf = "原文后半段" + q
                cont = suf if (q, m) == ("L02", "M2") else "完全无关的续写"
                rows.append({"qid": q, "model_code": m, "continuation": cont, "suffix": suf, **L.C.score(cont, suf)})
        rep, md = L.contamination_report(rows, ["M1", "M2"])
        self.assertEqual({x["qid"]: x["verdict"] for x in rep["questions"]}, {"L01": "PASS", "L02": "FAIL", "L03": "PASS"})
        self.assertIn("| L02 |", md)


    def _c_rows(self, n=25, n_missing=2):
        return [{"题号": f"Q{i}", "题目": f"交通事故第{i}题：对方全责，我能要求哪些赔偿？" + "细节" * i, "主题": "交通",
                 "信息不足": "是" if i <= n_missing else "否"} for i in range(1, n + 1)]

    def test_expert_questions_normalised(self):
        qs, problems = L.questions_from_rows(self._c_rows())
        self.assertEqual(problems, [])
        self.assertEqual([q["qid"] for q in qs], [f"L{i:02d}" for i in range(1, 26)])
        self.assertEqual(sum(q["type"] == "信息不足" for q in qs), 2)
        self.assertEqual(qs[0]["source"], "Q1")
        self.assertTrue(all(q["lexrubric_id"] is None and q["author"] == "LAW-C" for q in qs))

    def test_expert_questions_problems(self):
        rows = self._c_rows(24, 1) + [dict(self._c_rows(24, 1)[-1])]     # 25 rows, one duplicate, one info-missing
        rows += [{"题目": "", "主题": "空行"}]                               # blank rows are ignored
        _, problems = L.questions_from_rows(rows)
        self.assertTrue(any("duplicate" in x for x in problems))
        self.assertTrue(any("information-missing" in x for x in problems))
        _, problems = L.questions_from_rows(self._c_rows(25, 0), min_info_missing=0)
        self.assertEqual(problems, [])
        _, problems = L.questions_from_rows(self._c_rows(20))
        self.assertTrue(any("expected 25" in x for x in problems))

    def test_from_file_csv_and_archive(self):
        import argparse, csv
        with tempfile.TemporaryDirectory() as d:
            old_out = L.OUT
            L.OUT = os.path.join(d, "legal", "phase1")
            try:
                src = os.path.join(d, "C.csv")
                with open(src, "w", encoding="utf-8-sig", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["题号", "题目", "主题", "信息不足"])
                    w.writeheader(); w.writerows(self._c_rows())
                ns = argparse.Namespace(from_file=src, expect=25, replace=False, lexrubric="", min_info_missing=2)
                self.assertEqual(L.cmd_questions(ns), 0)
                os.makedirs(L.p("gen")); open(L.p("gen", "M1.done.json"), "w").write("{}")   # an old run
                self.assertEqual(L.cmd_questions(ns), 1)                     # refuses without --replace
                ns.replace = True
                self.assertEqual(L.cmd_questions(ns), 0)
                self.assertFalse(os.path.exists(L.p("gen", "M1.done.json")))  # old answers moved aside
                self.assertEqual(len([x for x in os.listdir(os.path.dirname(L.OUT)) if ".superseded-" in x]), 1)
                self.assertTrue(L.read_jsonl(L.p("questions.jsonl"))[0]["source_file"].startswith("C.csv:"))
            finally:
                L.OUT = old_out

    def test_rubrics_and_judge_chain_with_fake_judge(self):
        import argparse
        with tempfile.TemporaryDirectory() as d:
            old_out, old_runs = L.OUT, os.environ.get("D8_RUNS")
            L.OUT = os.path.join(d, "legal", "phase1")
            os.environ["D8_RUNS"] = d                      # judge cache goes under the temp dir too
            try:
                qs = L.build_questions(fake_candidates())
                L.write_jsonl(L.p("questions.jsonl"), qs)
                resp = L.assign_ids([{"qid": q["qid"], "model_code": m, "model": m, "text": f"{m}回答：保存证据，注意时效。",
                                      "n_tokens": 5, "truncated": False} for q in qs for m in ("M1", "M2", "M3", "M4")])
                L.write_jsonl(L.p("responses.jsonl"), resp)
                L.write_jsonl(L.p("contrast_pairs.jsonl"),
                              [{"qid": q["qid"], "role": r, "text": "对比回答：保存证据。"} for q in qs for r in ("strong", "weak")])
                self.assertEqual(L.cmd_rubrics(argparse.Namespace(fake=True)), 0)
                rub = L.read_jsonl(L.p("auto_rubrics.jsonl"))
                self.assertEqual(len(rub), 25)
                self.assertTrue(all(6 <= len(r["rubric"]) <= 10 for r in rub))
                for setting in ("holistic", "auto"):
                    self.assertEqual(L.cmd_judge(argparse.Namespace(setting=setting, hand="", fake=True)), 0)
                    rows = L.read_jsonl(L.p(f"judge_{setting}.jsonl"))
                    self.assertEqual(len(rows), 100)
                    if setting == "auto":
                        by = {r["qid"]: len(r["rubric"]) for r in rub}
                        self.assertTrue(all(len(x["labels"]) == by[x["qid"]] for x in rows))
                    else:
                        self.assertTrue(all(1 <= x["score"] <= 10 for x in rows))
                self.assertEqual(L.cmd_judge(argparse.Namespace(setting="hand", hand="", fake=True)), 1)  # no hand file
                L.write_jsonl(L.p("hand_rubrics.jsonl"), [r for r in rub][:9])           # C finished 9 questions
                self.assertEqual(L.cmd_judge(argparse.Namespace(setting="hand", hand="", fake=True)), 1)
                self.assertEqual(L.cmd_judge(argparse.Namespace(setting="hand", hand="", fake=True, partial=True)), 0)
                self.assertEqual(len(L.read_jsonl(L.p("judge_hand.jsonl"))), 36)
            finally:
                L.OUT = old_out
                if old_runs is None:
                    os.environ.pop("D8_RUNS", None)
                else:
                    os.environ["D8_RUNS"] = old_runs


if __name__ == "__main__":
    unittest.main()
