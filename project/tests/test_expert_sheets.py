import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("expert_sheets", os.path.join(HERE, "selection", "legal", "expert_sheets.py"))
ES = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ES)

try:
    import openpyxl  # noqa: F401
    HAVE_XL = True
except ImportError:
    HAVE_XL = False

MED_IDS = [f"Q{i:02d}" for i in range(2, 29) if i not in (10, 17)]


def _resp(qids):
    out, n = [], 0
    for q in qids:
        for m in ("M1", "M2", "M3", "M4"):
            n += 1
            out.append({"rid": f"R{n:03d}", "qid": q, "model_code": m, "model": f"Qwen/secret-{m}",
                        "text": f"answer {q} no.{n}"})
    return out


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = fn(*a, **k)
    return rc, buf.getvalue()


class TestExpertSheets(unittest.TestCase):
    def test_auto40_balanced(self):
        for qids in ([f"L{q:02d}" for q in range(1, 26)], MED_IDS):
            resp = _resp(qids)
            pick = ES.sample_auto40(resp)
            by = {r["rid"]: r for r in resp}
            self.assertEqual(len(set(pick)), 40)
            self.assertEqual({by[x]["qid"] for x in pick}, set(qids))
            for m in ("M1", "M2", "M3", "M4"):
                self.assertEqual(sum(by[x]["model_code"] == m for x in pick), 10)
            self.assertEqual(pick, ES.sample_auto40(resp))

    @unittest.skipUnless(HAVE_XL, "openpyxl not installed")
    def test_hand_import_repairs_and_hand_only_sheet(self):
        from openpyxl import Workbook, load_workbook
        qids = [f"L{q:02d}" for q in range(1, 26)]
        with tempfile.TemporaryDirectory() as d:
            wb = Workbook(); ws = wb.active; ws.title = "细则"
            ws.append(["题号", "条目号", "条目内容", "分值", "维度", "备注"])
            for q in qids:
                ws.append(["L02" if q == "L03" else q, None, f"题目：text {q}"])        # mistyped header id
                for k, dim in enumerate(["准确", "完整", "情景意识"] * 2, 1):
                    row = [q, k, f"{q} item {k}", {"准确": 5, "完整": 4}.get(dim, 3), dim]
                    if (q, k) == ("L07", 6):
                        row[3:] = [None, "3情景意识"]
                    if (q, k) == ("L06", 6):
                        row[3:] = [None, None]
                    ws.append(row)
                ws.append([q, 7, None, 5, "准确"])                                      # prefilled, no text
            x, out = os.path.join(d, "c.xlsx"), os.path.join(d, "hand_rubrics.jsonl")
            wb.save(x)
            self.assertEqual(_quiet(ES.hand_import, x, out)[0], 2)                      # L06 item 6 is reported
            self.assertEqual(_quiet(ES.hand_import, x, out, fill=["L06:6:4:完整"])[0], 0)
            rub = {r["qid"]: r for r in ES.read_jsonl(out)}
            self.assertEqual(rub["L03"]["question"], "text L03")
            self.assertEqual(rub["L07"]["rubric"][5]["points"], 3)
            self.assertEqual(rub["L07"]["rubric"][5]["dimension"], "context_awareness")
            self.assertTrue(rub["L06"]["rubric"][5]["filled_by_us"])
            self.assertEqual(sum("filled_by_us" in i for r in rub.values() for i in r["rubric"]), 1)
            _write(os.path.join(d, "questions.jsonl"), [{"qid": q, "text": "text " + q} for q in qids])
            _write(os.path.join(d, "responses.jsonl"), _resp(qids))
            rc, log = _quiet(ES.make, d, d, "legal", "hand", "question")                # works without auto rubrics
            self.assertEqual(rc, 0, log)
            wb = load_workbook(os.path.join(d, "D8_法律_逐条表_律师A_v3.xlsx"))
            self.assertEqual(wb.sheetnames, ["说明", "③细则甲"])
            rows = list(wb["③细则甲"].iter_rows(min_row=2, values_only=True))
            self.assertEqual(sum(r[2] is not None for r in rows), 600)
            self.assertEqual(sum(str(r[3]).startswith("题目：") for r in rows), 25)
            self.assertEqual([r[1] for r in rows], sorted(r[1] for r in rows))

    @unittest.skipUnless(HAVE_XL, "openpyxl not installed")
    def test_hand_import_reports_problems(self):
        from openpyxl import Workbook
        with tempfile.TemporaryDirectory() as d:
            wb = Workbook()
            ws = wb.active
            ws.title = "细则"
            ws.append(["题号", "条目号", "条目内容", "分值", "维度"])
            ws.append(["L00", 1, "example", 5, "准确"])
            for k in range(1, 7):
                ws.append(["L01", k, f"item {k}", 3 if k > 1 else 7, "准确" if k < 3 else "风格"])
            p = os.path.join(d, "C.xlsx")
            wb.save(p)
            rc, out = _quiet(ES.hand_import, p, os.path.join(d, "h.jsonl"), "legal")
            self.assertEqual(rc, 2)
            self.assertIn("分值 7 不在 ±1–5", out)
            self.assertIn("维度「风格」不是五选一", out)
            self.assertIn("L02：没有细则", out)


if __name__ == "__main__":
    unittest.main()
