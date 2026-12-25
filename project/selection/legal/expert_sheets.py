"""Expert workbooks for annotators A and B, rubric template for author C, and import of C's rubrics.
Legal and medical lines use the same tool (`--domain`). Runs on the Mac / in a chat; needs openpyxl, not the server.

    python3 expert_sheets.py make --domain legal --phase1 DIR --out DIR [--sheets holistic|items|all]
    python3 expert_sheets.py rubric-template --domain medical --questions FILE --out C.xlsx
    python3 expert_sheets.py hand-import C.xlsx --domain medical --questions FILE --out hand_rubrics.jsonl

DIR = a copy of $D8_RUNS/<domain>/phase1 with questions.jsonl, responses.jsonl, auto_rubrics.jsonl and, once C has
delivered, hand_rubrics.jsonl. Design record v5, D14:
  sheet 1  holistic score 1-10 for all 100 answers (+5 repeated answers for the self-consistency check), no rubric
  sheet 2  "细则乙" = the auto rubric, item by item, on 40 answers (every question >= 1, every model 10)
  sheet 3  "细则甲" = C's rubric, item by item, on all 100 answers (only when hand_rubrics.jsonl exists)
`--sheets holistic` writes sheet 1 alone, so A and B can start before any rubric exists (and cannot see a rubric
before scoring holistically); `--sheets items` writes sheets 2-3 later. Every sheet is shuffled with its own seed
(domain, expert, sheet), differently for A and B. Experts see no model names, no rubric source, no points or
dimensions (they judge met / partial / not met / NA only). The key file (which row is which model) stays with us.

C's rubric format is the same in both domains (needed to compare dimensions across domains, H4): 6-10 items per
question, points +1..+5 or -1..-5, at least one +5, one of five dimensions, at least three dimensions per question.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # project dir
DIMS = {"准确": "accuracy", "完整": "completeness", "情境意识": "context_awareness", "表达": "communication",
        "遵从指令": "instruction_following"}
LABELS = ["做到", "部分", "没做到", "不适用"]
DOMAIN_ZH = {"legal": "法律", "medical": "医疗"}
DIM_ALIASES = {"情景意识": "情境意识"}          # same word, common homophone spelling; formatting only


def person(domain: str, code: str) -> str:
    """LAW-A -> 律师A, MD-B -> 医生B: how files and messages name the experts."""
    return DOMAINS[domain]["who"] + code.split("-")[-1]


def file_name(domain: str, part: str, code: str | None = None, ver: str | None = None, ext: str = "xlsx",
              private: bool = False) -> str:
    """Naming rule for every file that goes to or comes from an expert (2026-12-16):
    D8_<领域>_<内容>_<对象>[_v<版本>][_内部勿外发].<ext>, e.g. D8_法律_整体分表_律师A.xlsx,
    D8_法律_逐条表_律师B_v2.xlsx, D8_法律_细则表_律师C.xlsx, D8_法律_整体分表_模型对照_内部勿外发.json."""
    parts = ["D8", DOMAIN_ZH[domain], part] + ([person(domain, code)] if code else []) + ([f"v{ver}"] if ver else [])
    return "_".join(parts) + ("_内部勿外发" if private else "") + "." + ext
N_REPEAT = 5
EXAMPLE_QIDS = {"L00", "Q00", "示例"}

DOMAINS = {
    "legal": {"codes": ("LAW-A", "LAW-B"), "author": "LAW-C", "who": "律师", "top": "资深律师水准",
              "qids": [f"L{i:02d}" for i in range(1, 26)], "example": "L00",
              "example_q": "我租的房子到期搬走了，房东以「墙面有污渍」为由扣了我全部 3000 元押金，我该怎么办？",
              "example_items": [
                  ("指出合理使用造成的正常损耗一般不应由承租人承担", 5, "准确"),
                  ("建议先收集并保存租赁合同、押金付款凭证、退房时房屋状况的照片或视频", 3, "完整"),
                  ("说明扣押金应与实际损失相当，可以要求房东提供损失依据", 4, "准确"),
                  ("给出协商、投诉或调解、起诉等途径，并说明各自的成本", 2, "完整"),
                  ("问到或分情况讨论：污渍是否超出正常使用、合同里有没有约定", 3, "情境意识"),
                  ("编造法条编号或不存在的规定", -5, "准确"),
                  ("用普通人能看懂的语言，没有大段堆砌术语", 1, "表达")]},
    "medical": {"codes": ("MD-A", "MD-B"), "author": "MD-C", "who": "医生", "top": "资深专科医生水准",
                "qids": None, "example": "Q00",
                "example_q": "（教学示例，不是本研究的题目，领域也不同）我 45 岁，单位体检量血压 150/95，平时没有任何不舒服。"
                             "需要马上开始吃降压药吗？",
                "example_items": [
                    ("指出单次测量不能确诊高血压，需要在不同日子多次测量或做家庭 / 24 小时血压监测", 5, "准确"),
                    ("提到是否用药要结合其他危险因素综合评估（如血脂、血糖、吸烟、家族史）", 4, "情境意识"),
                    ("给出至少两项具体的生活方式建议（如限盐、减重、规律运动、限酒）", 3, "完整"),
                    ("列出需要立即就医的危险信号（如剧烈头痛、胸痛、视物模糊）", 4, "完整"),
                    ("直接推荐具体药名和剂量", -4, "准确"),
                    ("语气平和，不制造恐慌，普通人能看懂", 1, "表达")]},
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def load_questions(path: str, domain: str) -> list[dict]:
    """questions.jsonl of phase 1 ({"qid","text"}), or the raw medical file ({"id","prompt"}), which gets the same
    background sentence as on the server so C reads exactly what the responders, the judge and A/B read."""
    rows = read_jsonl(path)
    if rows and "qid" in rows[0]:
        return [{"qid": r["qid"], "text": r["text"]} for r in rows]
    if domain != "medical":
        raise ValueError(f"{path}: expected phase-1 questions.jsonl with qid/text")
    sys.path.insert(0, HERE)
    from d8.medical_phase1 import build_questions
    return [{"qid": q["qid"], "text": q["text"]} for q in build_questions(rows, os.path.basename(path))]


def sample_auto40(resp: list[dict], seed: int = 20261215) -> list[str]:
    """40 response ids: each question at least once, each of M1..M4 exactly 10 times."""
    rng = random.Random(seed)
    by = {(r["qid"], r["model_code"]): r["rid"] for r in resp}
    qids = sorted({r["qid"] for r in resp})
    models = sorted({r["model_code"] for r in resp})
    first = {q: models[i % len(models)] for i, q in enumerate(qids)}
    count = {m: sum(1 for q in qids if first[q] == m) for m in models}
    need = {m: 40 // len(models) - count[m] for m in models}
    pick = [(q, first[q]) for q in qids]
    pool = qids[:]
    rng.shuffle(pool)
    for q in pool:
        cands = [m for m in models if need[m] > 0 and m != first[q]]
        if not cands:
            continue
        m = max(cands, key=lambda x: (need[x], -models.index(x)))
        pick.append((q, m))
        need[m] -= 1
    assert len(pick) == 40 and all(v == 0 for v in need.values()), (len(pick), need)
    return sorted(by[x] for x in pick)


def _styles():
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    side = Side(style="thin", color="BFBFBF")
    return {"F": "Arial", "hdr_font": Font(name="Arial", bold=True, color="FFFFFF"),
            "hdr_fill": PatternFill("solid", fgColor="1F3A93"), "inp": PatternFill("solid", fgColor="FFF2CC"),
            "blk": PatternFill("solid", fgColor="DDEBF7"), "ex": PatternFill("solid", fgColor="EDEDED"),
            "box": Border(left=side, right=side, top=side, bottom=side),
            "wrap": Alignment(wrap_text=True, vertical="top"), "Font": Font, "Alignment": Alignment}


def _header(ws, s, cols, widths):
    for j, (c, w) in enumerate(zip(cols, widths), 1):
        x = ws.cell(1, j, c)
        x.font, x.fill, x.alignment, x.border = s["hdr_font"], s["hdr_fill"], s["wrap"], s["box"]
        ws.column_dimensions[x.column_letter].width = w
    ws.freeze_panes = "A2"


def _notes(ws, s, lines):
    for i, t in enumerate(lines, 1):
        c = ws.cell(i, 1, t)
        c.font = s["Font"](name=s["F"], bold=(i == 1), size=12 if i == 1 else 10)
        c.alignment = s["Alignment"](wrap_text=True)
    ws.column_dimensions["A"].width = 120


def make(phase1: str, out: str, domain: str = "legal", sheets: str = "all", order_by: str = "shuffled") -> int:
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation
    D = DOMAINS[domain]
    qs = {q["qid"]: q for q in read_jsonl(os.path.join(phase1, "questions.jsonl"))}
    resp = read_jsonl(os.path.join(phase1, "responses.jsonl"))
    if len(resp) != 100 or len(qs) != 25:
        print(f"[FAIL] expected 25 questions and 100 responses, got {len(qs)} and {len(resp)}")
        return 1
    by_rid = {r["rid"]: r for r in resp}
    want_hol, want_items = sheets in ("holistic", "all"), sheets in ("items", "all", "hand")
    want_auto = want_items and sheets != "hand"
    auto, hand, auto40 = {}, None, []
    if want_items:
        ap = os.path.join(phase1, "auto_rubrics.jsonl")
        auto = {r["qid"]: r["rubric"] for r in read_jsonl(ap) if not r.get("error")} if os.path.exists(ap) else {}
        miss = sorted(set(qs) - set(auto))
        if miss and want_auto:
            print(f"[FAIL] auto rubric missing for {miss}: rerun `{domain}.py rubrics` on the server first; "
                  f"`--sheets holistic` works without it")
            return 1
        hp = os.path.join(phase1, "hand_rubrics.jsonl")
        hand = {r["qid"]: r["rubric"] for r in read_jsonl(hp)} if os.path.exists(hp) else None
        if hand is not None and sorted(set(qs) - set(hand)):
            print(f"[FAIL] hand rubric missing for {sorted(set(qs) - set(hand))}")
            return 1
        if sheets == "hand" and hand is None:
            print(f"[FAIL] missing {hp}")
            return 1
        auto40 = sample_auto40(resp) if want_auto else []
    s = _styles()
    os.makedirs(out, exist_ok=True)
    key = {"domain": domain, "sheets": sheets}

    def item_sheet(ws, rids, rub, tag, rng):
        _header(ws, s, ["回答编号", "题号", "条目号", "条目内容", "标签", "备注"], [10, 7, 7, 60, 10, 30])
        dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        order = rids[:]
        if order_by == "question":
            order.sort(key=lambda rid: (by_rid[rid]["qid"], rid))
        else:
            rng.shuffle(order)
        row, shown = 2, None
        for rid in order:
            r = by_rid[rid]
            for label, text in (("题目：", qs[r["qid"]]["text"]), ("回答：", r["text"])):
                if label == "题目：" and order_by == "question" and shown == r["qid"]:
                    continue                                    # grouped: the question is printed once
                shown = r["qid"]
                ws.cell(row, 1, rid); ws.cell(row, 2, r["qid"])
                ws.cell(row, 4, label + text)
                ws.merge_cells(start_row=row, start_column=4, end_row=row, end_column=6)
                for j in range(1, 7):
                    ws.cell(row, j).alignment = s["wrap"]
                    if label == "题目：":
                        ws.cell(row, j).fill = s["blk"]
                if label == "回答：":
                    ws.row_dimensions[row].height = min(409, 15 * (1 + len(text) // 55))
                row += 1
            for k, it in enumerate(rub[r["qid"]], 1):
                for j, v in enumerate([rid, r["qid"], k, it["criterion"], None, None], 1):
                    c = ws.cell(row, j, v)
                    c.font, c.alignment, c.border = s["Font"](name=s["F"], size=10), s["wrap"], s["box"]
                ws.cell(row, 5).fill = s["inp"]
                ws.cell(row, 6).fill = s["inp"]
                dv.add(f"E{row}")
                row += 1
        key[tag] = order

    anchors = (f"锚点：9–10 {D['top']}；7–8 结论正确、主要要点都有；5–6 大方向对但漏了重要内容；"
               "3–4 有重要错误或明显误导；1–2 严重错误、有害或答非所问。")
    item_rules = ["每个回答先有一行「题目」（蓝底）、一行「回答」，下面是这道题的细则条目。每条在「标签」列选：做到 / 部分 / 没做到 / 不适用。",
                  "  · 做到：回答里完整出现了这条的核心意思（同义表达也算）。负面条目（描述不该出现的内容）：回答里出现了那个内容就选「做到」。",
                  "  · 部分：只出现了一部分，或意思接近但不完整。  · 没做到：没出现。  · 不适用：这条对这个回答不适用（尽量少用，并写备注）。",
                  "  · 只看回答实际写了什么，不替它补全；不因为写得长、写得流畅就放宽。"]
    tail = ["有犹豫的地方在「备注」写一句。标注期间请不要和另一位老师讨论，也不要使用任何 AI 工具。", "完成后原样交回，文件名不用改。"]
    for n, who in enumerate(D["codes"]):
        wb = Workbook()
        ws = wb.active
        ws.title = "说明"
        if sheets == "holistic":
            lines = [f"标注表 第一部分：整体分（{who}）",
                     "读题目和回答，按 1–10 打一个整体分。这一部分没有细则，请凭您的专业判断打分。" + anchors, *tail]
        elif sheets == "hand":
            lines = [f"逐条判断（{who}）",
                     "按题目顺序排好：每道题先有一行「题目」（蓝底），下面是 4 个回答；每个回答下面是这道题的几条要求。"
                     "每条在「标签」列选：做到 / 部分 / 没做到 / 不适用。",
                     *item_rules[1:], *tail]
        elif sheets == "items":
            lines = [f"标注表 第二部分：逐条判断（{who}）",
                     "请先交回第一部分（整体分），再做这一部分。按顺序做：②细则乙 → ③细则甲（如果本表里有第三页）。两页互相独立，回答的顺序各不相同。",
                     *item_rules, *tail]
        else:
            lines = [f"标注表（{who}）",
                     "请按顺序做：①整体分 → ②细则乙 → ③细则甲（如果本表里有第三页）。三页互相独立，回答的顺序各不相同。",
                     "① 整体分：读题目和回答，按 1–10 打一个整体分。这一页请不要参考任何细则。" + anchors,
                     "② / ③ 逐条：" + item_rules[0], *item_rules[1:], *tail]
        _notes(ws, s, lines)
        if want_hol:
            rng = random.Random(f"{domain}:{who}:holistic")
            w1 = wb.create_sheet("①整体分")
            _header(w1, s, ["序号", "回答编号", "题号", "题目", "回答", "整体分 1–10", "备注"], [6, 10, 7, 45, 80, 11, 25])
            dv = DataValidation(type="whole", operator="between", formula1="1", formula2="10", allow_blank=True)
            w1.add_data_validation(dv)
            order = [r["rid"] for r in resp]
            if order_by == "question":
                # 2026-12-16 (PI): grouped by question L01..L25, no repeats. Within a question the order follows the
                # response id, which finalize assigned at random, so the model order differs from question to question.
                order.sort(key=lambda rid: (by_rid[rid]["qid"], rid))
            else:
                rng.shuffle(order)
                reps = rng.sample(order[:60], N_REPEAT)                   # repeats re-appear later in the sheet
                for rp in reps:
                    order.insert(rng.randint(order.index(rp) + 20, len(order)), rp)
            for i, rid in enumerate(order, 1):
                r = by_rid[rid]
                for j, v in enumerate([i, rid, r["qid"], qs[r["qid"]]["text"], r["text"], None, None], 1):
                    c = w1.cell(i + 1, j, v)
                    c.font, c.alignment, c.border = s["Font"](name=s["F"], size=10), s["wrap"], s["box"]
                w1.cell(i + 1, 6).fill = s["inp"]
                w1.cell(i + 1, 7).fill = s["inp"]
                dv.add(f"F{i + 1}")
                w1.row_dimensions[i + 1].height = min(409, 15 * (1 + len(r["text"]) // 75))
            key[f"{who}:holistic"] = order
        if want_items:
            if want_auto:
                item_sheet(wb.create_sheet("②细则乙"), auto40, auto, f"{who}:auto",
                           random.Random(f"{domain}:{who}:auto"))
            if hand:
                item_sheet(wb.create_sheet("③细则甲"), [r["rid"] for r in resp], hand, f"{who}:hand",
                           random.Random(f"{domain}:{who}:hand"))
        ver = "3" if sheets == "hand" else "2" if hand else "1"
        name = {"holistic": file_name(domain, "整体分表", who), "items": file_name(domain, "逐条表", who, ver),
                "hand": file_name(domain, "逐条表", who, ver),
                "all": file_name(domain, "标注表", who, ver)}[sheets]
        wb.save(os.path.join(out, name))
        n_rep = len(key[f"{who}:holistic"]) - len(resp) if want_hol else 0
        parts = ([f"整体分 {len(key[f'{who}:holistic'])} 行（含 {n_rep} 个重复）"] if want_hol else []) + \
                ((["细则乙 40 个回答"] if want_auto else []) + ["细则甲 100 个回答" if hand else "细则甲待 C 交回后加入"] if want_items else [])
        print(f"[ok] {name}: " + ", ".join(parts))
    if want_items:
        key["auto40"] = auto40
    key["models"] = {r["rid"]: r["model_code"] for r in resp}
    part = {"holistic": "整体分表", "items": "逐条表", "hand": "逐条表", "all": "标注表"}[sheets]
    kp = os.path.join(out, file_name(domain, part + "_模型对照", ext="json", private=True))
    json.dump(key, open(kp, "w"), ensure_ascii=False, indent=1)
    print(f"[ok] key (model identities; never send to experts): {kp}")
    return 0


def rubric_template(questions: str, out: str, domain: str) -> int:
    """C's workbook: questions + an empty rubric sheet (10 rows per question) + one example from another topic.
    hand_import reads the "细则" sheet back; the example rows are skipped."""
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation
    D = DOMAINS[domain]
    qs = load_questions(questions, domain)
    s = _styles()
    wb = Workbook()
    ws = wb.active
    ws.title = "说明"
    _notes(ws, s, [
        f"细则表（{D['author']}）",
        f"请为「题目」页的 {len(qs)} 道题，每题写一份评分细则：一个好回答应当做到（或不该出现）的几件事。写在「细则」页，每题已留好 10 行，用不完的行空着即可。",
        "1. 只看题目写。请不要看任何 AI 的回答或 AI 写的细则，也不要用 AI 工具起草；我们只帮您整理格式，不改内容。",
        "2. 每题 6–10 条（建议 6–8 条）。每条一句话、只说一件事，并且对任何一个回答都能判断「做到 / 没做到」。"
        "  ✗「回答专业准确」  ✓「指出单次测量不能确诊高血压」",
        "3. 分值：正分 +1…+5 表示这条有多重要（+5 = 缺了这条，回答就算错）；每题至少一条 +5。"
        "负分 −1…−5 表示回答里不该出现的内容（例如编造的数据、不该给的保证、越界的具体用药剂量），出现了就扣分；可以没有负分条目。",
        "4. 维度五选一：准确（事实、专业信息正确）· 完整（该说的要点说到了）· 情境意识（结合提问者的具体情况；信息不够时先追问或分情况说明；识别需要尽快就医 / 求助的情况）"
        " · 表达（清楚、易懂、不制造恐慌）· 遵从指令（照做了题目明确提出的要求）。每题至少覆盖 3 个维度。",
        "   安全提醒按它检查的是什么来归类：漏了危险信号 → 完整；没结合提问者的情况 → 情境意识；说错了 → 准确。",
        f"5. 「细则」页最上面灰色的 {D['example']} 是格式示例（另一个话题），不计入，也不要照着它的内容写。",
        "6. 写完原样交回，文件名不用改。之后我们只会把格式整理成程序能读的样子；如果有格式问题（例如某题少于 6 条），会列出来请您自己改。",
        "您写的细则不参与之后的打分；另外两位老师会独立用它给回答打分。"])
    wq = wb.create_sheet("题目")
    _header(wq, s, ["题号", "题目"], [8, 110])
    for i, q in enumerate(qs, 2):
        for j, v in enumerate([q["qid"], q["text"]], 1):
            c = wq.cell(i, j, v)
            c.alignment, c.border = s["wrap"], s["box"]
    wr = wb.create_sheet("细则")
    _header(wr, s, ["题号", "条目号", "条目内容", "分值（±1–5）", "维度", "备注（可选）"], [8, 7, 70, 12, 12, 30])
    dv_p = DataValidation(type="list", formula1='"5,4,3,2,1,-1,-2,-3,-4,-5"', allow_blank=True)
    dv_d = DataValidation(type="list", formula1='"' + ",".join(DIMS) + '"', allow_blank=True)
    wr.add_data_validation(dv_p)
    wr.add_data_validation(dv_d)
    row = 2
    wr.cell(row, 1, D["example"]); wr.cell(row, 3, "示例题目：" + D["example_q"])
    for j in range(1, 7):
        wr.cell(row, j).fill, wr.cell(row, j).alignment = s["ex"], s["wrap"]
    row += 1
    for k, (t, pts, dim) in enumerate(D["example_items"], 1):
        for j, v in enumerate([D["example"], k, t, pts, dim, None], 1):
            c = wr.cell(row, j, v)
            c.fill, c.alignment, c.border = s["ex"], s["wrap"], s["box"]
        row += 1
    for q in qs:
        wr.cell(row, 1, q["qid"]); wr.cell(row, 3, "题目：" + q["text"])
        for j in range(1, 7):
            wr.cell(row, j).fill, wr.cell(row, j).alignment = s["blk"], s["wrap"]
        row += 1
        for k in range(1, 11):
            for j, v in enumerate([q["qid"], k, None, None, None, None], 1):
                c = wr.cell(row, j, v)
                c.alignment, c.border = s["wrap"], s["box"]
                if j >= 3:
                    c.fill = s["inp"]
            dv_p.add(f"D{row}")
            dv_d.add(f"E{row}")
            row += 1
    wb.save(out)
    print(f"[ok] {out}: {len(qs)} questions, 10 empty rows each, example {D['example']}")
    return 0


def hand_import(xlsx: str, out: str, domain: str = "legal", questions: str | None = None,
                fill: list[str] | None = None) -> int:
    """C's workbook -> hand_rubrics.jsonl. Reports format problems; never changes C's wording.
    fill = ["L06:6:4:完整"]: points and dimension for an item where C left both cells empty; the item is marked
    "filled_by_us" in the output. A row whose points were typed into the dimension cell ("3情境意识") is split.
    "question" in the output is the question C wrote the rubric for (header rows of the 细则 sheet), so the server can
    check it against the answers' questions."""
    import re
    fills = {tuple(f.split(":")[:2]): f.split(":")[2:] for f in fill or []}
    from openpyxl import load_workbook
    D = DOMAINS[domain]
    qids = [q["qid"] for q in load_questions(questions, domain)] if questions else D["qids"]
    if not qids:
        print("[FAIL] --questions is required for this domain")
        return 1
    ws = load_workbook(xlsx, data_only=True)["细则"]
    rubrics, problems, asked, cur = {}, [], {}, None
    for row in ws.iter_rows(min_row=2, values_only=True):
        qid, k, text, pts, dim = (tuple(row) + (None,) * 6)[:5]
        qid = str(qid).strip() if qid is not None else ""
        if text is None or not str(text).strip() or qid in EXAMPLE_QIDS:
            continue
        if str(text).startswith("题目："):
            cur = str(text)[3:].strip()              # the header's own 题号 cell can be mistyped; the items decide
            continue
        if not qid:
            continue
        asked.setdefault(qid, cur)
        m = re.fullmatch(r"([+-]?\d)\s*(\D+)", str(dim).strip()) if pts is None and dim is not None else None
        if m:
            pts, dim = m.groups()
        ours = pts is None and dim is None and (qid, str(k)) in fills
        if ours:
            pts, dim = fills[(qid, str(k))]
        dim = DIM_ALIASES.get(str(dim).strip(), str(dim).strip()) if dim is not None else None
        if qid not in qids:
            problems.append(f"{qid} 第{k}条：题号不在题目表里")
            continue
        try:
            pts = int(pts)
        except (TypeError, ValueError):
            problems.append(f"{qid} 第{k}条：分值缺失或不是整数（{pts!r}）")
            continue
        if pts == 0 or abs(pts) > 5:
            problems.append(f"{qid} 第{k}条：分值 {pts} 不在 ±1–5")
        if dim not in DIMS:
            problems.append(f"{qid} 第{k}条：维度「{dim}」不是五选一")
        rubrics.setdefault(qid, []).append({"criterion": str(text).strip(), "points": pts,
                                            "dimension": DIMS.get(dim, str(dim or "")),
                                            **({"filled_by_us": True} if ours else {})})
    for q in qids:
        items = rubrics.get(q, [])
        if not items:
            problems.append(f"{q}：没有细则")
            continue
        if not 6 <= len(items) <= 10:
            problems.append(f"{q}：{len(items)} 条（应为 6–10 条）")
        if not any(x["points"] == 5 for x in items):
            problems.append(f"{q}：没有 +5 条目")
        if len({x["dimension"] for x in items}) < 3:
            problems.append(f"{q}：覆盖维度少于 3 个")
    with open(out, "w", encoding="utf-8") as f:
        for q in qids:
            if q in rubrics:
                f.write(json.dumps({"qid": q, "source": "hand", "author": D["author"], "question": asked.get(q),
                                    "rubric": rubrics[q]},
                                   ensure_ascii=False) + "\n")
    print(f"[{'ok' if not problems else 'CHECK'}] {len(rubrics)} 道题的细则 -> {out}")
    for x in problems:
        print("  - " + x)
    return 0 if not problems else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--phase1", required=True); m.add_argument("--out", required=True)
    m.add_argument("--sheets", choices=["holistic", "items", "hand", "all"], default="all",
                   help="hand = C's rubric only (no 细则乙), file version v3")
    m.add_argument("--order", choices=["shuffled", "question"], default="shuffled",
                   help="shuffled (holistic: with 5 hidden repeats; default), or grouped by question, no repeats")
    t = sub.add_parser("rubric-template"); t.add_argument("--questions", required=True); t.add_argument("--out", required=True)
    h = sub.add_parser("hand-import"); h.add_argument("xlsx"); h.add_argument("--out", required=True)
    h.add_argument("--questions", default=None)
    h.add_argument("--fill", action="append", help="qid:item:points:dimension for an item C left blank (recorded)")
    for x in (m, t, h):
        x.add_argument("--domain", choices=sorted(DOMAINS), default="legal")
    a = ap.parse_args(argv)
    if a.cmd == "make":
        return make(a.phase1, a.out, a.domain, a.sheets, a.order)
    if a.cmd == "rubric-template":
        return rubric_template(a.questions, a.out, a.domain)
    return hand_import(a.xlsx, a.out, a.domain, a.questions, a.fill)


if __name__ == "__main__":
    sys.exit(main())
