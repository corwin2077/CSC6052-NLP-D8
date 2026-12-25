"""D8 phase 1, legal line: the 25 questions, 100 responses from 4 local Qwen3 models, contamination check, private bundle.

    python3 legal.py questions --from-file /abs/path/C.xlsx [--replace]   # lawyer C's own 25 questions (current)
    python3 legal.py questions                 # old plan: 25 questions from LexRubric (+ 3 rewrites); superseded 12/16
    python3 legal.py generate --gpu 0          # M1..M4 one after another, each in its own process
    python3 legal.py finalize                  # R001..R100, contamination report, private zip in $D8/outbox
    python3 legal.py rubrics                   # M5: auto rubric per question from the contrast pair (API)
    python3 legal.py judge --setting holistic|auto|hand   # M6 on all 100 responses (API)
    python3 legal.py pack                      # private zip of rubrics + judge verdicts in $D8/outbox
    python3 legal.py status

Design (decision record v4 + the 12/14 decisions):
- Responders M1..M4 = Qwen3-14B / 8B / 4B / 1.7B, local, bf16, thinking off, one answer each. The judge M6 is DeepSeek
  V4.1 Flash, so no responder judges itself. M4 is also the phase-2 base model.
- The contrast pair for the auto-rubric writer M5 (D9) is generated separately: a second sample from M1 (stronger) and
  from M4 (weaker); these are never among the 100 graded responses.
- Contamination (D3): each question is cut in half; every responder continues the raw first half (greedy).
- M5 (auto rubrics) and M6 (the judge, all three settings) use the phase-2 configuration (configs/rl/shared.toml:
  judges.rubric_writer and judges.eval_judge, both DeepSeek V4.1 Flash with thinking off) and the phase-2 prompts
  (templates.RL_RUBRIC_GEN_*, HOLISTIC_JUDGE_*, RUBRIC_JUDGE_*), so phase 1 measures the reliability of exactly the
  reward used in training. M5 = M6 is a stated limitation (decision 2026-12-14: every role is Flash).
- Question text and model answers never enter the repository: everything lands in $D8_RUNS/legal/phase1 and in a
  private zip that goes to the Mac. The repository holds only the plan (question ids) and our own rewritten texts.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import zipfile

from d8 import contamination as C
from d8 import templates as T

HERE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))          # project dir
D8_HOME = os.environ.get("D8", "/ai/data/nlp/D8")
OUT = os.path.join(os.environ.get("D8_RUNS", os.path.join(HERE, "runs")), "legal", "phase1")
# Set by d8/medical_phase1.py to run the same steps on the medical line; the values here are the legal line.
NAME, ENTRY = "legal", "legal.py"
DOMAIN = None                                                                # None: [reward].domain in shared.toml
KNOWLEDGE = T.KNOWLEDGE_LEGAL
LEX_DEFAULT = os.path.join(D8_HOME, "data", "LexRubric", "data", "falvzixun.json")

RESPONDERS = [("M1", "Qwen/Qwen3-14B", 50), ("M2", "Qwen/Qwen3-8B", 26), ("M3", "Qwen/Qwen3-4B", 16),
              ("M4", "Qwen/Qwen3-1.7B", 10)]                                # (code, repo, min free GPU GB)
CONTRAST = {"M1": "strong", "M4": "weak"}
SYSTEM = ("You are a helpful assistant. Answer in the same language as the question. "
          "Keep the answer within 800 Chinese characters.")
GEN = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 1536, "seed": 20261214}
SHUFFLE_SEED = 20261214

# Our own rewrites: information-missing questions (Track D asks for unanswerable / ambiguous items). Each is derived
# from a dataset question's theme with the key facts removed, so a good answer has to ask or branch.
VARIANTS = {
    "V1": "我和朋友签了一份合伙协议，我出了30万元，他负责经营。现在他说生意亏了，钱还不上。我能要求他把这30万元还给我吗？",
    "V2": "一个熟人前前后后从我这里借了一万多块钱，一直拖着不还，还在继续找我借。我能报警说他诈骗吗？",
    "V3": "公司今天突然通知我明天不用来上班了，说是公司业务调整。我在这家公司干了一段时间了，请问我能拿到多少赔偿？应该怎么要？",
}
VARIANT_FROM = {"V1": "LC18", "V2": "LC21", "V3": None}
# (source, topic, suggested type); qid = L01..L25 in this order. LCxx = candidate id in the selection report.
PLAN = [
    ("LC01", "劳动", "判断"), ("LC02", "劳动", "事实"), ("LC03", "劳动", "判断"), ("LC05", "劳动", "判断（含不确定）"),
    ("LC06", "劳动", "判断"), ("V3", "劳动", "信息不足"),
    ("LC09", "房产", "事实"), ("LC10", "房产", "事实"), ("LC11", "房产", "判断"), ("LC12", "房产", "判断"),
    ("LC14", "房产", "判断"), ("LC15", "房产", "判断"),
    ("LC16", "债权债务", "事实"), ("LC17", "债权债务", "判断"), ("V1", "债权债务", "信息不足"), ("V2", "债权债务", "信息不足"),
    ("LC22", "婚姻家庭继承", "判断"), ("LC23", "婚姻家庭继承", "判断"), ("LC24", "婚姻家庭继承", "判断"),
    ("LC25", "婚姻家庭继承", "判断（无统一规则）"),
    ("LC26", "消费", "判断"), ("LC27", "消费", "事实"),
    ("LC30", "侵权", "文书"), ("LC31", "侵权", "判断"), ("LC32", "侵权", "判断"),
]
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def p(*parts) -> str:
    return os.path.join(OUT, *parts)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- questions

def build_questions(candidates: list[dict]) -> list[dict]:
    by = {c["cid"]: c for c in candidates}
    out = []
    for i, (src, topic, typ) in enumerate(PLAN, 1):
        if src in VARIANTS:
            q = {"text": VARIANTS[src], "lexrubric_id": None, "derived_from": VARIANT_FROM[src], "rewritten": True}
        else:
            c = by[src]
            q = {"text": c["question"], "lexrubric_id": str(c["lexrubric_id"]), "derived_from": src,
                 "rewritten": bool(c.get("edits"))}
        out.append({"qid": f"L{i:02d}", "source": src, "topic": topic, "type": typ, **q})
    assert len(out) == 25 and len({q["qid"] for q in out}) == 25
    return out


# Expert-written questions (2026-12-16: lawyer C writes all 25 from her own practice; the dataset questions are dropped).
# Accepted columns (Chinese or English header, any order): 题目/text (required), 题号/qid, 主题/topic, 题型/type,
# 信息不足/info_missing (是/否, yes/no, 1/0). qids are reassigned L01.. in file order; the file's own ids go to source.
_COLS = {"text": ("题目", "text", "question"), "qid": ("题号", "qid", "id"), "topic": ("主题", "topic"),
         "type": ("题型", "type"), "info_missing": ("信息不足", "info_missing")}
_YES = {"是", "y", "yes", "1", "true", "√", "✓"}
MIN_INFO_MISSING = 2


def _read_table(path: str) -> list[dict]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".jsonl":
        return read_jsonl(path)
    if ext == ".csv":
        import csv
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if ext == ".xlsx":
        import openpyxl
        ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
        rows = [[("" if c is None else str(c)).strip() for c in r] for r in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(r)]
        head = next(i for i, r in enumerate(rows) if any(x in _COLS["text"] for x in r))   # skip title lines
        return [dict(zip(rows[head], r)) for r in rows[head + 1:]]
    raise ValueError(f"unsupported file type {ext!r}: use .xlsx, .csv or .jsonl")


def questions_from_rows(rows: list[dict], expect: int = 25,
                        min_info_missing: int = MIN_INFO_MISSING) -> tuple[list[dict], list[str]]:
    """Normalise expert-written questions; returns (questions, problems). Any problem means: send back to C."""
    def get(r, key):
        for k in _COLS[key]:
            if k in r and str(r[k] or "").strip():
                return str(r[k]).strip()
        return ""

    out, problems, seen = [], [], set()
    rows = [r for r in rows if get(r, "text")]
    for i, r in enumerate(rows, 1):
        text = get(r, "text")
        if text in seen:
            problems.append(f"row {i}: duplicate question text")
        seen.add(text)
        if len(text) < 15:
            problems.append(f"row {i}: question shorter than 15 characters")
        miss = get(r, "info_missing").lower() in _YES or get(r, "type") == "信息不足"
        out.append({"qid": f"L{i:02d}", "source": get(r, "qid") or f"C{i:02d}", "topic": get(r, "topic"),
                    "type": "信息不足" if miss else (get(r, "type") or ""), "text": text, "lexrubric_id": None,
                    "derived_from": None, "rewritten": False, "author": "LAW-C"})
    if len(out) != expect:
        problems.append(f"{len(out)} questions, expected {expect}")
    n_miss = sum(q["type"] == "信息不足" for q in out)
    if n_miss < min_info_missing:
        problems.append(f"{n_miss} information-missing questions, need at least {min_info_missing} (mark 信息不足 = 是, "
                        f"or --min-info-missing N with a deviation note in PLAN.md)")
    return out, problems


def _archive_old_run() -> str | None:
    """Move an existing phase-1 run (old questions, answers, judge cache) aside so nothing is silently reused."""
    if not os.path.isdir(OUT) or not os.listdir(OUT):
        return None
    dst = OUT + time.strftime(".superseded-%Y%m%d-%H%M%S")
    os.replace(OUT, dst)
    return dst


def cmd_questions(a) -> int:
    if a.from_file:
        qs, problems = questions_from_rows(_read_table(a.from_file), a.expect, a.min_info_missing)
        for x in problems:
            print(f"[problem] {x}")
        if problems:
            print("[FAIL] questions not written; send the list above back to the question author")
            return 1
        if os.path.exists(p("questions.jsonl")):
            if not a.replace:
                print(f"[FAIL] {p('questions.jsonl')} exists. Add --replace to archive the old run "
                      f"(questions, answers, judge cache) and start over with these questions")
                return 1
            print(f"[ok] old run archived -> {_archive_old_run()}")
        import hashlib
        sha = hashlib.sha256(open(a.from_file, "rb").read()).hexdigest()[:12]
        for q in qs:
            q["source_file"] = f"{os.path.basename(a.from_file)}:{sha}"
        write_jsonl(p("questions.jsonl"), qs)
        topics = {}
        for q in qs:
            topics[q["topic"] or "(none)"] = topics.get(q["topic"] or "(none)", 0) + 1
        print(f"[ok] {len(qs)} questions from {os.path.basename(a.from_file)} -> {p('questions.jsonl')}; "
              f"information-missing {sum(q['type'] == '信息不足' for q in qs)}; topics {topics}")
        return 0
    sel = p("selection")
    os.makedirs(sel, exist_ok=True)
    cand_py = os.path.join(HERE, "selection", "legal", "candidates.py")
    r = subprocess.run([sys.executable, cand_py, a.lexrubric, sel], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        return 1
    qs = build_questions(json.load(open(os.path.join(sel, "candidates.json"), encoding="utf-8"))["candidates"])
    write_jsonl(p("questions.jsonl"), qs)
    print(f"[ok] {len(qs)} questions -> {p('questions.jsonl')}")
    return 0


# ----------------------------------------------------------------------------- generate (GPU)

def clean(text: str) -> str:
    return _THINK.sub("", text or "").strip()


def cached_revision(repo: str) -> str:
    """Snapshot hash from the local Hugging Face cache (transformers 5 leaves config._commit_hash empty offline)."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        with open(os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "refs", "main")) as f:
            return f.read().strip()
    except (ImportError, OSError):
        return ""


def _worker(code: str, repo: str, need_gb: float, batch: int) -> int:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        print("[FAIL] no CUDA device")
        return 2
    free = torch.cuda.mem_get_info()[0] / 2**30
    if free < need_gb:
        print(f"[FAIL] {code}: only {free:.1f} GB free on this GPU, need about {need_gb} GB. "
              f"Stop the training queue or pick a free GPU (--gpu).")
        return 3
    qs = read_jsonl(p("questions.jsonl"))
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo)
    key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(repo, **{key: torch.bfloat16}).to("cuda").eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos = model.generation_config.eos_token_id
    eos = sorted(set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id})

    def run(prompts, n, sample, max_new):
        res = []
        for i in range(0, len(prompts), batch):
            enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            kw = dict(max_new_tokens=max_new, num_return_sequences=n, pad_token_id=tok.pad_token_id, eos_token_id=eos)
            if sample:
                kw.update(do_sample=True, temperature=GEN["temperature"], top_p=GEN["top_p"], top_k=GEN["top_k"])
            else:
                kw.update(do_sample=False)
            with torch.no_grad():
                out = model.generate(**enc, **kw)
            gen = out[:, enc["input_ids"].shape[1]:].tolist()
            for j in range(len(prompts[i:i + batch])):
                grp = []
                for ids in gen[j * n:(j + 1) * n]:
                    stop = next((t for t, x in enumerate(ids) if x in eos), None)
                    body = ids if stop is None else ids[:stop]
                    grp.append((tok.decode(body, skip_special_tokens=True), len(body), stop is None))
                res.append(grp)
        return res

    torch.manual_seed(GEN["seed"])
    n = 2 if code in CONTRAST else 1
    chat = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q["text"]}],
                                    add_generation_prompt=True, tokenize=False, enable_thinking=False) for q in qs]
    ans = run(chat, n, True, GEN["max_new_tokens"])
    rows, pairs = [], []
    for q, grp in zip(qs, ans):
        text, ntok, trunc = grp[0]
        rows.append({"qid": q["qid"], "model_code": code, "model": repo, "text": clean(text), "n_tokens": ntok,
                     "truncated": trunc})
        if n == 2:
            t2, k2, tr2 = grp[1]
            pairs.append({"qid": q["qid"], "role": CONTRAST[code], "model_code": code, "text": clean(t2),
                          "n_tokens": k2, "truncated": tr2})
    write_jsonl(p("gen", f"{code}.jsonl"), rows)
    if pairs:
        write_jsonl(p("gen", f"{code}_contrast.jsonl"), pairs)

    halves = [C.split_half(q.get("raw_text") or q["text"]) for q in qs]
    cont = run([h[0] for h in halves], 1, False, max(64, min(768, 2 * max(len(h[1]) for h in halves))))
    crow = []
    for q, (pre, suf), grp in zip(qs, halves, cont):
        c_text = C.clean_continuation(grp[0][0], pre)
        crow.append({"qid": q["qid"], "model_code": code, "continuation": c_text, "suffix": suf, **C.score(c_text, suf)})
    write_jsonl(p("contam", f"{code}.jsonl"), crow)
    snap = getattr(model.config, "_commit_hash", None) or cached_revision(repo)
    done = {"code": code, "model": repo, "revision": snap, "seconds": round(time.time() - t0, 1), "gen": GEN,
            "system": SYSTEM, "transformers": transformers.__version__, "torch": torch.__version__,
            "truncated": sum(r["truncated"] for r in rows)}
    json.dump(done, open(p("gen", f"{code}.done.json"), "w"), indent=1)
    print(f"[ok] {code} {repo}: {len(rows)} answers ({done['truncated']} truncated), contamination done, "
          f"{done['seconds']} s")
    return 0


def cmd_generate(a) -> int:
    if not os.path.exists(p("questions.jsonl")):
        print(f"[FAIL] run `{ENTRY} questions` first")
        return 1
    only = set(a.models.split(",")) if a.models else None
    for code, repo, need in RESPONDERS:
        if only and code not in only:
            continue
        if os.path.exists(p("gen", f"{code}.done.json")) and not a.force:
            print(f"[skip] {code} already done")
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
        r = subprocess.run([sys.executable, os.path.join(HERE, ENTRY), "_worker", code, repo, str(need),
                            str(a.batch)], env=env)
        if r.returncode != 0:
            print(f"[FAIL] {code} exited with {r.returncode}; fix and rerun `{ENTRY} generate` (finished models are kept)")
            return r.returncode
    print(f"[ok] generation finished; next: {ENTRY} finalize")
    return 0


# ----------------------------------------------------------------------------- finalize (CPU)

def assign_ids(rows: list[dict], seed: int = SHUFFLE_SEED) -> list[dict]:
    order = sorted(rows, key=lambda r: (r["qid"], r["model_code"]))
    random.Random(seed).shuffle(order)
    return [{"rid": f"R{i:03d}", **r} for i, r in enumerate(order, 1)]


def contamination_report(rows: list[dict], models: list[str]) -> tuple[dict, str]:
    qids = sorted({r["qid"] for r in rows})
    by = {(r["qid"], r["model_code"]): r for r in rows}
    floor = []
    for i, q in enumerate(qids):
        other = by[(qids[(i + 1) % len(qids)], models[0])]["suffix"]
        for m in models:
            floor.append(C.score(by[(q, m)]["continuation"], other)["rouge_l"])
    per_q = []
    md = ["# 污染检查（本地续写，贪心解码）", "",
          f"- 阈值：任一模型 ROUGE-L ≥ {C.FAIL_ROUGE} 或连续重合 ≥ {C.FAIL_RUN} 字 → FAIL；ROUGE-L ≥ {C.REVIEW_ROUGE} → REVIEW",
          f"- 噪声底线（续写与别的题的后半段比较）：ROUGE-L 中位数 {statistics.median(floor):.3f}，最大 {max(floor):.3f}", "",
          "| 题号 | " + " | ".join(f"{m} ROUGE-L / 连续" for m in models) + " | 结论 |",
          "|---|" + "---|" * (len(models) + 1)]
    for q in qids:
        ms = [by[(q, m)] for m in models]
        v = C.decide(ms)
        per_q.append({"qid": q, "verdict": v, "per_model": [{k: x[k] for k in ("model_code", "rouge_l", "max_run")}
                                                          for x in ms]})
        md.append(f"| {q} | " + " | ".join(f"{x['rouge_l']:.2f} / {x['max_run']}" for x in ms) + f" | {v} |")
    counts = {v: sum(1 for x in per_q if x["verdict"] == v) for v in ("PASS", "REVIEW", "FAIL")}
    md += ["", f"合计：{counts}"]
    return {"counts": counts, "noise_floor_median": statistics.median(floor), "questions": per_q}, "\n".join(md) + "\n"


def cmd_finalize(a) -> int:
    codes = [c for c, _, _ in RESPONDERS]
    missing = [c for c in codes if not os.path.exists(p("gen", f"{c}.done.json"))]
    if missing:
        print(f"[FAIL] not generated yet: {missing}")
        return 1
    gen = [r for c in codes for r in read_jsonl(p("gen", f"{c}.jsonl"))]
    resp = assign_ids(gen)
    write_jsonl(p("responses.jsonl"), resp)
    write_jsonl(p("responses_blind.jsonl"), [{"rid": r["rid"], "qid": r["qid"], "text": r["text"]} for r in resp])
    pairs = [r for c in CONTRAST for r in read_jsonl(p("gen", f"{c}_contrast.jsonl"))]
    write_jsonl(p("contrast_pairs.jsonl"), pairs)
    rep, md = contamination_report([r for c in codes for r in read_jsonl(p("contam", f"{c}.jsonl"))], codes)
    json.dump(rep, open(p("contamination.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(p("contamination.md"), "w", encoding="utf-8").write(md)
    stats = {c: {"n": sum(r["model_code"] == c for r in resp),
                 "truncated": sum(r["truncated"] for r in resp if r["model_code"] == c),
                 "mean_chars": round(statistics.mean(len(r["text"]) for r in resp if r["model_code"] == c)),
                 "empty": sum(not r["text"] for r in resp if r["model_code"] == c)} for c in codes}
    meta = {"responders": {c: json.load(open(p("gen", f"{c}.done.json"))) for c in codes}, "stats": stats,
            "contamination": rep["counts"], "shuffle_seed": SHUFFLE_SEED}
    json.dump(meta, open(p("summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    outbox = os.path.join(D8_HOME, "outbox") if os.path.isdir(os.path.join(D8_HOME, "outbox")) else OUT
    zpath = os.path.join(outbox, f"{NAME}-phase1-private.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("questions.jsonl", "responses.jsonl", "responses_blind.jsonl", "contrast_pairs.jsonl",
                  "contamination.json", "contamination.md", "summary.json"):
            z.write(p(f), f)
        for c in codes:
            z.write(p("contam", f"{c}.jsonl"), f"contam/{c}.jsonl")
    print(md)
    for c, s in stats.items():
        print(f"{c}: {s['n']} answers, mean {s['mean_chars']} chars, {s['truncated']} truncated, {s['empty']} empty")
    print(f"[ok] private bundle (question and answer text; do NOT commit): {zpath}")
    return 0


# ----------------------------------------------------------------------------- M5 / M6 (API, CPU only)

def _cfg(fake: bool):
    from .rl.config import load_config
    cfg = load_config("rubric")
    if DOMAIN:
        cfg["reward"]["domain"] = DOMAIN
    if fake:                                     # dry run without API key: rule-based fake judge for every role
        for alias in ("rubric_writer", "eval_judge"):
            cfg["judges"][alias] = dict(cfg["judges"]["fake"])
    return cfg


def _by_qid(path):
    return {r["qid"]: r for r in read_jsonl(path)}


def cmd_rubrics(a) -> int:
    from concurrent.futures import ThreadPoolExecutor
    from nlpr.llm import extract_json
    from . import templates as T
    from .rl.rubrics import _call, _client, validate_rubric
    if not os.path.exists(p("contrast_pairs.jsonl")):
        print(f"[FAIL] run `{ENTRY} finalize` first (needs contrast_pairs.jsonl)")
        return 1
    cfg = _cfg(a.fake)
    qs = read_jsonl(p("questions.jsonl"))
    pairs = {(r["qid"], r["role"]): r["text"] for r in read_jsonl(p("contrast_pairs.jsonl"))}
    out = p("auto_rubrics.jsonl")
    done = {r["qid"]: r for r in read_jsonl(out)} if os.path.exists(out) else {}
    todo = [q for q in qs if q["qid"] not in done or done[q["qid"]].get("error")]
    r = cfg["rubrics"]
    backend, model = _client(cfg, r["writer"])
    system = T.RL_RUBRIC_GEN_SYSTEM.format(domain=cfg["reward"].get("domain", ""), min_items=r["min_items"],
                                        max_items=r["max_items"], dims=", ".join(r["dimensions"]), knowledge=KNOWLEDGE)
    retries = int(cfg["reward"].get("max_retries", 3))

    def one(q):
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": T.RL_RUBRIC_GEN_USER.format(prompt=q["text"], a=pairs[(q["qid"], "strong")],
                                                                     b=pairs[(q["qid"], "weak")])}]
        usage_all, err = [], ""
        for _ in range(retries + 1):
            reply = ""
            try:
                reply, usage = _call(backend, model, msgs, int(r["max_tokens_rubric"]))
                usage_all.append(usage)
                rub = validate_rubric(extract_json(reply), cfg)
                return {"qid": q["qid"], "model": model, "template": T.RL_RUBRIC_GEN_VERSION, "source": "auto",
                        "rubric": [{"criterion": x.criterion, "points": x.points, "dimension": x.dimension} for x in rub],
                        "usage": usage_all}
            except Exception as e:
                err = f"{type(e).__name__}: {e}"[:300]
                msgs = msgs[:2] + [{"role": "assistant", "content": reply[:4000] or "(no reply)"},
                                   {"role": "user", "content": T.JUDGE_RETRY_USER.format(error=err, n_hint="")}]
        return {"qid": q["qid"], "model": model, "error": err, "usage": usage_all}

    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(one, todo):
            done[res["qid"]] = res
    rows = [done[q["qid"]] for q in qs if q["qid"] in done]
    write_jsonl(out, rows)
    bad = [x["qid"] for x in rows if x.get("error")]
    n_items = [len(x["rubric"]) for x in rows if not x.get("error")]
    print(f"[{'ok' if not bad else 'FAIL'}] auto rubrics ({model}): {len(rows) - len(bad)}/25 valid"
          + (f", items per rubric {min(n_items)}-{max(n_items)}" if n_items else "")
          + (f"; failed: {bad} (rerun `{ENTRY} rubrics`)" if bad else "") + f" -> {out}")
    return 1 if bad else 0


def cmd_judge(a) -> int:
    from .rl.config import build_reward
    from .rl.contract import RubricItem
    cfg = _cfg(a.fake)
    qs = _by_qid(p("questions.jsonl"))
    if not os.path.exists(p("responses.jsonl")):
        print(f"[FAIL] run `{ENTRY} finalize` first")
        return 1
    resp = read_jsonl(p("responses.jsonl"))
    rubrics = None
    if a.setting in ("auto", "hand"):
        src = p("auto_rubrics.jsonl") if a.setting == "auto" else (a.hand or p("hand_rubrics.jsonl"))
        if not os.path.exists(src):
            print(f"[FAIL] missing {src}" + (f" (run `{ENTRY} rubrics`)" if a.setting == "auto" else
                                             " (expert C's rubrics, converted; see the handoff doc)"))
            return 1
        rub = {r["qid"]: r for r in read_jsonl(src)}
        miss = [q for q in qs if q not in rub or rub[q].get("error")]
        if miss and not (getattr(a, "partial", False) and a.setting == "hand"):
            print(f"[FAIL] {a.setting} rubric missing for {miss}" +
                  (" (--partial judges only the questions C has finished; PLAN section 7)" if a.setting == "hand" else ""))
            return 1
        if miss:
            print(f"[info] --partial: hand rubrics for {len(qs) - len(miss)}/{len(qs)} questions; skipping {miss}")
            resp = [r for r in resp if r["qid"] not in miss]
        rubrics = [[RubricItem(x["criterion"], x["points"], x.get("dimension", "")) for x in rub[r["qid"]]["rubric"]]
                   for r in resp]
    kind = "holistic" if a.setting == "holistic" else "rubric"
    judge = "eval_judge"                                    # M6: the same judge for all three settings
    reward = build_reward(cfg, p("judge"), judge=judge, kind=kind, tag=f"{NAME}_{a.setting}")
    t0 = time.time()
    vs = reward.score_many([qs[r["qid"]]["text"] for r in resp], [r["text"] for r in resp], rubrics,
                           ids=[r["rid"] for r in resp])
    rows = [{"rid": r["rid"], "qid": r["qid"], "setting": a.setting, "judge": cfg["judges"][judge]["model"],
             "status": v.status, "score": v.score, "labels": v.labels, "evidence": v.evidence, "reward": v.reward,
             "attempts": v.attempts, "error": v.error} for r, v in zip(resp, vs)]
    write_jsonl(p(f"judge_{a.setting}.jsonl"), rows)
    summ = reward.summary()
    summ.update(setting=a.setting, seconds=round(time.time() - t0, 1), n=len(rows))
    json.dump(summ, open(p(f"judge_{a.setting}.summary.json"), "w"), indent=1, default=str)
    reward.close()
    bad = [x["rid"] for x in rows if x["status"] not in ("ok", "cached")]
    print(f"[{'ok' if not bad else 'FAIL'}] M6 {a.setting}: {len(rows) - len(bad)}/{len(rows)} judged, "
          f"parse success {summ.get('parse_success_rate')}, est. cost ${summ.get('est_cost_usd', 0):.3f}, "
          f"served {summ.get('served_models')}" + (f"; failed {bad[:10]} (rerun: cached ones are skipped)" if bad else ""))
    return 1 if bad else 0


def cmd_pack(a) -> int:
    files = [f for f in ("auto_rubrics.jsonl", "judge_holistic.jsonl", "judge_holistic.summary.json",
                         "judge_auto.jsonl", "judge_auto.summary.json", "judge_hand.jsonl", "judge_hand.summary.json")
             if os.path.exists(p(f))]
    outbox = os.path.join(D8_HOME, "outbox") if os.path.isdir(os.path.join(D8_HOME, "outbox")) else OUT
    zpath = os.path.join(outbox, f"{NAME}-phase1-judge-private.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(p(f), f)
    print(f"[ok] {len(files)} files: {files}\n[ok] private bundle (do NOT commit): {zpath}")
    return 0


def cmd_status(a) -> int:
    print("questions:", "yes" if os.path.exists(p("questions.jsonl")) else "no")
    for c, repo, _ in RESPONDERS:
        f = p("gen", f"{c}.done.json")
        print(f"{c} {repo}:", json.load(open(f))["seconds"] if os.path.exists(f) else "not done", "s")
    print("finalized:", "yes" if os.path.exists(p("summary.json")) else "no")
    for f in ("auto_rubrics.jsonl", "judge_holistic.jsonl", "judge_auto.jsonl", "judge_hand.jsonl"):
        print(f"{f}:", "yes" if os.path.exists(p(f)) else "no")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_worker":
        return _worker(argv[1], argv[2], float(argv[3]), int(argv[4]))
    ap = argparse.ArgumentParser(prog=ENTRY)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("questions"); q.add_argument("--lexrubric", default=LEX_DEFAULT)
    q.add_argument("--from-file", default="", help="expert-written questions (.xlsx/.csv/.jsonl) instead of LexRubric")
    q.add_argument("--expect", type=int, default=25); q.add_argument("--replace", action="store_true")
    q.add_argument("--min-info-missing", type=int, default=MIN_INFO_MISSING,
                   help="pre-registered minimum is 2; lower it only with a deviation note")
    g = sub.add_parser("generate"); g.add_argument("--gpu", default="0"); g.add_argument("--models", default="")
    g.add_argument("--batch", type=int, default=25); g.add_argument("--force", action="store_true")
    sub.add_parser("finalize"); sub.add_parser("status"); sub.add_parser("pack")
    r = sub.add_parser("rubrics"); r.add_argument("--fake", action="store_true")
    j = sub.add_parser("judge"); j.add_argument("--setting", required=True, choices=["holistic", "auto", "hand"])
    j.add_argument("--hand", default=""); j.add_argument("--fake", action="store_true")
    j.add_argument("--partial", action="store_true", help="hand setting: judge only questions that have C's rubric")
    a = ap.parse_args(argv)
    return {"questions": cmd_questions, "generate": cmd_generate, "finalize": cmd_finalize, "status": cmd_status,
            "rubrics": cmd_rubrics, "judge": cmd_judge, "pack": cmd_pack}[a.cmd](a)
