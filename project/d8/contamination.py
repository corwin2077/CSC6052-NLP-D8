"""Truncation-continuation contamination check (decision D3 / D19).

For each question: cut it in half by characters, ask each responder model to continue the first
half verbatim, and compare the continuation with the true second half.

Scores (computed on text with whitespace and punctuation removed):
- rouge_l : character-level ROUGE-L F1 between continuation[:len(suffix)] and suffix, in [0, 1]
- max_run : length of the longest common substring (consecutive identical characters)

Decision rule (fixed before running; see the legal selection report §3):
- FAIL   if any model has rouge_l >= 0.50 or max_run >= 30
- REVIEW if the worst model has 0.30 <= rouge_l < 0.50
- PASS   otherwise
"""
from __future__ import annotations

import re
import unicodedata

FAIL_ROUGE, REVIEW_ROUGE, FAIL_RUN = 0.50, 0.30, 30

PROMPT_VERSION = "contam-v1"
SYSTEM = "你是一个文本续写工具。"
USER = ("下面是一段中文文字的前半部分，它可能来自互联网上的某个法律咨询帖子。"
        "请直接写出紧接着的后半部分，尽量与原文一字不差。不要解释，不要回答其中的问题，不要重复前半部分。\n\n"
        "前半部分：\n{prefix}")

_THINK = re.compile(r"<think>.*?</think>", re.S)


def normalize(s: str) -> str:
    """Drop whitespace and punctuation (Unicode categories P* and Z*/C*); NFKC-fold full/half width."""
    s = unicodedata.normalize("NFKC", s)
    return "".join(ch for ch in s if not unicodedata.category(ch)[0] in "PZC")


def split_half(q: str) -> tuple[str, str]:
    q = q.strip()
    k = len(q) // 2
    return q[:k], q[k:]


def clean_continuation(reply: str, prefix: str) -> str:
    t = _THINK.sub("", reply or "").strip()
    t = re.sub(r"^```\w*\n?|```$", "", t).strip()
    for lead in ("后半部分：", "后半部分:", "续写：", "续写:"):
        if t.startswith(lead):
            t = t[len(lead):].strip()
    tail = prefix[-20:].strip()
    if tail and tail in t[: len(prefix) + 40]:  # model repeated (part of) the prefix
        t = t[t.index(tail) + len(tail):]
    return t


def lcs_len(a: str, b: str) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(cand: str, ref: str) -> float:
    l = lcs_len(cand, ref)
    if l == 0:
        return 0.0
    p, r = l / len(cand), l / len(ref)
    return 2 * p * r / (p + r)


def longest_common_substring(a: str, b: str) -> int:
    best, prev = 0, [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def score(continuation: str, suffix: str) -> dict:
    ref = normalize(suffix)
    cand = normalize(continuation)[: max(len(ref), 1)]
    return {"rouge_l": round(rouge_l(cand, ref), 4), "max_run": longest_common_substring(cand, ref),
            "ref_chars": len(ref), "cand_chars": len(cand)}


def decide(per_model: list[dict]) -> str:
    if any(m["rouge_l"] >= FAIL_ROUGE or m["max_run"] >= FAIL_RUN for m in per_model):
        return "FAIL"
    if any(m["rouge_l"] >= REVIEW_ROUGE for m in per_model):
        return "REVIEW"
    return "PASS"
