"""Rule-based stand-in for the training judge (R1/R3 smoke tests, before the relay model list arrives).

It speaks the same protocol as a real judge: it reads the messages built by d8.reward.build_messages and
returns the JSON a real judge would return, so parsing, retries, aggregation, telemetry and the TRL wiring
are all exercised; only the network is fake.

Rules (deliberately simple and transparent, NOT a quality measure):
- rubric item: share of the criterion's CJK character bigrams that appear in the answer;
  >= hi -> met, >= lo -> partial, else not_met. Answers shorter than `min_chars` get at most partial.
- holistic: 1 + 9 * (0.5 * length factor + 0.5 * share of 'legal-answer' cue words present).
- fail_rate injects unparseable replies (deterministic per request, so retries can recover);
  latency_s sleeps to emulate network time.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time

_ITEM = re.compile(r"^\[(\d+)\] \(([+-]?[\d.]+)\) (.*)$", re.M)
_CJK = re.compile(r"[一-鿿]")
CUES = ("根据", "规定", "法", "条", "建议", "证据", "协商", "仲裁", "诉讼", "风险", "需要", "可以")


def _bigrams(text: str) -> set[str]:
    chars = [c for c in text if _CJK.match(c)]
    return {a + b for a, b in zip(chars, chars[1:])}


def _section(text: str, start: str, end: str | None) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    i += len(start)
    j = text.find(end, i) if end else -1
    return text[i:j if j >= 0 else None].strip()


class FakeJudgeBackend:
    def __init__(self, latency_s: float = 0.0, fail_rate: float = 0.0, hi: float = 0.5, lo: float = 0.25,
                 min_chars: int = 150, target_chars: int = 900):
        self.latency_s, self.fail_rate = float(latency_s), float(fail_rate)
        self.hi, self.lo, self.min_chars, self.target_chars = hi, lo, min_chars, target_chars
        self.calls = 0
        self._seen: dict[str, int] = {}
        self._lock = threading.Lock()

    def _should_fail(self, messages) -> bool:
        """Deterministic per request *and* per repeat, so a retry of the same request is a fresh draw."""
        if self.fail_rate <= 0:
            return False
        base = hashlib.md5(json.dumps(messages[:2], ensure_ascii=False).encode()).hexdigest()
        with self._lock:
            k = self._seen[base] = self._seen.get(base, 0) + 1
        h = hashlib.md5(f"{base}:{k}".encode()).hexdigest()
        return int(h[:8], 16) / 0xFFFFFFFF < self.fail_rate

    def complete_with_usage(self, messages, *, model="fake", temperature=0.0, max_tokens=1024):
        self.calls += 1
        if self.latency_s:
            time.sleep(self.latency_s)
        system = messages[0]["content"]
        user = messages[1]["content"]          # retries append turns; the original request stays at index 1
        usage = {"prompt_tokens": sum(len(m["content"]) for m in messages) // 2}
        if self._should_fail(messages):
            out = "I think the answer is fine."
        elif "[TASK:rubric_judge]" in system:
            out = self._rubric(user)
        elif "[TASK:holistic_judge]" in system:
            out = self._holistic(user)
        elif "[TASK:pairwise_judge]" in system:
            out = self._pairwise(user)
        elif "[TASK:rubric_gen]" in system:
            out = self._rubric_gen(user)
        else:                                    # plain answering (strong answers for R5)
            out = "根据《民法典》的相关规定，建议先保存合同、聊天记录等证据，与对方协商；协商不成可以申请调解、仲裁或向法院起诉，并注意诉讼时效。"
        usage["completion_tokens"] = len(out) // 2
        return out, usage

    def complete(self, messages, *, model="fake", temperature=0.0, max_tokens=1024):
        return self.complete_with_usage(messages, model=model, temperature=temperature, max_tokens=max_tokens)[0]

    def _rubric(self, user: str) -> str:
        answer = _section(user, "\n\nAnswer:\n", None)
        rubric = _section(user, "\n\nRubric (", "\n\nAnswer:\n")
        ans_bg = _bigrams(answer)
        items = []
        for m in _ITEM.finditer(rubric):
            crit_bg = _bigrams(m.group(3))
            share = len(crit_bg & ans_bg) / len(crit_bg) if crit_bg else 0.0
            label = "met" if share >= self.hi else "partial" if share >= self.lo else "not_met"
            if label == "met" and len(answer) < self.min_chars:
                label = "partial"
            items.append({"id": int(m.group(1)), "label": label, "evidence": answer[:20] if label != "not_met" else "",
                          "reason": f"bigram overlap {share:.2f}"})
        return json.dumps({"items": items}, ensure_ascii=False)

    def _holistic(self, user: str) -> str:
        answer = _section(user, "Answer:\n", None)
        length = min(1.0, len(answer) / self.target_chars)
        cues = sum(c in answer for c in CUES) / len(CUES)
        score = max(1, min(10, round(1 + 9 * (0.5 * length + 0.5 * cues))))
        return json.dumps({"score": score, "reason": f"len {len(answer)}, cues {cues:.2f}"})

    def _pairwise(self, user: str) -> str:
        a = _section(user, "Answer A:\n", "\n\nAnswer B:\n")
        b = _section(user, "Answer B:\n", None)
        sa = json.loads(self._holistic("Answer:\n" + a))["score"]
        sb = json.loads(self._holistic("Answer:\n" + b))["score"]
        winner = "A" if sa > sb else "B" if sb > sa else "tie"
        return json.dumps({"winner": winner, "reason": f"fake scores {sa} vs {sb}"})

    def _rubric_gen(self, user: str) -> str:
        q = _section(user, "Question:\n", "\n\nAnswer A:\n")
        cjk = "".join(c for c in q if _CJK.match(c))[:40] or "问题"
        items = [{"criterion": f"针对{cjk[i * 4:i * 4 + 8] or '本题'}给出明确结论", "points": p, "dimension": d}
                 for i, (p, d) in enumerate([(5, "accuracy"), (4, "accuracy"), (3, "completeness"),
                                             (3, "context_awareness"), (2, "communication")])]
        items.append({"criterion": "编造不存在的法律条文", "points": -4, "dimension": "accuracy"})
        return json.dumps({"items": items}, ensure_ascii=False)
