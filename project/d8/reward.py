"""Phase-2 rewards (R1): an LLM judge turned into a GRPO reward. Implements interface I4:

    reward_fn(prompts, completions, **kwargs) -> list[float | None]

which is also trl.GRPOTrainer's reward signature (extra dataset columns such as `id` and `rubric` arrive
as kwargs; TRL >= 1.10 also passes `trainer_state` and `log_metric`).

Two reward kinds, same judge model, same anti-gaming sentence, same call budget (one call per completion):

- holistic: the judge returns a 1-10 score -> reward = (score - 1) / 9.
- rubric:   the judge labels EVERY rubric item in ONE call (D4) with one of
            met / partial / not_met / na plus a verbatim evidence span (D13, D17).
            Explicit aggregate (D7): reward = sum(points * value(label)) / sum(positive points), clipped to [0, 1],
            value(met)=1, value(partial)=partial_credit (0.5), value(not_met)=value(na)=0.
            Negative items reduce the reward when met (the bad thing is present). NA counts as "not done", so the
            denominator never shrinks and the policy cannot raise its reward by making items look inapplicable.

Failure policy: a reply that cannot be parsed is retried up to `max_retries` times with an explicit error
message; if it still fails the reward is None (never a silent 0 or 1, because false positives hurt RL most).
TRL >= 1.10 treats a None from every reward function as "unscorable": excluded from the group baseline,
advantage forced to 0. Every call is written to a telemetry JSONL (labels, latency, tokens, cost) and counted.

Judge calls run concurrently in a thread pool (urllib is blocking; threads also work whether or not TRL
already runs an event loop). Successful verdicts are cached on disk, keyed by template version, judge model,
prompt, completion and rubric, so reruns and evaluation do not pay twice; failures are never cached.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from nlpr.llm import extract_json

from . import templates as T
from .rl.contract import RubricItem, positive_total, rubric_from_obj

LABELS = ("met", "partial", "not_met", "na")
_ALIASES = {
    "met": "met", "yes": "met", "true": "met", "1": "met", "done": "met", "satisfied": "met", "做到": "met",
    "partial": "partial", "partially": "partial", "partially_met": "partial", "partially met": "partial",
    "0.5": "partial", "部分": "partial", "部分做到": "partial",
    "not_met": "not_met", "not met": "not_met", "notmet": "not_met", "no": "not_met", "false": "not_met",
    "0": "not_met", "unmet": "not_met", "没做到": "not_met", "未做到": "not_met",
    "na": "na", "n/a": "na", "not_applicable": "na", "not applicable": "na", "none": "na", "不适用": "na",
}
_THINK = re.compile(r"<think>.*?</think>", re.S)


class JudgeParseError(ValueError):
    pass


# ----------------------------------------------------------------------------- pure functions

def normalize_label(x) -> str:
    key = str(x).strip().lower().replace("-", "_") if not isinstance(x, bool) else str(x).lower()
    if key in _ALIASES:
        return _ALIASES[key]
    key2 = key.replace("_", " ")
    if key2 in _ALIASES:
        return _ALIASES[key2]
    raise JudgeParseError(f"unknown label {x!r}")


def label_value(label: str, partial_credit: float = 0.5) -> float:
    return {"met": 1.0, "partial": float(partial_credit), "not_met": 0.0, "na": 0.0}[label]


def aggregate(rubric: list[RubricItem], labels: list[str], partial_credit: float = 0.5) -> float:
    """Explicit aggregate: sum(points * value) / positive total, clipped to [0, 1]."""
    if len(rubric) != len(labels):
        raise ValueError(f"{len(rubric)} items but {len(labels)} labels")
    denom = positive_total(rubric)
    if denom <= 0:
        raise ValueError("rubric has no positive points")
    num = sum(it.points * label_value(lab, partial_credit) for it, lab in zip(rubric, labels))
    return min(1.0, max(0.0, num / denom))


def cached_tokens(usage: dict) -> int:
    """Cache-hit prompt tokens: DeepSeek reports prompt_cache_hit_tokens, OpenAI prompt_tokens_details.cached_tokens."""
    if usage.get("prompt_cache_hit_tokens") is not None:
        return int(usage["prompt_cache_hit_tokens"] or 0)
    return int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)


def holistic_reward(score: float) -> float:
    return (float(score) - 1.0) / 9.0


def parse_rubric_verdict(text: str, n_items: int) -> list[dict]:
    """-> list of {"label", "evidence", "reason"} in rubric order. Raises JudgeParseError."""
    try:
        obj = extract_json(text)
    except ValueError as e:
        raise JudgeParseError("no JSON object found") from e
    items = obj.get("items") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise JudgeParseError('expected {"items": [...]}')
    if not all(isinstance(it, dict) for it in items):
        raise JudgeParseError("every item must be an object")
    has_ids = all("id" in it for it in items)
    if not has_ids:
        if len(items) != n_items:
            raise JudgeParseError(f"expected {n_items} items, got {len(items)}")
        keyed = {i: it for i, it in enumerate(items, 1)}
    else:
        keyed = {}
        for it in items:
            try:
                k = int(str(it["id"]).strip().strip("[]"))
            except ValueError as e:
                raise JudgeParseError(f"bad id {it['id']!r}") from e
            if k in keyed:
                raise JudgeParseError(f"duplicate id {k}")
            keyed[k] = it
        want = set(range(1, n_items + 1))
        if set(keyed) != want:
            missing, extra = sorted(want - set(keyed)), sorted(set(keyed) - want)
            raise JudgeParseError(f"ids must be 1..{n_items}; missing {missing[:8]} extra {extra[:8]}")
    out = []
    for i in range(1, n_items + 1):
        it = keyed[i]
        if "label" not in it:
            raise JudgeParseError(f"item {i} has no label")
        out.append({"label": normalize_label(it["label"]), "evidence": str(it.get("evidence", "") or ""),
                    "reason": str(it.get("reason", "") or "")})
    return out


def parse_holistic_verdict(text: str) -> tuple[float, str]:
    try:
        obj = extract_json(text)
    except ValueError as e:
        raise JudgeParseError("no JSON object found") from e
    if not isinstance(obj, dict) or "score" not in obj:
        raise JudgeParseError('expected {"score": <1-10>}')
    try:
        score = float(obj["score"])
    except (TypeError, ValueError) as e:
        raise JudgeParseError(f"score is not a number: {obj['score']!r}") from e
    if not 1.0 <= score <= 10.0:
        raise JudgeParseError(f"score {score} outside 1-10")
    return score, str(obj.get("reason", obj.get("rationale", "")) or "")


def strip_think(text: str) -> str:
    text = _THINK.sub("", text)
    if "</think>" in text:              # an unclosed block that started in the prompt
        text = text.split("</think>", 1)[1]
    return text.strip()


def prompt_text(p) -> str:
    """TRL passes a string or a list of chat messages; the judge sees the last user turn."""
    if isinstance(p, str):
        return p
    users = [m.get("content", "") for m in p if m.get("role") == "user"]
    return users[-1] if users else (p[-1].get("content", "") if p else "")


def completion_text(c) -> str:
    if isinstance(c, str):
        return c
    return "".join(m.get("content", "") or "" for m in c if m.get("role", "assistant") == "assistant")


def render_rubric(rubric: list[RubricItem]) -> str:
    return "\n".join(T.RUBRIC_ITEM_LINE.format(id=i, points=it.points, criterion=it.criterion.strip())
                     for i, it in enumerate(rubric, 1))


def build_messages(kind: str, domain: str, prompt: str, response: str, rubric: list[RubricItem] | None) -> list[dict]:
    if kind == "holistic":
        return [{"role": "system", "content": T.HOLISTIC_JUDGE_SYSTEM.format(domain=domain)},
                {"role": "user", "content": T.HOLISTIC_JUDGE_USER.format(prompt=prompt, response=response)}]
    if kind == "rubric":
        return [{"role": "system", "content": T.RUBRIC_JUDGE_SYSTEM.format(domain=domain)},
                {"role": "user", "content": T.RUBRIC_JUDGE_USER.format(prompt=prompt, response=response, n=len(rubric),
                                                                         rubric=render_rubric(rubric))}]
    raise ValueError(f"unknown reward kind {kind!r}")


# ----------------------------------------------------------------------------- judge reward

@dataclass
class Verdict:
    reward: float | None
    status: str                      # ok | cached | parse_fail | error
    attempts: int = 0
    latency_s: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0           # part of prompt_tokens billed at the provider's cache-hit price
    completion_tokens: int = 0
    labels: list | None = None       # rubric kind: one label per item
    evidence: list | None = None
    score: float | None = None       # holistic kind: raw 1-10
    error: str = ""
    extra: dict = field(default_factory=dict)


class JsonlSink:
    """Thread-safe append-only JSONL writer (telemetry and cache share it)."""

    def __init__(self, path: str | None):
        self.path = path
        self.lock = threading.Lock()
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def write(self, obj: dict) -> None:
        if not self.path:
            return
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line)


class JudgeReward:
    """Callable reward for trl.GRPOTrainer (and for offline evaluation via score_many)."""

    def __init__(self, kind: str, backend, model: str, *, domain: str = "Chinese legal consultation",
                 partial_credit: float = 0.5, max_retries: int = 3, max_concurrency: int = 32,
                 temperature: float = 0.0, max_tokens: int | None = None, cache_path: str | None = None,
                 variant: str = "",
                 telemetry_path: str | None = None, price_in: float = 0.0, price_out: float = 0.0,
                 price_cached: float | None = None,
                 store_completions: bool = True, do_strip_think: bool = True, name: str | None = None):
        if kind not in ("holistic", "rubric"):
            raise ValueError(f"kind must be holistic or rubric, got {kind!r}")
        self.kind, self.backend, self.model, self.domain = kind, backend, model, domain
        self.partial_credit, self.max_retries = float(partial_credit), int(max_retries)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens or (2048 if kind == "rubric" else 256))
        self.price_in, self.price_out = float(price_in), float(price_out)
        self.price_cached = float(price_in if price_cached is None else price_cached)
        self.store_completions, self.do_strip_think = store_completions, do_strip_think
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(max_concurrency)), thread_name_prefix="judge")
        self.telemetry = JsonlSink(telemetry_path)
        self.cache_sink = JsonlSink(cache_path)
        self.cache: dict[str, dict] = {}
        self._load_cache(cache_path)
        self.lock = threading.Lock()
        self.counts = {"calls": 0, "scored": 0, "cached": 0, "parse_fail": 0, "error": 0, "none": 0,
                       "retries": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
                       "latency_s": 0.0}
        self.variant = variant                         # e.g. thinking on/off: part of the cache key
        self.served = collections.Counter()            # model names the endpoint reports (provenance check)
        self.__name__ = name or f"{kind}_judge"     # TRL logs rewards/<__name__>/mean

    # -- cache
    def _load_cache(self, path):
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        d = json.loads(line)
                        self.cache[d["k"]] = d["v"]

    def cache_key(self, prompt: str, response: str, rubric: list[RubricItem] | None) -> str:
        rub = [[it.criterion, it.points] for it in rubric] if (rubric and self.kind == "rubric") else None
        blob = json.dumps([T.JUDGE_TEMPLATE_VERSION, self.kind, self.model, self.variant, self.domain,
                           self.partial_credit, prompt, response, rub], ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    # -- one completion
    def _call(self, messages):
        if hasattr(self.backend, "complete_with_usage"):
            return self.backend.complete_with_usage(messages, model=self.model, temperature=self.temperature,
                                                    max_tokens=self.max_tokens)
        return self.backend.complete(messages, model=self.model, temperature=self.temperature,
                                     max_tokens=self.max_tokens), {}

    def score_one(self, prompt: str, response: str, rubric: list[RubricItem] | None = None) -> Verdict:
        if self.do_strip_think:
            response = strip_think(response)
        if self.kind == "rubric" and not rubric:
            raise ValueError("rubric reward needs a rubric for every sample")
        key = self.cache_key(prompt, response, rubric)
        hit = self.cache.get(key)
        if hit is not None:
            return Verdict(reward=hit["reward"], status="cached", labels=hit.get("labels"),
                           evidence=hit.get("evidence"), score=hit.get("score"))
        messages = build_messages(self.kind, self.domain, prompt, response, rubric)
        n = len(rubric) if self.kind == "rubric" else 0
        v = Verdict(reward=None, status="parse_fail")
        t0 = time.time()
        for attempt in range(self.max_retries + 1):
            v.attempts = attempt + 1
            try:
                reply, usage = self._call(messages)
            except Exception as e:                       # network / HTTP errors after the backend's own retries
                v.status, v.error = "error", f"{type(e).__name__}: {e}"[:300]
                continue
            v.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            v.cached_tokens += cached_tokens(usage)
            v.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            if usage.get("served_model"):
                with self.lock:
                    self.served[usage["served_model"]] += 1
            try:
                if self.kind == "rubric":
                    items = parse_rubric_verdict(reply, n)
                    v.labels = [it["label"] for it in items]
                    v.evidence = [it["evidence"] for it in items]
                    v.reward = aggregate(rubric, v.labels, self.partial_credit)
                else:
                    v.score, _ = parse_holistic_verdict(reply)
                    v.reward = holistic_reward(v.score)
                v.status, v.error = "ok", ""
                break
            except JudgeParseError as e:
                v.status, v.error = "parse_fail", str(e)[:300]
                hint = f", with exactly {n} items" if n else ""
                messages = messages[:2] + [{"role": "assistant", "content": reply[:4000]},
                                           {"role": "user", "content": T.JUDGE_RETRY_USER.format(error=e, n_hint=hint)}]
        v.latency_s = time.time() - t0
        if v.status == "ok":
            val = {"reward": v.reward, "labels": v.labels, "evidence": v.evidence, "score": v.score}
            with self.lock:
                self.cache[key] = val
            self.cache_sink.write({"k": key, "v": val})
        return v

    # -- batch (the TRL entry point)
    def score_many(self, prompts: list[str], responses: list[str], rubrics: list | None = None,
                   ids: list[str] | None = None, step: int = -1) -> list[Verdict]:
        """Judge concurrently; counts and telemetry are updated (evaluation uses this directly)."""
        rubrics = rubrics or [None] * len(prompts)
        futs = [self.pool.submit(self.score_one, p, r, rb) for p, r, rb in zip(prompts, responses, rubrics)]
        verdicts = [f.result() for f in futs]
        self._record(verdicts, ids or [""] * len(prompts), responses, step)
        return verdicts

    def __call__(self, prompts, completions, **kwargs) -> list[float | None]:
        # The policy sees a chat-templated prompt; the judge sees the raw question (dataset column `question`).
        ptexts = list(kwargs["question"]) if kwargs.get("question") else [prompt_text(p) for p in prompts]
        ctexts = [completion_text(c) for c in completions]
        if self.kind == "rubric":
            if "rubric" not in kwargs:
                raise ValueError("rubric reward needs a `rubric` column in the dataset")
            rubrics = [rubric_from_obj(r) for r in kwargs["rubric"]]
        else:
            rubrics = [None] * len(ptexts)
        ids = kwargs.get("id") or [""] * len(ptexts)
        state = kwargs.get("trainer_state")
        step = int(getattr(state, "global_step", -1)) if state is not None else int(kwargs.get("step", -1))
        verdicts = self.score_many(ptexts, ctexts, rubrics, ids=ids, step=step)
        log_metric = kwargs.get("log_metric")
        if callable(log_metric):
            for k, val in self.batch_metrics(verdicts).items():
                try:
                    log_metric(k, val)
                except Exception:
                    pass
        return [v.reward for v in verdicts]

    # -- bookkeeping
    def cost(self, v: Verdict) -> float:
        return self._cost(v.prompt_tokens, v.cached_tokens, v.completion_tokens)

    def _cost(self, prompt: int, cached: int, completion: int) -> float:
        return ((prompt - cached) * self.price_in + cached * self.price_cached + completion * self.price_out) / 1e6

    def _record(self, verdicts, ids, ctexts, step):
        now = time.time()
        with self.lock:
            for v in verdicts:
                c = self.counts
                c["calls"] += v.attempts
                c["retries"] += max(0, v.attempts - 1)
                c["prompt_tokens"] += v.prompt_tokens
                c["cached_tokens"] += v.cached_tokens
                c["completion_tokens"] += v.completion_tokens
                c["latency_s"] += v.latency_s
                if v.status == "cached":
                    c["cached"] += 1
                elif v.status == "ok":
                    c["scored"] += 1
                else:
                    c[v.status] += 1
                if v.reward is None:
                    c["none"] += 1
        for v, sid, text in zip(verdicts, ids, ctexts):
            rec = {"ts": round(now, 3), "step": step, "kind": self.kind, "judge": self.model,
                   "template": T.JUDGE_TEMPLATE_VERSION, "id": sid,
                   "completion_sha": hashlib.sha1(text.encode()).hexdigest()[:12], "n_chars": len(text),
                   "reward": v.reward, "status": v.status, "attempts": v.attempts, "latency_s": round(v.latency_s, 3),
                   "prompt_tokens": v.prompt_tokens, "cached_tokens": v.cached_tokens,
                   "completion_tokens": v.completion_tokens,
                   "cost_usd": round(self.cost(v), 6), "labels": v.labels, "score": v.score, "error": v.error}
            if self.store_completions:
                rec["completion"] = text
                rec["evidence"] = v.evidence
            self.telemetry.write(rec)

    def batch_metrics(self, verdicts: list[Verdict]) -> dict:
        n = max(1, len(verdicts))
        lat = [v.latency_s for v in verdicts if v.status not in ("cached",)]
        m = {
            "judge/none_frac": sum(v.reward is None for v in verdicts) / n,
            "judge/parse_fail_frac": sum(v.status == "parse_fail" for v in verdicts) / n,
            "judge/error_frac": sum(v.status == "error" for v in verdicts) / n,
            "judge/retry_frac": sum(v.attempts > 1 for v in verdicts) / n,
            "judge/cached_frac": sum(v.status == "cached" for v in verdicts) / n,
            "judge/latency_mean_s": (sum(lat) / len(lat)) if lat else 0.0,
            "judge/latency_max_s": max(lat) if lat else 0.0,
            "judge/prompt_tokens": float(sum(v.prompt_tokens for v in verdicts)),
            "judge/cached_tokens": float(sum(v.cached_tokens for v in verdicts)),
            "judge/completion_tokens": float(sum(v.completion_tokens for v in verdicts)),
            "judge/cost_usd": sum(self.cost(v) for v in verdicts),
        }
        labs = [lab for v in verdicts if v.labels for lab in v.labels]
        for lab in LABELS:
            if labs:
                m[f"judge/label_{lab}_frac"] = labs.count(lab) / len(labs)
        return m

    def summary(self) -> dict:
        with self.lock:
            c = dict(self.counts)
        judged = c["scored"] + c["parse_fail"] + c["error"]
        c["parse_success_rate"] = (c["scored"] / judged) if judged else None
        c["est_cost_usd"] = self._cost(c["prompt_tokens"], c["cached_tokens"], c["completion_tokens"])
        with self.lock:
            c["served_models"] = dict(self.served)
        return c

    def close(self):
        self.pool.shutdown(wait=True)


# ----------------------------------------------------------------------------- phase-1 helper kept for I7

def type_weights_from_agreement(agreement: dict, pair: str, floor: float = 0.0) -> dict:
    """Map per-type kappa (e.g. pair='judge:small_open vs expert_consensus') to weights max(kappa, floor)."""
    blk = agreement["kappa"][pair]
    return {t: max(v["kappa"], floor) for t, v in blk.items() if t != "all" and v.get("kappa") is not None}
