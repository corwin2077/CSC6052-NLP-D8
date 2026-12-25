"""R5: contrastive auto rubrics for the 256 training questions (same idea as phase 1's auto rubrics, D9).

    CUDA_VISIBLE_DEVICES=0 python3 rl.py rubrics all     # weak -> strong -> write -> audit -> attach
    python3 rl.py rubrics weak | strong | write | audit | attach      # single steps; each resumes where it stopped

For every training question:
  weak    the policy's own base model (M8 = Qwen3-1.7B) answers once, locally (temperature 0.7)
  strong  the strong answerer (DeepSeek V4 Pro) answers once
  write   M5 (DeepSeek V4 Pro, != M6) sees the question and both answers (A = strong, B = weak) and writes
          6-10 Chinese criteria with points (+1..+5, and 1-2 items -1..-5) and a D6 dimension
  audit   format statistics + 10 random rubrics (criteria only, no question text) -> runs/rl/results/rubric_audit.md
  attach  -> runs/rl/data/train_auto.jsonl (rubric_source = auto), the file the training config reads

Every M5 reply is validated (item count, integer points, at least one positive and one negative item, known
dimensions, no mention of "answer A/B" or a reference answer); invalid replies are re-asked up to 3 times, then
the question is reported. Files live in runs/rl/rubrics/ (gitignored).
"""
from __future__ import annotations

import collections
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from nlpr.llm import extract_json

from .. import templates as T
from .config import build_backend, get_dotted, load_config, project_path, runs_root
from .contract import TRAIN_SOURCES, RubricItem, Sample, read_samples, write_samples

LEAK = re.compile(r"(回答\s*[AB]|答案\s*[AB]|答复\s*[AB]|Answer\s*[AB]\b|参考答案|参考回答|较好的回答|较差的回答)", re.I)


def rdir() -> str:
    return os.path.join(runs_root(), "rl", "rubrics")


def questions(cfg) -> list[Sample]:
    return read_samples(project_path(cfg, get_dotted(cfg, "rubrics.questions", "runs/rl/data/train_placeholder.jsonl")),
                        TRAIN_SOURCES)


def _load(path) -> dict:
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    out[d["id"]] = d
    return out


def _append(path, obj, lock):
    with lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _client(cfg, alias):
    spec = cfg["judges"][alias]
    return build_backend(cfg, spec["backend"], spec.get("extra_body")), spec["model"]


def _call(backend, model, messages, max_tokens):
    if hasattr(backend, "complete_with_usage"):
        return backend.complete_with_usage(messages, model=model, temperature=0.0, max_tokens=max_tokens)
    return backend.complete(messages, model=model, temperature=0.0, max_tokens=max_tokens), {}


def validate_rubric(obj, cfg) -> list[RubricItem]:
    r = cfg["rubrics"]
    items = obj.get("items") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ValueError('expected {"items": [...]}')
    if not r["min_items"] <= len(items) <= r["max_items"]:
        raise ValueError(f"need {r['min_items']}-{r['max_items']} items, got {len(items)}")
    out = []
    for i, it in enumerate(items, 1):
        if not isinstance(it, dict) or not str(it.get("criterion", "")).strip():
            raise ValueError(f"item {i}: missing criterion")
        p = it.get("points")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or p != int(p) or p == 0 or abs(p) > 5:
            raise ValueError(f"item {i}: points must be a non-zero integer in -5..5, got {p!r}")
        if it.get("dimension") not in r["dimensions"]:
            raise ValueError(f"item {i}: dimension must be one of {r['dimensions']}")
        if LEAK.search(it["criterion"]):
            raise ValueError(f"item {i}: mentions answer A/B or a reference answer")
        out.append(RubricItem(it["criterion"].strip(), int(p), it["dimension"]))
    if not any(x.points > 0 for x in out) or not any(x.points < 0 for x in out):
        raise ValueError("need at least one positive and one negative item")
    if max(x.points for x in out) < 3:
        raise ValueError("at least one positive item should be worth 3 or more")
    return out


# ----------------------------------------------------------------------------- steps

def step_weak(cfg) -> int:
    from .evaluate import sample_one
    out = os.path.join(rdir(), "weak.jsonl")
    if os.path.exists(out):
        print(f"[skip] weak answers exist: {out}")
        return 0
    n = sample_one(cfg, cfg["policy"]["model"], "weak", out,
                   data_path=get_dotted(cfg, "rubrics.questions", "runs/rl/data/train_placeholder.jsonl"),
                   sources=TRAIN_SOURCES, k=1, temperature=0.7)
    print(f"[ok] {n} weak answers (base policy) -> {out}")
    return 0


def _pool_run(cfg, todo, fn, out_path, label):
    import threading
    lock = threading.Lock()
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=int(cfg["reward"].get("max_concurrency", 32))) as ex:
        for res in ex.map(fn, todo):
            if res.get("error"):
                fail += 1
            else:
                ok += 1
            _append(out_path, res, lock)
    print(f"[ok] {label}: {ok} done, {fail} failed -> {out_path}")
    return fail


def step_strong(cfg) -> int:
    os.makedirs(rdir(), exist_ok=True)
    out = os.path.join(rdir(), "strong.jsonl")
    done = {k for k, v in _load(out).items() if not v.get("error")}
    qs = [q for q in questions(cfg) if q.id not in done]
    backend, model = _client(cfg, cfg["rubrics"]["strong"])
    mt = int(cfg["rubrics"]["max_tokens_answer"])

    def one(q):
        t0 = time.time()
        try:
            text, usage = _call(backend, model, [{"role": "system", "content": T.POLICY_SYSTEM},
                                                 {"role": "user", "content": q.prompt}], mt)
            if not text.strip():
                raise ValueError("empty answer")
            return {"id": q.id, "model": model, "completion": text, "usage": usage, "latency_s": time.time() - t0}
        except Exception as e:
            return {"id": q.id, "model": model, "error": f"{type(e).__name__}: {e}"[:300]}
    if not qs:
        print("[skip] strong answers complete")
        return 0
    return _pool_run(cfg, qs, one, out, f"strong answers ({model})")


def step_write(cfg) -> int:
    out = os.path.join(rdir(), "auto.jsonl")
    done = {k for k, v in _load(out).items() if not v.get("error")}
    weak = _load(os.path.join(rdir(), "weak.jsonl"))
    strong = {k: v for k, v in _load(os.path.join(rdir(), "strong.jsonl")).items() if not v.get("error")}
    qs = [q for q in questions(cfg) if q.id not in done]
    missing = [q.id for q in qs if q.id not in weak or q.id not in strong]
    if missing:
        print(f"[FAIL] {len(missing)} questions lack a weak or strong answer, e.g. {missing[:5]}; run weak / strong first")
        return 1
    r = cfg["rubrics"]
    backend, model = _client(cfg, r["writer"])
    system = T.RL_RUBRIC_GEN_SYSTEM.format(domain=cfg["reward"].get("domain", ""), min_items=r["min_items"],
                                        max_items=r["max_items"], dims=", ".join(r["dimensions"]),
                                        knowledge=T.KNOWLEDGE_LEGAL)
    retries = int(cfg["reward"].get("max_retries", 3))

    def one(q):
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": T.RL_RUBRIC_GEN_USER.format(prompt=q.prompt, a=strong[q.id]["completion"],
                                                                     b=weak[q.id]["completion"])}]
        usage_all, err = [], ""
        for _ in range(retries + 1):
            reply = ""
            try:
                reply, usage = _call(backend, model, msgs, int(r["max_tokens_rubric"]))
                usage_all.append(usage)
                rubric = validate_rubric(extract_json(reply), cfg)
                return {"id": q.id, "model": model, "template": T.RL_RUBRIC_GEN_VERSION,
                        "rubric": [{"criterion": x.criterion, "points": x.points, "dimension": x.dimension}
                                   for x in rubric], "usage": usage_all}
            except Exception as e:
                err = f"{type(e).__name__}: {e}"[:300]
                msgs = msgs[:2] + [{"role": "assistant", "content": reply[:4000] or "(no reply)"},
                                   {"role": "user", "content": T.JUDGE_RETRY_USER.format(error=err, n_hint="")}]
        return {"id": q.id, "model": model, "error": err, "usage": usage_all}
    if not qs:
        print("[skip] auto rubrics complete")
        return 0
    return _pool_run(cfg, qs, one, out, f"auto rubrics ({model})")


def step_audit(cfg) -> int:
    auto = {k: v for k, v in _load(os.path.join(rdir(), "auto.jsonl")).items() if not v.get("error")}
    if not auto:
        print("[FAIL] no auto rubrics yet")
        return 1
    n_items = [len(v["rubric"]) for v in auto.values()]
    pts = collections.Counter(it["points"] for v in auto.values() for it in v["rubric"])
    dims = collections.Counter(it["dimension"] for v in auto.values() for it in v["rubric"])
    neg = sum(any(it["points"] < 0 for it in v["rubric"]) for v in auto.values())
    rng = random.Random(int(cfg["project"]["seed"]))
    pick = rng.sample(sorted(auto), min(10, len(auto)))
    res = project_path(cfg, get_dotted(cfg, "project.results_dir", "runs/rl/results"))
    os.makedirs(res, exist_ok=True)
    path = os.path.join(res, "rubric_audit.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Auto rubrics (R5): format audit\n\nWriter: {next(iter(auto.values()))['model']}, "
                f"template {T.RL_RUBRIC_GEN_VERSION}. {len(auto)} rubrics. Criteria only, no question text.\n\n")
        f.write(f"- items per rubric: min {min(n_items)}, median {sorted(n_items)[len(n_items) // 2]}, max {max(n_items)}\n")
        f.write(f"- rubrics with a negative item: {neg}/{len(auto)}\n")
        f.write(f"- points: {dict(sorted(pts.items()))}\n- dimensions: {dict(dims)}\n\n")
        f.write("Read each sample and check: one requirement per item; specific to its question; no hint about "
                "which answer was better; points sensible.\n\n")
        for k in pick:
            f.write(f"## {k}\n\n| # | points | dimension | criterion |\n|---|---|---|---|\n")
            for i, it in enumerate(auto[k]["rubric"], 1):
                f.write(f"| {i} | {it['points']:+d} | {it['dimension']} | {it['criterion']} |\n")
            f.write("\n")
    print(f"[ok] {len(auto)} rubrics; items min/med/max {min(n_items)}/{sorted(n_items)[len(n_items) // 2]}/"
          f"{max(n_items)}; negative items in {neg}; audit -> {path}")
    return 0


def step_attach(cfg) -> int:
    from .data import attach
    auto = {k: v for k, v in _load(os.path.join(rdir(), "auto.jsonl")).items() if not v.get("error")}
    qs = questions(cfg)
    missing = [q.id for q in qs if q.id not in auto]
    tolerated = max(5, int(0.02 * len(qs)))       # a few questions whose rubric never validated are dropped
    if len(missing) > tolerated:
        print(f"[FAIL] {len(missing)} questions have no valid rubric (more than {tolerated}), e.g. {missing[:5]}; "
              f"rerun `rubrics write`")
        return 1
    tmp = os.path.join(rdir(), "auto.attach.jsonl")
    with open(tmp, "w", encoding="utf-8") as f:
        for q in qs:
            if q.id in auto:
                f.write(json.dumps({"id": q.id, "rubric": auto[q.id]["rubric"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(rdir(), "dropped.json"), "w", encoding="utf-8") as f:
        json.dump({"dropped_ids": missing, "reason": "no rubric passed validation after retries"}, f)
    out = project_path(cfg, "runs/rl/data/train_auto.jsonl")
    n = attach(project_path(cfg, get_dotted(cfg, "rubrics.questions", "runs/rl/data/train_placeholder.jsonl")),
               tmp, "auto", out, drop=tuple(missing))
    print(f"[ok] {n} training questions with auto rubrics -> {out}" +
          (f" ({len(missing)} dropped, no valid rubric: {missing})" if missing else ""))
    return 0


def ledger_record(cfg, label: str, started: str) -> None:
    """One RunRecord for the R5 API spend (invariant 2)."""
    from nlpr.ledger import Ledger, now
    from nlpr.schemas import RunRecord
    calls = tokens_in = tokens_out = 0
    for name in ({"strong": "strong.jsonl", "write": "auto.jsonl"}[label],):     # this step's file only
        for v in _load(os.path.join(rdir(), name)).values():
            us = v.get("usage") or []
            for u in (us if isinstance(us, list) else [us]):
                calls += 1
                tokens_in += int(u.get("prompt_tokens", 0) or 0)
                tokens_out += int(u.get("completion_tokens", 0) or 0)
    pr = cfg.get("prices", {}).get(cfg["rubrics"]["writer" if label == "write" else "strong"], {})
    cost = (tokens_in * pr.get("input_per_m", 0) + tokens_out * pr.get("output_per_m", 0)) / 1e6
    Ledger(project_path(cfg, cfg["project"]["ledger"])).append(RunRecord(
        run_id=f"rubrics-{started}", project="D8", stage="rubric_gen", condition="auto", seed=0,
        api_calls=calls, api_cost_usd=cost, started=started, finished=now(),
        notes=f"{label}; tokens in {tokens_in} out {tokens_out}"))
    print(f"[ok] ledger: {calls} calls, about {cost:.2f} USD (list price)")


def main(argv=None) -> int:
    import argparse
    import datetime as dt
    ap = argparse.ArgumentParser(description="R5 auto rubrics")
    ap.add_argument("step", choices=["weak", "strong", "write", "audit", "attach", "all"])
    ap.add_argument("--profile", default="")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    cfg = load_config("rubric", profile=a.profile or None, overrides=a.set)
    os.makedirs(rdir(), exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    steps = ["weak", "strong", "write", "audit", "attach"] if a.step == "all" else [a.step]
    fns = {"weak": step_weak, "strong": step_strong, "write": step_write, "audit": step_audit, "attach": step_attach}
    tolerated = max(5, int(0.02 * len(questions(cfg))))
    for s in steps:
        rc = fns[s](cfg)
        if s == "write" and a.step == "all" and 0 < rc <= tolerated:
            print(f"[warn] {rc} questions still have no valid rubric (<= {tolerated} tolerated); attach drops them")
            rc = 0
        if s in ("strong", "write"):
            ledger_record(cfg, s, started)
        if rc:
            print(f"[FAIL] step {s} exited {rc}" + ("; rerun the same command to retry the failed ones"
                                                     if s in ("strong", "write") else ""))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
