"""R4: check the real judges before any training. Run from the D8 project dir (no GPU needed).

    python3 rl.py judge-check                      # connectivity: one call per judge alias, prints reply, usage, latency
    python3 rl.py judge-check --load 64            # + 64 concurrent rubric judgments (R4 pass: >= 98% parsed, < 60 s)
    python3 rl.py judge-check --telemetry runs/rl/smoke-rubric-s0/telemetry/train_fake_rubric.jsonl
                                                   # + re-judge the smoke run's real policy answers, 8 per question,
                                                   #   with the real training judge: does the reward differ within a group?

Thinking mode must be off for the judges: the check fails if a reply reports reasoning tokens.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time

from .config import build_reward, load_config, project_path
from .contract import EVAL_SOURCES, TRAIN_SOURCES, read_samples

ANSWER = ("根据《劳动合同法》第三十条和第八十五条，用人单位应当按时足额支付劳动报酬；拖欠工资的，劳动者可以向劳动"
          "监察部门投诉，或者申请劳动仲裁要求支付工资及赔偿金。建议先保存劳动合同、工资条、考勤记录和聊天记录等证据，"
          "书面催告公司付款；协商不成，在一年的仲裁时效内向用人单位所在地的劳动争议仲裁委员会申请仲裁。")


def _reasoning_tokens(usage: dict) -> int:
    d = usage.get("completion_tokens_details") or {}
    return int(d.get("reasoning_tokens", 0) or 0)


SERVED: dict[str, str] = {}      # alias -> model name reported by the endpoint


def _probe(cfg, alias: str, kind: str, sample) -> bool:
    rf = build_reward(cfg, None, judge=alias, kind=kind, tag="check")
    rf.cache = {}                              # always a live call
    rf.cache_sink.path = None
    t0 = time.time()
    raw = {}
    orig = rf._call

    def spy(messages):
        out = orig(messages)
        raw["reply"], raw["usage"] = out
        return out
    rf._call = spy
    v = rf.score_one(sample.prompt, ANSWER, sample.rubric if kind == "rubric" else None)
    rf.close()
    usage = raw.get("usage") or {}
    rt = _reasoning_tokens(usage)
    SERVED[alias] = str(usage.get("served_model", "") or "")
    js = cfg["judges"][alias]
    thinking = js.get("backend") != "fake" and ((js.get("extra_body") or {}).get("thinking") or {}).get("type") == "enabled"
    ok = v.status == "ok" and ((rt > 0) if thinking else (rt == 0))
    print(f"[{'ok' if ok else 'FAIL'}] {alias} ({rf.model} -> served {SERVED[alias] or '?'}, {kind}): status {v.status}, reward "
          f"{None if v.reward is None else round(v.reward, 3)}, {time.time() - t0:.1f} s, attempts {v.attempts}, "
          f"tokens in {v.prompt_tokens} (cached {v.cached_tokens}) out {v.completion_tokens}, reasoning {rt}")
    if v.status != "ok":
        print(f"       error: {v.error}\n       reply: {str(raw.get('reply', ''))[:300]!r}")
    if rt and not thinking:
        print("       thinking is ON for this judge: set extra_body = { thinking = { type = \"disabled\" } }")
    if thinking and not rt:
        print("       this judge is configured with thinking, but the reply carried no reasoning tokens")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R4 judge check")
    ap.add_argument("--judges", default="train_judge,quality_judge,rubric_writer")
    ap.add_argument("--load", type=int, default=0, help="N concurrent rubric judgments with the training judge")
    ap.add_argument("--telemetry", default="", help="smoke-run telemetry with real policy answers")
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    cfg = load_config("rubric", overrides=a.set)
    key_env = cfg["backends"][cfg["judges"]["train_judge"]["backend"]].get("api_key_env", "")
    if key_env and not os.environ.get(key_env):
        print(f"[FAIL] {key_env} is not set (source /ai/data/nlp/D8/env.sh after writing the key file)")
        return 1
    ev_path = project_path(cfg, cfg["data"]["eval"])
    sample = read_samples(ev_path, EVAL_SOURCES)[0] if os.path.exists(ev_path) else None
    if sample is None:
        print(f"[FAIL] build the data first: {ev_path}")
        return 1
    ok = True
    for alias in [x.strip() for x in a.judges.split(",") if x.strip()]:
        if alias == "rubric_writer":
            ok &= _probe(cfg, alias, "holistic", sample)       # connectivity only; it writes rubrics, not scores
        elif alias == "quality_judge":
            ok &= _probe(cfg, alias, "holistic", sample)
        else:
            ok &= _probe(cfg, alias, "rubric", sample) and _probe(cfg, alias, "holistic", sample)

    tj, qj = SERVED.get("train_judge"), SERVED.get("quality_judge")
    if tj and qj and tj == qj and cfg["judges"]["train_judge"]["model"] != cfg["judges"]["quality_judge"]["model"]:
        ok = False
        print(f"[FAIL] quality_judge is meant to be a different model from train_judge, but the endpoint served both "
              f"with {tj!r} (the provider is routing one name to the other); M9 would not be independent")

    if a.load:
        rf = build_reward(cfg, None, kind="rubric", tag="check")
        rf.cache, rf.cache_sink.path = {}, None
        t0 = time.time()
        vs = rf.score_many([sample.prompt] * a.load, [ANSWER + f"（{i}）" for i in range(a.load)],
                           [sample.rubric] * a.load)
        wall = time.time() - t0
        parsed = sum(v.status == "ok" for v in vs) / len(vs)
        lat = sorted(v.latency_s for v in vs)
        s = rf.summary()
        good = parsed >= 0.98 and wall < 60
        ok &= good
        print(f"[{'ok' if good else 'FAIL'}] load {a.load}: wall {wall:.1f} s, parsed {parsed:.1%}, latency median "
              f"{lat[len(lat) // 2]:.1f} s max {lat[-1]:.1f} s, cost {s['est_cost_usd']:.4f} USD "
              f"(R4 pass: parsed >= 98% and wall < 60 s)")
        rf.close()

    if a.telemetry:
        train = {x.id: x for x in read_samples(project_path(cfg, cfg["data"]["train"]), TRAIN_SOURCES)} \
            if os.path.exists(project_path(cfg, cfg["data"]["train"])) else {}
        if not train:
            print("[warn] training data with auto rubrics not built yet; using placeholder rubrics")
            train = {x.id: x for x in read_samples(project_path(cfg, "runs/rl/data/train_placeholder.jsonl"),
                                                   TRAIN_SOURCES)}
        groups = collections.defaultdict(list)
        with open(project_path(cfg, a.telemetry), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("completion") is not None and r["id"] in train and r.get("step", 0) <= 1:
                    groups[(r["step"], r["id"])].append(r["completion"])
        picked = [(k, v[:8]) for k, v in sorted(groups.items()) if len(v) >= 8][:a.groups]
        rf = build_reward(cfg, None, kind="rubric", tag="check")
        hf = build_reward(cfg, None, kind="holistic", tag="check")
        flat_r, flat_h = [], []
        for (step, sid), comps in picked:
            q = train[sid]
            rv = [v.reward for v in rf.score_many([q.prompt] * len(comps), comps, [q.rubric] * len(comps))]
            hv = [v.reward for v in hf.score_many([q.prompt] * len(comps), comps)]
            flat_r.append(rv)
            flat_h.append(hv)
            print(f"       {sid}: rubric {[None if x is None else round(x, 2) for x in rv]} | "
                  f"holistic {[None if x is None else round(x, 2) for x in hv]}")
        for name, rows in (("rubric", flat_r), ("holistic", flat_h)):
            stds = [statistics.pstdev([x for x in r if x is not None]) for r in rows if sum(x is not None for x in r) > 1]
            zero = sum(s < 1e-9 for s in stds)
            print(f"[{'ok' if stds and zero < len(stds) else 'FAIL'}] {name}: {len(rows)} groups, mean within-group "
                  f"std {statistics.mean(stds) if stds else 0:.3f}, groups with no spread {zero}")
        rf.close()
        hf.close()
    print("[ok] judges ready" if ok else "[FAIL] see above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
