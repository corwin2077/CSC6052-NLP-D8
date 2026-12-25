"""Model-calling stages. Each stage: read inputs -> call models -> write JSONL -> append a ledger line."""
from __future__ import annotations

import csv
import hashlib
import os
import random
import time

from nlpr import io
from nlpr.ledger import Ledger, config_hash, now
from nlpr.llm import extract_json
from nlpr.schemas import CRITERION_TYPES, Criterion, Judgment, Prompt, Response, RunRecord

from . import templates as T
from .config import Config


# ---------- helpers ----------

def _ledger(cfg: Config) -> Ledger:
    return Ledger(cfg.path("ledger.jsonl"))


def _log(cfg: Config, stage: str, condition: str, calls_before: int, t0: float, notes: str = ""):
    _ledger(cfg).append(RunRecord(
        run_id=f"d8-{stage}-{condition}-{int(t0)}", project="D8", stage=stage, condition=condition,
        seed=cfg.seed, api_calls=cfg.real_calls() - calls_before, started=now(), finished=now(),
        config_hash=config_hash(cfg.raw), notes=notes))


def _chat(ep, system: str, user: str, max_tokens: int = 1024, temperature: float = 0.0) -> str:
    return ep.backend.complete([{"role": "system", "content": system}, {"role": "user", "content": user}],
                               model=ep.model, temperature=temperature, max_tokens=max_tokens)


def load_prompts(cfg: Config) -> list[Prompt]:
    return io.read_jsonl(os.path.join(cfg.data_dir, "prompts.jsonl"), Prompt)


def blinded_id(model: str, prompt_id: str, salt: int) -> str:
    return "r" + hashlib.sha1(f"{salt}|{model}|{prompt_id}".encode()).hexdigest()[:10]


def _label(v) -> bool | None:
    v = str(v).strip().lower()
    return True if v in ("yes", "y", "1", "true") else False if v in ("no", "n", "0", "false") else None


# ---------- stage: generate ----------

def generate(cfg: Config) -> str:
    t0, c0 = time.time(), cfg.real_calls()
    prompts = load_prompts(cfg)
    out = []
    for ep in cfg.endpoints("responders"):
        for p in prompts:
            text = _chat(ep, T.GENERATE_SYSTEM, p.text, max_tokens=int(cfg.get("generation", "max_tokens", 1500)),
                         temperature=float(cfg.get("generation", "temperature", 0.7)))
            out.append(Response(id=blinded_id(ep.alias, p.id, cfg.seed), prompt_id=p.id, model=ep.alias, text=text))
    path = cfg.path("responses.jsonl")
    io.write_jsonl(path, out)
    _log(cfg, "generate", "responders", c0, t0, f"{len(out)} responses")
    return path


# ---------- stage: hand rubrics (import) ----------

def import_hand_rubrics(cfg: Config) -> str:
    """data/rubrics_hand.csv columns: prompt_id, text, weight, ctype (one row per criterion)."""
    src = os.path.join(cfg.data_dir, "rubrics_hand.csv")
    out, count = [], {}
    with open(src, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ctype = row.get("ctype", "other").strip() or "other"
            if ctype not in CRITERION_TYPES:
                raise ValueError(f"{src}: unknown ctype {ctype!r}; allowed {CRITERION_TYPES}")
            pid = row["prompt_id"].strip()
            count[pid] = count.get(pid, 0) + 1
            out.append(Criterion(id=f"h-{pid}-{count[pid]}", prompt_id=pid, text=row["text"].strip(),
                                 weight=float(row.get("weight") or 1), ctype=ctype, source="hand"))
    known = {p.id for p in load_prompts(cfg)}
    missing = known - set(count)
    if missing:
        raise ValueError(f"no hand criteria for prompts: {sorted(missing)}")
    path = cfg.path("criteria_hand.jsonl")
    io.write_jsonl(path, out)
    return path


# ---------- stage: auto rubrics (contrastive generation) ----------

def generate_auto_rubrics(cfg: Config) -> str:
    t0, c0 = time.time(), cfg.real_calls()
    ep = cfg.endpoint("judges", cfg.get("rubric_generation", "generator"))
    k = int(cfg.get("rubric_generation", "k", 8))
    rng = random.Random(cfg.seed)
    responses = io.read_jsonl(cfg.path("responses.jsonl"), Response)
    by_prompt: dict = {}
    for r in responses:
        by_prompt.setdefault(r.prompt_id, []).append(r)
    out = []
    for p in load_prompts(cfg):
        cands = list(by_prompt.get(p.id, []))
        rng.shuffle(cands)  # no order cue about which model wrote what
        cand_txt = "\n\n".join(f"[{chr(65 + i)}]\n{r.text}" for i, r in enumerate(cands))
        reply = _chat(ep, T.RUBRIC_GEN_SYSTEM.format(domain=cfg.domain, k=k, types=", ".join(CRITERION_TYPES)),
                      T.RUBRIC_GEN_USER.format(prompt=p.text, candidates=cand_txt), max_tokens=1500)
        items = extract_json(reply)
        for i, it in enumerate(items[:k], 1):
            ctype = it.get("ctype", "other") if it.get("ctype") in CRITERION_TYPES else "other"
            out.append(Criterion(id=f"a-{p.id}-{i}", prompt_id=p.id, text=str(it["text"]),
                                 weight=float(it.get("weight", 1)), ctype=ctype, source="auto"))
    path = cfg.path("criteria_auto.jsonl")
    io.write_jsonl(path, out)
    _log(cfg, "rubrics_auto", ep.alias, c0, t0)
    return path


# ---------- judging ----------

def _criteria(cfg: Config, source: str) -> dict:
    by_prompt: dict = {}
    for c in io.read_jsonl(cfg.path(f"criteria_{source}.jsonl"), Criterion):
        by_prompt.setdefault(c.prompt_id, []).append(c)
    return by_prompt


def _judge_criteria(cfg, ep, config_name, responses, prompts, crits) -> list[Judgment]:
    out = []
    for r in responses:
        for c in crits.get(r.prompt_id, []):
            reply = _chat(ep, T.CRITERION_SYSTEM.format(domain=cfg.domain),
                          T.CRITERION_USER.format(prompt=prompts[r.prompt_id].text, response=r.text, criterion=c.text),
                          max_tokens=400)
            try:
                d = extract_json(reply)
                lab, rat, quote = _label(d.get("label")), str(d.get("rationale", "")), str(d.get("quote", ""))
            except ValueError:
                lab, rat, quote = None, "UNPARSEABLE: " + reply[:200], ""
            out.append(Judgment(response_id=r.id, judge=ep.alias, config=config_name, criterion_id=c.id,
                                label=lab, rationale=rat, meta={"quote": quote}))
    return out


def judge(cfg: Config) -> str:
    """Every judge in [judges] x three configs: holistic, rubric_hand, rubric_auto."""
    t0, c0 = time.time(), cfg.real_calls()
    responses = io.read_jsonl(cfg.path("responses.jsonl"), Response)
    prompts = {p.id: p for p in load_prompts(cfg)}
    hand, auto = _criteria(cfg, "hand"), _criteria(cfg, "auto")
    out = []
    for ep in cfg.endpoints("judges"):
        for r in responses:
            reply = _chat(ep, T.HOLISTIC_SYSTEM.format(domain=cfg.domain),
                          T.HOLISTIC_USER.format(prompt=prompts[r.prompt_id].text, response=r.text), max_tokens=300)
            try:
                d = extract_json(reply)
                score, rat = float(d["score"]), str(d.get("rationale", ""))
            except (ValueError, KeyError, TypeError):
                score, rat = None, "UNPARSEABLE: " + reply[:200]
            out.append(Judgment(response_id=r.id, judge=ep.alias, config="holistic", score=score, rationale=rat))
        out += _judge_criteria(cfg, ep, "rubric_hand", responses, prompts, hand)
        out += _judge_criteria(cfg, ep, "rubric_auto", responses, prompts, auto)
    path = cfg.path("judgments_judges.jsonl")
    io.write_jsonl(path, out)
    _log(cfg, "judge", "judges", c0, t0, f"{len(out)} judgments")
    return path


def panel(cfg: Config) -> str:
    """AI panel (cross-family models) labels every hand and auto criterion. Config name 'panel'."""
    t0, c0 = time.time(), cfg.real_calls()
    responses = io.read_jsonl(cfg.path("responses.jsonl"), Response)
    prompts = {p.id: p for p in load_prompts(cfg)}
    crits = _criteria(cfg, "hand")
    for pid, cs in _criteria(cfg, "auto").items():
        crits.setdefault(pid, []).extend(cs)
    out = []
    for ep in cfg.endpoints("panel"):
        out += _judge_criteria(cfg, ep, "panel", responses, prompts, crits)
    path = cfg.path("judgments_panel.jsonl")
    io.write_jsonl(path, out)
    _log(cfg, "panel", "panel", c0, t0, f"{len(out)} judgments")
    return path
