"""Phase-1 analysis: how well do judges agree with experts? Writes results/agreement.{json,md}.

Units and caveats
- Criterion-level kappa is pooled over (response, criterion) items, overall and per criterion type.
  Per single criterion there are only as many items as responders (e.g. 4), so single-criterion
  reliability is reported as disagreement counts, not kappa.
- Confidence intervals: cluster bootstrap over responses (items of one response move together).
"""
from __future__ import annotations

import json
import math
import os
import random
from collections import defaultdict

from nlpr import io, stats
from nlpr.ledger import Ledger
from nlpr.schemas import Criterion, Judgment, Response

from .config import Config


def _load(cfg: Config):
    responses = io.read_jsonl(cfg.path("responses.jsonl"), Response)
    crit = {c.id: c for src in ("hand", "auto") for c in io.read_jsonl(cfg.path(f"criteria_{src}.jsonl"), Criterion)}
    js = []
    for name in ("judgments_judges.jsonl", "judgments_panel.jsonl", "judgments_experts.jsonl"):
        p = cfg.path(name)
        if os.path.exists(p):
            js += io.read_jsonl(p, Judgment)
    return responses, crit, js


def _cluster_kappa_ci(items, n_boot, seed):
    """items: list of (response_id, a, b). Returns (kappa, lo, hi, n)."""
    if not items:
        return {"kappa": None, "lo": None, "hi": None, "n": 0}
    by_r = defaultdict(list)
    for rid, a, b in items:
        by_r[rid].append((a, b))
    rids = list(by_r)

    def k_of(sample_rids):
        pairs = [p for r in sample_rids for p in by_r[r]]
        return stats.cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])

    point = k_of(rids)
    rng, vals = random.Random(seed), []
    for _ in range(n_boot):
        v = k_of([rids[rng.randrange(len(rids))] for _ in rids])
        if not math.isnan(v):
            vals.append(v)
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))] if vals else None
    hi = vals[int(0.975 * (len(vals) - 1))] if vals else None
    return {"kappa": None if math.isnan(point) else round(point, 4), "lo": lo and round(lo, 4),
            "hi": hi and round(hi, 4), "n": len(items)}


def _pairs(la: dict, lb: dict, keys) -> list:
    return [(k[0], la[k], lb[k]) for k in keys if la.get(k) is not None and lb.get(k) is not None]


def run(cfg: Config) -> dict:
    n_boot = int(cfg.get("analysis", "n_boot", 1000))
    thr = float(cfg.get("analysis", "panel_kappa_threshold", 0.6))
    ratio = float(cfg.get("analysis", "panel_vs_expert_ceiling_ratio", 0.8))
    responses, crit, js = _load(cfg)
    resp = {r.id: r for r in responses}
    experts = cfg.get("annotation", "experts", ["expert_1", "expert_2"])
    judges = [ep for ep in cfg.raw.get("judges", {})]
    panel = [ep for ep in cfg.raw.get("panel", {})]

    # label tables: (rater) -> {(response_id, criterion_id): bool}
    lab = defaultdict(dict)
    holo = defaultdict(dict)  # rater -> {response_id: score}
    for j in js:
        if j.criterion_id is None:
            if j.score is not None:
                holo[(j.judge, j.config)][j.response_id] = j.score
        else:
            lab[(j.judge, j.config)][(j.response_id, j.criterion_id)] = j.label

    hand_keys = sorted({k for (who, conf), d in lab.items() if conf == "expert" for k in d})
    # panel majority
    pm = {}
    for k in {k for p in panel for k in lab[(p, "panel")]}:
        votes = [lab[(p, "panel")].get(k) for p in panel]
        votes = [v for v in votes if v is not None]
        yes = sum(votes)
        pm[k] = None if not votes or yes * 2 == len(votes) else yes * 2 > len(votes)
    lab[("panel_majority", "panel")] = pm
    # expert consensus where experts agree
    cons = {}
    for k in hand_keys:
        vs = [lab[(e, "expert")].get(k) for e in experts]
        if all(v is not None for v in vs) and len(set(vs)) == 1:
            cons[k] = vs[0]
    lab[("expert_consensus", "expert")] = cons

    raters = {f"expert:{e}": (e, "expert") for e in experts}
    raters.update({f"judge:{j}": (j, "rubric_hand") for j in judges})
    raters.update({f"panel:{p}": (p, "panel") for p in panel})
    raters["panel:majority"] = ("panel_majority", "panel")

    def kappa_block(a, b, keys):
        out = {"all": _cluster_kappa_ci(_pairs(lab[a], lab[b], keys), n_boot, cfg.seed)}
        by_t = defaultdict(list)
        for k in keys:
            by_t[crit[k[1]].ctype].append(k)
        for t, ks in sorted(by_t.items()):
            out[t] = _cluster_kappa_ci(_pairs(lab[a], lab[b], ks), n_boot, cfg.seed)
        return out

    res = {"n_responses": len(responses), "n_hand_items_labelled": len(hand_keys), "kappa": {}}
    if len(experts) >= 2:
        res["kappa"]["expert_vs_expert (ceiling)"] = kappa_block((experts[0], "expert"), (experts[1], "expert"), hand_keys)
    for name, rk in raters.items():
        if name.startswith("expert:"):
            continue
        for e in experts:
            res["kappa"][f"{name} vs expert:{e}"] = kappa_block(rk, (e, "expert"), hand_keys)
        res["kappa"][f"{name} vs expert_consensus"] = kappa_block(rk, ("expert_consensus", "expert"), sorted(cons))

    # response-level scores
    def pass_rate(rater, source):
        out = {}
        for r in responses:
            cs = [c for c in crit.values() if c.prompt_id == r.prompt_id and c.source == source]
            num = den = 0.0
            for c in cs:
                v = lab[rater].get((r.id, c.id))
                if v is not None:
                    num += c.weight * v
                    den += c.weight
            if den:
                out[r.id] = num / den
        return out

    ref = {}
    for r in responses:
        s = [holo[(e, "expert")][r.id] for e in experts if r.id in holo[(e, "expert")]]
        if s:
            ref[r.id] = sum(s) / len(s)
    systems = {}
    for j in judges:
        systems[f"{j}:holistic"] = holo[(j, "holistic")]
        systems[f"{j}:rubric_hand"] = pass_rate((j, "rubric_hand"), "hand")
        systems[f"{j}:rubric_auto"] = pass_rate((j, "rubric_auto"), "auto")
    systems["panel_majority:rubric_hand"] = pass_rate(("panel_majority", "panel"), "hand")
    for e in experts:
        systems[f"{e}:rubric_hand"] = pass_rate((e, "expert"), "hand")

    res["spearman_vs_expert_holistic"] = {}
    for name, sc in systems.items():
        ids = [i for i in ref if i in sc]
        if len(ids) < 3:
            continue
        p, lo, hi = stats.bootstrap_ci(lambda xs: stats.spearman([sc[i] for i in xs], [ref[i] for i in xs]),
                                       ids, n_boot=n_boot, seed=cfg.seed)
        res["spearman_vs_expert_holistic"][name] = {"rho": round(p, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(ids)}

    # model discrimination
    models = sorted({r.model for r in responses})
    disc = {}
    for name, sc in list(systems.items()) + [("experts:holistic", ref)]:
        means = {}
        for m in models:
            v = [sc[r.id] for r in responses if r.model == m and r.id in sc]
            if v:
                means[m] = round(sum(v) / len(v), 4)
        disc[name] = means
    exp_rank = disc["experts:holistic"]
    res["model_means"] = disc
    res["model_rank_spearman_vs_experts"] = {
        n: round(stats.spearman([d[m] for m in models if m in d and m in exp_rank],
                                [exp_rank[m] for m in models if m in d and m in exp_rank]), 4)
        for n, d in disc.items() if n != "experts:holistic" and len(d) >= 3 and len(exp_rank) >= 3}

    # per-criterion disagreement list (hand criteria)
    flags = []
    for cid, c in crit.items():
        if c.source != "hand":
            continue
        keys = [k for k in hand_keys if k[1] == cid]
        exp_dis = sum(1 for k in keys if len({lab[(e, "expert")].get(k) for e in experts} - {None}) > 1)
        judge_dis = {j: sum(1 for k in keys if k in cons and lab[(j, "rubric_hand")].get(k) not in (None, cons[k]))
                     for j in judges}
        n_cons = sum(1 for k in keys if k in cons)
        bad = (n_cons and any(v * 2 >= n_cons for v in judge_dis.values() if v)) or (keys and exp_dis * 2 >= len(keys))
        if bad:
            flags.append({"criterion_id": cid, "prompt_id": c.prompt_id, "ctype": c.ctype, "text": c.text,
                          "n_items": len(keys), "expert_disagreements": exp_dis, "judge_disagreements_vs_consensus": judge_dis})
    res["inconsistent_criteria"] = sorted(flags, key=lambda f: -max(list(f["judge_disagreements_vs_consensus"].values()) + [f["expert_disagreements"]]))

    # decision gate G2
    pk = [res["kappa"].get(f"panel:majority vs expert:{e}", {}).get("all", {}).get("kappa") for e in experts]
    pk = [x for x in pk if x is not None]
    ceil = res["kappa"].get("expert_vs_expert (ceiling)", {}).get("all", {}).get("kappa")
    mean_pk = sum(pk) / len(pk) if pk else None
    passed = mean_pk is not None and (mean_pk >= thr or (ceil is not None and ceil > 0 and mean_pk >= ratio * ceil))
    res["gate_G2_panel_as_gold"] = {"panel_vs_expert_kappa_mean": mean_pk, "expert_ceiling": ceil,
                                    "threshold": thr, "ceiling_ratio": ratio, "passed": bool(passed)}
    res["ledger_totals"] = Ledger(cfg.path("ledger.jsonl")).totals("stage")

    os.makedirs(cfg.results_dir, exist_ok=True)
    with open(os.path.join(cfg.results_dir, "agreement.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(os.path.join(cfg.results_dir, "agreement.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(res))
    return res


def _fmt(b):
    if not b or b.get("kappa") is None:
        return "—"
    lo, hi = b.get("lo"), b.get("hi")
    return f"{b['kappa']:.2f} [{lo:.2f}, {hi:.2f}] (n={b['n']})" if lo is not None else f"{b['kappa']:.2f} (n={b['n']})"


def to_markdown(res: dict) -> str:
    L = ["# D8 phase 1: judge-expert agreement", "",
         f"Responses: {res['n_responses']} · labelled (response, hand criterion) items: {res['n_hand_items_labelled']}", "",
         "## Criterion-level Cohen's kappa (95% cluster-bootstrap CI)", ""]
    types = sorted({t for blk in res["kappa"].values() for t in blk if t != "all"})
    if res["n_hand_items_labelled"] == 0:
        L.append("> No expert labels imported yet: run `import-annotation` after experts fill the CSVs.\n")
    L.append("| pair | all |" + "".join(f" {t} |" for t in types))
    L.append("|---|---|" + "---|" * len(types))
    for name, blk in res["kappa"].items():
        L.append(f"| {name} | {_fmt(blk.get('all'))} |" + "".join(f" {_fmt(blk.get(t))} |" for t in types))
    L += ["", "## Response-level Spearman vs. mean expert holistic score", "", "| system | rho [95% CI] | n |", "|---|---|---|"]
    for n, v in res["spearman_vs_expert_holistic"].items():
        L.append(f"| {n} | {v['rho']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}] | {v['n']} |")
    L += ["", "## Model ranking agreement with experts (Spearman over model means)", ""]
    for n, v in res["model_rank_spearman_vs_experts"].items():
        L.append(f"- {n}: {v}")
    g = res["gate_G2_panel_as_gold"]
    L += ["", "## Gate G2: can the AI panel serve as gold for phase 2?", "",
          f"panel-majority vs experts kappa (mean) = {g['panel_vs_expert_kappa_mean']}, expert ceiling = {g['expert_ceiling']}, "
          f"threshold = {g['threshold']} or {g['ceiling_ratio']} x ceiling → **{'PASS' if g['passed'] else 'FAIL'}**", "",
          f"## Criteria judges apply inconsistently ({len(res['inconsistent_criteria'])})", ""]
    for f in res["inconsistent_criteria"][:50]:
        L.append(f"- `{f['criterion_id']}` ({f['ctype']}): {f['text']} — expert disagreements {f['expert_disagreements']}/{f['n_items']}, "
                 f"judge vs consensus {f['judge_disagreements_vs_consensus']}")
    return "\n".join(L) + "\n"
