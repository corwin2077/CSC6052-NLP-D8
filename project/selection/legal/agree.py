"""Phase-1 agreement: returned expert workbooks + M6 judgments -> every number in PLAN.md sections 4-5.
Same tool for both domains. Runs on the Mac / in a chat (needs openpyxl), never on raw text in results.

    python3 agree.py run --domain legal --phase1 DIR --returned DIR --out DIR [--boot 10000]
    python3 agree.py simulate --domain legal --out DIR        # complete fake inputs (phase1/ + returned/), for the poster

DIR (--phase1) = $D8_RUNS/<domain>/phase1 contents: questions.jsonl, responses.jsonl, judge_holistic.jsonl and, when
they exist, judge_hand.jsonl + hand_rubrics.jsonl, judge_auto.jsonl + auto_rubrics.jsonl.
DIR (--returned) = the workbooks A and B sent back (D8_<领域>_整体分表_律师A.xlsx etc.; files are matched by the expert
code inside the 说明 sheet, so renamed copies such as "…(1).xlsx" still work). Whatever has been returned is analysed; the rest is reported as missing (PLAN section 7).

Outputs (numbers and ids only, no text): agreement_<domain>.json, agreement_<domain>.md, fig1_<domain>.csv
(response level, H1/H2) and fig2_<domain>.csv (item level by dimension, H3).
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from expert_sheets import DIMS, DOMAINS, LABELS, person, read_jsonl   # noqa: E402

LAB = dict(zip(LABELS, ("met", "partial", "not_met", "na")))
DIM_EN2ZH = {v: k for k, v in DIMS.items()}
SETTINGS = ("holistic", "hand", "auto")
SEED = 20261216
MIN_ITEMS_TEST = 30


# ----------------------------------------------------------------------------- small statistics (stdlib only)

def _ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return float("nan") if sx == 0 or sy == 0 else sxy / (sx * sy)


def kappa2(c):
    """Binary Cohen's kappa from counts (n11, n10, n01, n00); NaN if undefined."""
    n11, n10, n01, n00 = c
    n = n11 + n10 + n01 + n00
    if n == 0:
        return float("nan")
    po = (n11 + n00) / n
    pa, pb = (n11 + n10) / n, (n11 + n01) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return float("nan")
    return (po - pe) / (1 - pe)


def ac1_pabak(c):
    n11, n10, n01, n00 = c
    n = n11 + n10 + n01 + n00
    if n == 0:
        return float("nan"), float("nan")
    po = (n11 + n00) / n
    pi = ((n11 + n10) + (n11 + n01)) / (2 * n)
    pe = 2 * pi * (1 - pi)
    return ((po - pe) / (1 - pe) if pe < 1 else float("nan")), 2 * po - 1


def weighted_kappa3(pairs):
    """Linear-weighted kappa on met / partial / not_met (values 1, 0.5, 0); NA excluded. Point estimate only."""
    v = {"met": 1.0, "partial": 0.5, "not_met": 0.0}
    pairs = [(v[a], v[b]) for a, b in pairs if a in v and b in v]
    if not pairs:
        return float("nan")
    cats = (0.0, 0.5, 1.0)
    n = len(pairs)
    obs = sum(abs(a - b) for a, b in pairs) / n
    pa = {c: sum(a == c for a, _ in pairs) / n for c in cats}
    pb = {c: sum(b == c for _, b in pairs) / n for c in cats}
    exp = sum(pa[i] * pb[j] * abs(i - j) for i in cats for j in cats)
    return float("nan") if exp == 0 else 1 - obs / exp


def pct(vals, q):
    vals = sorted(v for v in vals if not math.isnan(v))
    if not vals:
        return float("nan")
    return vals[min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))]


def holm(ps: dict) -> dict:
    """Holm-adjusted p values (monotone)."""
    items = sorted((p, k) for k, p in ps.items() if p is not None and not math.isnan(p))
    m, out, run = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 4)


# ----------------------------------------------------------------------------- inputs

def rubric_score(rubric, labels, partial):
    pos = sum(it["points"] for it in rubric if it["points"] > 0)
    val = {"met": 1.0, "partial": partial, "not_met": 0.0, "na": 0.0}
    s = sum(it["points"] * val.get(lab, 0.0) for it, lab in zip(rubric, labels))
    return max(0.0, min(1.0, s / pos)) if pos else float("nan")


def load_phase1(d):
    j = lambda f: read_jsonl(os.path.join(d, f)) if os.path.exists(os.path.join(d, f)) else None   # noqa: E731
    qs = {q["qid"]: q for q in j("questions.jsonl")}
    resp = {r["rid"]: r for r in j("responses.jsonl")}
    rub = {"hand": {r["qid"]: r["rubric"] for r in (j("hand_rubrics.jsonl") or [])},
           "auto": {r["qid"]: r["rubric"] for r in (j("auto_rubrics.jsonl") or []) if not r.get("error")}}
    m6 = {}
    for s in SETTINGS:
        rows = j(f"judge_{s}.jsonl")
        if rows is None:
            continue
        m6[s] = {r["rid"]: r for r in rows if r.get("status") in ("ok", "cached")
                 and (r.get("score") is not None if s == "holistic" else r.get("labels"))}
    return qs, resp, rub, m6


def find_workbooks(d, domain, code):
    """Workbooks in d that belong to this expert: the 说明 sheet names the code, e.g. 「整体分（LAW-A）」."""
    from openpyxl import load_workbook
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.xlsx"))):
        if os.path.basename(f).startswith("~$"):
            continue
        try:
            wb = load_workbook(f, read_only=True)
            head = " ".join(str(c) for row in wb["说明"].iter_rows(max_row=3, values_only=True) for c in row if c) \
                if "说明" in wb.sheetnames else ""
        except Exception:
            continue
        if f"（{code}）" in head or (not head and person(domain, code) in os.path.basename(f)):
            out.append(f)
    return out


def load_returned(d, domain):
    """{code: {"holistic": {rid: score}, "repeat": [(s1, s2)], "hand": {(rid, k): label}, "auto": {...}}}"""
    from openpyxl import load_workbook
    out = {}
    for code in DOMAINS[domain]["codes"]:
        e = {"holistic": {}, "repeat": [], "hand": {}, "auto": {}, "files": []}
        for f in find_workbooks(d, domain, code):
            wb = load_workbook(f, data_only=True)
            e["files"].append(os.path.basename(f))
            if "①整体分" in wb.sheetnames:
                for row in wb["①整体分"].iter_rows(min_row=2, values_only=True):
                    rid, sc = row[1], row[5]
                    if rid is None or sc is None or str(sc).strip() == "":
                        continue
                    try:
                        sc = float(sc)
                    except ValueError:
                        continue
                    if rid in e["holistic"]:
                        e["repeat"].append((e["holistic"][rid], sc))     # repeats: keep the first score
                    else:
                        e["holistic"][rid] = sc
            for sheet, tag in (("③细则甲", "hand"), ("②细则乙", "auto")):
                if sheet in wb.sheetnames:
                    for row in wb[sheet].iter_rows(min_row=2, values_only=True):
                        rid, _, k, _, lab = (tuple(row) + (None,) * 5)[:5]
                        if k is None or lab not in LAB:
                            continue
                        e[tag][(rid, int(k))] = LAB[lab]
        out[code] = e
    return out


# ----------------------------------------------------------------------------- analysis

def analyse(phase1, returned, domain, n_boot=10000):
    qs, resp, rub, m6 = load_phase1(phase1)
    ex = load_returned(returned, domain)
    A, B = DOMAINS[domain]["codes"]
    rng = random.Random(SEED)
    res = {"domain": domain, "prereg": "PLAN.md", "n_boot": n_boot, "seed": SEED, "missing": []}

    # ---- response level --------------------------------------------------------------------------------------
    score = {}                                                   # rater -> {rid: score}
    for s in SETTINGS:
        if s not in m6:
            res["missing"].append(f"M6 {s}")
            continue
        if s == "holistic":
            score[s] = {rid: float(r["score"]) for rid, r in m6[s].items()}
        else:
            score[s] = {rid: rubric_score(rub[s][r["qid"]], r["labels"], 0.0)
                        for rid, r in m6[s].items() if r["qid"] in rub[s] and len(r["labels"]) == len(rub[s][r["qid"]])}
            score[s + "_p05"] = {rid: rubric_score(rub[s][r["qid"]], r["labels"], 0.5)
                                 for rid, r in m6[s].items() if r["qid"] in rub[s]
                                 and len(r["labels"]) == len(rub[s][r["qid"]])}
    if "hand" in score:                                          # D-10: C's points are not equal; equal-weight sensitivity
        eq = {q: [dict(it, points=1 if it["points"] > 0 else -1) for it in r] for q, r in rub["hand"].items()}
        score["hand_eq"] = {rid: rubric_score(eq[resp[rid]["qid"]], m6["hand"][rid]["labels"], 0.0) for rid in score["hand"]}
    for c in (A, B):
        if ex[c]["holistic"]:
            score[c] = ex[c]["holistic"]
        else:
            res["missing"].append(f"{c} holistic")
    settings = [s for s in SETTINGS if s in score]
    resp_level = None
    if A in score and B in score and settings:
        # PLAN 6: paired comparisons only on answers every available setting and both experts scored
        common = sorted(set.intersection(*(set(score[k]) for k in settings + [A, B])))
        clusters = {}
        for rid in common:
            clusters.setdefault(resp[rid]["qid"], []).append(rid)
        qids = sorted(clusters)

        def stats_on(qsample):
            rids = [rid for q in qsample for rid in clusters[q]]
            col = lambda k: [score[k][r] for r in rids]                  # noqa: E731
            out = {"AB": spearman(col(A), col(B))}
            for s in settings + [x for x in ("hand_p05", "auto_p05", "hand_eq") if x in score]:
                out[s] = (spearman(col(s), col(A)) + spearman(col(s), col(B))) / 2
            return out

        point = stats_on(qids)
        boots = [stats_on([qids[rng.randrange(len(qids))] for _ in qids]) for _ in range(n_boot)]
        ci = lambda k: (pct([b[k] for b in boots], 0.025), pct([b[k] for b in boots], 0.975))   # noqa: E731
        resp_level = {"n_answers": len(common), "n_questions": len(qids),
                      "rho": {k: {"rho_mean_vs_experts" if k != "AB" else "rho_A_B": r4(v),
                                  "lo": r4(ci(k)[0]), "hi": r4(ci(k)[1])} for k, v in point.items()},
                      "rho_each": {s: {c: r4(spearman([score[s][r] for r in common], [score[c][r] for r in common]))
                                       for c in (A, B)} for s in settings}}
        tests = {}

        def delta(a, b):
            d = [x[a] - x[b] for x in boots if not (math.isnan(x[a]) or math.isnan(x[b]))]
            return {"delta": r4(point[a] - point[b]), "lo": r4(pct(d, 0.025)), "hi": r4(pct(d, 0.975)),
                    "p_one_sided": r4(sum(v <= 0 for v in d) / len(d)) if d else None}
        if "hand" in point and "holistic" in point:
            tests["H1 hand > holistic"] = delta("hand", "holistic")
            p = tests["H1 hand > holistic"]["p_one_sided"]
            tests["H1 hand > holistic"]["supported"] = p is not None and p < 0.05
        if all(k in point for k in ("hand", "auto", "holistic")):
            tests["H2a auto > holistic"] = delta("auto", "holistic")
            tests["H2b hand > auto"] = delta("hand", "auto")
            adj = holm({k: tests[k]["p_one_sided"] for k in ("H2a auto > holistic", "H2b hand > auto")})
            for k in adj:
                tests[k]["p_holm"] = r4(adj[k])
            tests["H2 supported"] = all(adj.get(k, 1) < 0.05 for k in ("H2a auto > holistic", "H2b hand > auto"))
        resp_level["tests"] = tests
        resp_level["pairwise_accuracy"] = pairwise_accuracy(clusters, score, settings, A, B)
        resp_level["model_rank_spearman_vs_experts"] = model_ranks(common, resp, score, settings, A, B)
    res["response_level"] = resp_level

    # ---- expert self-consistency ---------------------------------------------------------------------------------
    res["expert_repeats"] = {c: {"n": len(ex[c]["repeat"]),
                                 "mean_abs_diff": r4(sum(abs(a - b) for a, b in ex[c]["repeat"]) / len(ex[c]["repeat"]))
                                 if ex[c]["repeat"] else None} for c in (A, B)}

    # ---- item level ------------------------------------------------------------------------------------------
    res["item_level"] = {}
    for tag in ("hand", "auto"):
        if tag not in m6 or not (ex[A][tag] and ex[B][tag]):
            res["missing"].append(f"item labels {tag} (M6 or both experts)")
            continue
        res["item_level"][tag] = item_level(tag, rub[tag], m6[tag], ex[A][tag], ex[B][tag], resp, A, B,
                                            n_boot, rng, test=(tag == "hand"))
    return res


def pairwise_accuracy(clusters, score, settings, A, B):
    """Within-question pairs where the expert mean differs: share the rater orders the same way (rater tie = 0.5)."""
    def agree(rater, ref_fn):
        hit = n = 0
        for rids in clusters.values():
            for i, j in itertools.combinations(rids, 2):
                ref = ref_fn(i) - ref_fn(j)
                if ref == 0:
                    continue
                d = rater(i) - rater(j)
                n += 1
                hit += 0.5 if d == 0 else float((d > 0) == (ref > 0))
        return (hit / n if n else float("nan")), n
    mean_e = lambda r: (score[A][r] + score[B][r]) / 2              # noqa: E731
    out = {}
    for s in settings:
        acc, n = agree(lambda r, s=s: score[s][r], mean_e)
        out[s] = {"accuracy": r4(acc), "n_pairs": n}
    ab, n1 = agree(lambda r: score[B][r], lambda r: score[A][r])
    ba, n2 = agree(lambda r: score[A][r], lambda r: score[B][r])
    out["A_B (ceiling)"] = {"accuracy": r4((ab + ba) / 2), "n_pairs": (n1 + n2) // 2}
    return out


def model_ranks(common, resp, score, settings, A, B):
    models = sorted({resp[r]["model_code"] for r in common})
    mean = lambda k: [sum(score[k][r] for r in common if resp[r]["model_code"] == m) /         # noqa: E731
                      sum(resp[r]["model_code"] == m for r in common) for m in models]
    ref = [(a + b) / 2 for a, b in zip(mean(A), mean(B))]
    return {"models": models, **{s: r4(spearman(mean(s), ref)) for s in settings}, "A_vs_B": r4(spearman(mean(A), mean(B)))}


def item_level(tag, rubrics, m6rows, la, lb, resp, A, B, n_boot, rng, test):
    """Binary met vs (partial, not_met) kappa, NA excluded; per (pair, dimension) confusion counts per question."""
    pairs = (("M6", A), ("M6", B), (A, B))
    counts = {}                      # (qid, dim, pair) -> [n11, n10, n01, n00]
    raw3 = {p: [] for p in pairs}    # for the weighted 3-class sensitivity kappa
    fpfn = {p: [0, 0, 0] for p in pairs[:2]}   # FP, FN, n
    n_items_dim = {}
    for rid, r in m6rows.items():
        q = r["qid"]
        if q not in rubrics or len(r["labels"]) != len(rubrics[q]):
            continue
        for k, it in enumerate(rubrics[q], 1):
            lab = {"M6": r["labels"][k - 1], A: la.get((rid, k)), B: lb.get((rid, k))}
            if any(v is None or v == "na" for v in lab.values()):
                continue
            dim = it.get("dimension") or "(none)"
            n_items_dim[dim] = n_items_dim.get(dim, 0) + 1
            for p in pairs:
                x, y = lab[p[0]] == "met", lab[p[1]] == "met"
                for key in ((q, dim, p), (q, "all", p)):
                    c = counts.setdefault(key, [0, 0, 0, 0])
                    c[(0 if x else 2) + (0 if y else 1)] += 1
                raw3[p].append((lab[p[0]], lab[p[1]]))
            for p in pairs[:2]:
                x, y = lab["M6"] == "met", lab[p[1]] == "met"
                fpfn[p][0] += x and not y
                fpfn[p][1] += y and not x
                fpfn[p][2] += 1
    qids = sorted({k[0] for k in counts})
    dims = ["all"] + sorted(n_items_dim)

    def kap(qsample, dim, p):
        c = [0, 0, 0, 0]
        for q in qsample:
            v = counts.get((q, dim, p))
            if v:
                c = [a + b for a, b in zip(c, v)]
        return c

    def stat(qsample, dim):
        m6 = (kappa2(kap(qsample, dim, pairs[0])) + kappa2(kap(qsample, dim, pairs[1]))) / 2
        return m6, kappa2(kap(qsample, dim, pairs[2]))

    out = {"n_answers": len({rid for rid in m6rows}), "n_questions": len(qids), "by_dimension": {}}
    boots = [[qids[rng.randrange(len(qids))] for _ in qids] for _ in range(n_boot)]
    ps = {}
    for dim in dims:
        m6, ab = stat(qids, dim)
        bs = [stat(s, dim) for s in boots]
        d = [b[1] - b[0] for b in bs if not (math.isnan(b[0]) or math.isnan(b[1]))]
        n_it = sum(n_items_dim.values()) if dim == "all" else n_items_dim[dim]
        ac1, pabak = ac1_pabak(kap(qids, dim, pairs[0]))
        row = {"n_items": n_it, "kappa_M6_mean": r4(m6), "lo": r4(pct([b[0] for b in bs], 0.025)),
               "hi": r4(pct([b[0] for b in bs], 0.975)), "kappa_A_B": r4(ab),
               "ab_lo": r4(pct([b[1] for b in bs], 0.025)), "ab_hi": r4(pct([b[1] for b in bs], 0.975)),
               "gap_AB_minus_M6": r4(ab - m6), "gap_lo": r4(pct(d, 0.025)), "gap_hi": r4(pct(d, 0.975)),
               "AC1_M6_A": r4(ac1), "PABAK_M6_A": r4(pabak)}
        if test and dim != "all" and n_it >= MIN_ITEMS_TEST and d and not (math.isnan(m6) or math.isnan(ab)):
            ps[dim] = sum(v <= 0 for v in d) / len(d)
            row["p_one_sided"] = r4(ps[dim])
        out["by_dimension"][dim if dim == "all" else DIM_EN2ZH.get(dim, dim)] = row
    if test:
        adj = holm(ps)
        for dim, p in adj.items():
            out["by_dimension"][DIM_EN2ZH.get(dim, dim)]["p_holm"] = r4(p)
        out["H3 supported"] = any(p < 0.05 for p in adj.values())
        out["H3 tested dimensions"] = [DIM_EN2ZH.get(d, d) for d in sorted(adj)]
    out["weighted_kappa3 (partial = 0.5)"] = {f"{a}_{b}": r4(weighted_kappa3(raw3[(a, b)])) for a, b in pairs}
    out["false_pos_neg"] = {f"M6_vs_{e}": {"false_positive_rate": r4(v[0] / v[2]) if v[2] else None,
                                           "false_negative_rate": r4(v[1] / v[2]) if v[2] else None, "n": v[2]}
                            for (_, e), v in fpfn.items()}
    return out


# ----------------------------------------------------------------------------- reporting

def write_outputs(res, out):
    os.makedirs(out, exist_ok=True)
    d = res["domain"]
    json.dump(res, open(os.path.join(out, f"agreement_{d}.json"), "w"), ensure_ascii=False, indent=1)
    rl = res["response_level"]
    lines = [f"# 阶段一一致性：{d}", "", f"按 PLAN.md 计算；bootstrap {res['n_boot']} 次（以题为单位），种子 {res['seed']}。", ""]
    if res["missing"]:
        lines += ["**缺少的输入**：" + "；".join(res["missing"]), ""]
    if rl:
        lines += [f"## 回答层（n = {rl['n_answers']} 个回答，{rl['n_questions']} 题）", "",
                  "| 设置 | ρ̄（vs A、B 平均） | 95% CI |", "|---|---|---|"]
        for k, v in rl["rho"].items():
            name = "专家 A vs B（上限）" if k == "AB" else k
            lines.append(f"| {name} | {list(v.values())[0]} | [{v['lo']}, {v['hi']}] |")
        lines += ["", "| 检验 | Δ | 95% CI | 单侧 p | Holm p | 结论 |", "|---|---|---|---|---|---|"]
        for k, v in rl["tests"].items():
            if isinstance(v, dict):
                verdict = "支持" if v.get("supported") or (v.get("p_holm") is not None and v["p_holm"] < 0.05) else "不支持"
                lines.append(f"| {k} | {v['delta']} | [{v['lo']}, {v['hi']}] | {v['p_one_sided']} | "
                             f"{v.get('p_holm', '—')} | {verdict} |")
            else:
                lines.append(f"| {k} | | | | | {'支持' if v else '不支持'} |")
        lines += ["", "同题两两比较准确率：" + "，".join(f"{k} {v['accuracy']}（{v['n_pairs']} 对）"
                                                for k, v in rl["pairwise_accuracy"].items()), ""]
    for tag, it in res["item_level"].items():
        lines += [f"## 条目层：{'手写细则' if tag == 'hand' else '自动细则'}（{it['n_questions']} 题）", "",
                  "| 维度 | 条目数 | κ̄(M6, 专家) | 95% CI | κ(A, B) | 差距 | 单侧 p | Holm p |", "|---|---|---|---|---|---|---|---|"]
        for dim, v in it["by_dimension"].items():
            lines.append(f"| {dim} | {v['n_items']} | {v['kappa_M6_mean']} | [{v['lo']}, {v['hi']}] | {v['kappa_A_B']} | "
                         f"{v['gap_AB_minus_M6']} | {v.get('p_one_sided', '—')} | {v.get('p_holm', '—')} |")
        if "H3 supported" in it:
            lines += ["", f"H3：{'支持' if it['H3 supported'] else '不支持'}（检验的维度：{'、'.join(it['H3 tested dimensions']) or '无'}）"]
        lines.append("")
    open(os.path.join(out, f"agreement_{d}.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    if rl:
        with open(os.path.join(out, f"fig1_{d}.csv"), "w", encoding="utf-8") as f:
            f.write("setting,rho,lo,hi\n")
            for k, v in rl["rho"].items():
                f.write(f"{k},{list(v.values())[0]},{v['lo']},{v['hi']}\n")
    if "hand" in res["item_level"]:
        with open(os.path.join(out, f"fig2_{d}.csv"), "w", encoding="utf-8") as f:
            f.write("dimension,n_items,kappa_m6,lo,hi,kappa_ab,ab_lo,ab_hi,p_holm\n")
            for dim, v in res["item_level"]["hand"]["by_dimension"].items():
                f.write(f"{dim},{v['n_items']},{v['kappa_M6_mean']},{v['lo']},{v['hi']},{v['kappa_A_B']},"
                        f"{v['ab_lo']},{v['ab_hi']},{v.get('p_holm', '')}\n")


# ----------------------------------------------------------------------------- simulation (fake but complete inputs)

def simulate(out, domain="legal", seed=7, noise_m6=(2.5, 0.8, 1.2), hand_only_holistic=False):
    """Fake phase1/ + returned/ with a latent quality per answer. noise_m6 = noise of M6 (holistic, hand, auto):
    the defaults make hand rubrics closest to the experts, so H1 should come out supported."""
    from openpyxl import load_workbook
    from expert_sheets import make
    rng = random.Random(seed)
    D = DOMAINS[domain]
    p1, rt = os.path.join(out, "phase1"), os.path.join(out, "returned")
    os.makedirs(p1, exist_ok=True)
    qids = D["qids"] or [f"Q{i:02d}" for i in range(1, 26)]
    dims = list(DIMS.values())
    w = lambda f, rows: open(os.path.join(p1, f), "w", encoding="utf-8").write(        # noqa: E731
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    w("questions.jsonl", [{"qid": q, "text": f"simulated question {q}"} for q in qids])
    resp, quality = [], {}
    for q in qids:
        for m, base in zip(("M1", "M2", "M3", "M4"), (7.5, 6.5, 5.5, 4.0)):
            rid = f"{q}-{m}"
            quality[rid] = base + rng.gauss(0, 1.5)
            resp.append({"rid": rid, "qid": q, "model_code": m, "text": f"simulated answer {rid}"})
    w("responses.jsonl", resp)
    rub = {t: {q: [{"criterion": f"{t} item {k}", "points": 5 if k == 1 else (-3 if k == 7 else 3),
                    "dimension": dims[(k + i) % 5]} for k in range(1, 8)] for i, q in enumerate(qids)}
           for t in ("hand", "auto")}
    for t in ("hand", "auto"):
        w(f"{t}_rubrics.jsonl", [{"qid": q, "rubric": rub[t][q]} for q in qids])

    def labels(rid, t, noise):
        out_ = []
        for it in rub[t][rid.split("-")[0]]:
            z = quality[rid] - 5.5 + rng.gauss(0, noise)
            if it["points"] < 0:
                z = -z
            out_.append("met" if z > 0.6 else ("partial" if z > -0.6 else "not_met"))
        return out_
    w("judge_holistic.jsonl", [{"rid": r["rid"], "qid": r["qid"], "status": "ok",
                                "score": max(1, min(10, round(quality[r["rid"]] + rng.gauss(0, noise_m6[0]))))}
                               for r in resp])
    for t, nz in (("hand", noise_m6[1]), ("auto", noise_m6[2])):
        w(f"judge_{t}.jsonl", [{"rid": r["rid"], "qid": r["qid"], "status": "ok", "labels": labels(r["rid"], t, nz)}
                               for r in resp])
    make(p1, rt, domain, "holistic" if hand_only_holistic else "all")
    zh = {v: k for k, v in LAB.items()}
    for code in D["codes"]:
        for f in find_workbooks(rt, domain, code):
            wb = load_workbook(f)
            if "①整体分" in wb.sheetnames:
                ws = wb["①整体分"]
                for row in range(2, ws.max_row + 1):
                    rid = ws.cell(row, 2).value
                    ws.cell(row, 6, max(1, min(10, round(quality[rid] + rng.gauss(0, 0.9)))))
            for sheet, t in (("③细则甲", "hand"), ("②细则乙", "auto")):
                if sheet in wb.sheetnames:
                    ws = wb[sheet]
                    cache = {}
                    for row in range(2, ws.max_row + 1):
                        rid, k = ws.cell(row, 1).value, ws.cell(row, 3).value
                        if k is None:
                            continue
                        if rid not in cache:
                            cache[rid] = labels(rid, t, 0.6)
                        ws.cell(row, 5, zh[cache[rid][int(k) - 1]])
            wb.save(f)
    return p1, rt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--domain", choices=sorted(DOMAINS), default="legal")
    r.add_argument("--phase1", required=True)
    r.add_argument("--returned", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--boot", type=int, default=10000)
    s = sub.add_parser("simulate")
    s.add_argument("--domain", choices=sorted(DOMAINS), default="legal")
    s.add_argument("--out", required=True)
    s.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    if a.cmd == "simulate":
        p1, rt = simulate(a.out, a.domain)
        res = analyse(p1, rt, a.domain, a.boot)
        res["SIMULATED"] = True
        write_outputs(res, os.path.join(a.out, "results"))
        print(f"[ok] SIMULATED data -> {a.out}/results (placeholder numbers, never report them)")
        return 0
    res = analyse(a.phase1, a.returned, a.domain, a.boot)
    write_outputs(res, a.out)
    print(f"[ok] {a.out}/agreement_{a.domain}.md" + (f"; missing: {res['missing']}" if res["missing"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
