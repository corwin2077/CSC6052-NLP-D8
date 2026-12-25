#!/usr/bin/env python3
"""One lawyer's holistic scores vs the judge (no second lawyer, so no ceiling). Prints numbers and ids only, no text.

    $PY one_lawyer.py legal_lawyer_scores.jsonl [--phase1 DIR] [--boot 10000] [--second legal_second_rater.jsonl]

The score sheets reused four answer ids (R013, R028, R030, R086) for every question, so answers are matched by their
text to responses.jsonl inside the same question, one to one. Rows with use=false (L01, a sheet Claude filled as an
example) are never used. Item labels are not used: the sheets' item columns are not C's final rubric items.
--second prints a separate last section for the second rater (a trainee lawyer), who also
labelled every rubric item; it never changes the sections above it.
Intervals: cluster bootstrap over questions (seed 20261216), as in PLAN section 4.
"""
import argparse, itertools, json, math, os, random, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("scores")
ap.add_argument("--phase1", default=os.path.join(os.environ.get("D8_RUNS", "runs"), "legal", "phase1"))
ap.add_argument("--second", default="")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
P = lambda f: os.path.join(a.phase1, f)                                                       # noqa: E731
rd = lambda f: [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]                  # noqa: E731


def grams(t):
    t = re.sub(r"\W", "", t or "")
    return {t[i:i + 4] for i in range(len(t) - 3)}


def spearman(x, y):
    def ranks(v):
        o = sorted(v)
        return [(o.index(k) + 1 + len(o) - o[::-1].index(k)) / 2 for k in v]
    if len(x) < 3:
        return math.nan
    x, y = ranks(x), ranks(y)
    mx, my = sum(x) / len(x), sum(y) / len(y)
    s = math.sqrt(sum((i - mx) ** 2 for i in x) * sum((j - my) ** 2 for j in y))
    return sum((i - mx) * (j - my) for i, j in zip(x, y)) / s if s else math.nan


resp = rd(P("responses.jsonl"))


def match(rows):
    """{rid: row}: sheet rows matched to answers by text, one to one inside each question."""
    out, weak = {}, []
    for q in sorted({r["qid"] for r in rows}):
        R, S = [r for r in resp if r["qid"] == q], [r for r in rows if r["qid"] == q]
        if len(R) != 4 or len(S) != 4:
            sys.exit(f"[FAIL] {q}: {len(R)} answers on the server, {len(S)} in the sheet")
        G, H = [grams(r["text"]) for r in R], [grams(s["text"]) for s in S]
        sim = [[len(g & h) / max(1, len(g)) for g in G] for h in H]
        best = max(itertools.permutations(range(4)), key=lambda p: sum(sim[i][p[i]] for i in range(4)))
        for i, j in enumerate(best):
            if sim[i][j] < 0.8:
                weak.append((q, S[i]["sheet_id"], round(sim[i][j], 2)))
            else:
                out[R[j]["rid"]] = S[i]
    print(f"[match] {len(out)}/{len(rows)} scored answers matched by text; not matched (left out): {weak}")
    return out


law = {k: float(v["holistic"]) for k, v in match([r for r in rd(a.scores) if r["use"]]).items()}
info = {r["rid"]: r for r in resp}

score = {}
hp = P("judge_holistic.jsonl")
if os.path.exists(hp):
    score["holistic"] = {r["rid"]: float(r["score"]) for r in rd(hp) if r.get("score") is not None}
for s in ("auto", "hand"):
    if not (os.path.exists(P(f"judge_{s}.jsonl")) and os.path.exists(P(f"{s}_rubrics.jsonl"))):
        print(f"[missing] judge_{s}")
        continue
    rub = {r["qid"]: r["rubric"] for r in rd(P(f"{s}_rubrics.jsonl")) if not r.get("error")}
    for name, part, eq in ((s, 0, 0), (s + "_partial0.5", 0.5, 0)) + (((s + "_equal_points", 0, 1),) if s == "hand" else ()):
        out = {}
        for r in rd(P(f"judge_{s}.jsonl")):
            it = rub.get(r["qid"], [])
            if r.get("labels") and len(r["labels"]) == len(it):
                w = [(1 if x["points"] > 0 else -1) if eq else x["points"] for x in it]
                v = [{"met": 1, "partial": part}.get(l, 0) for l in r["labels"]]
                out[r["rid"]] = max(0, min(1, sum(i * j for i, j in zip(w, v)) / sum(i for i in w if i > 0)))
        score[name] = out
        if len(out) < len(resp):
            print(f"[note] {name}: {len(out)}/{len(resp)} answers have usable labels")
score["answer length"] = {r["rid"]: len(r["text"]) for r in resp}
score = {k: v for k, v in score.items() if v}
rids = [r for r in law if all(r in v for v in score.values())]
by = {}
for r in rids:
    by.setdefault(info[r]["qid"], []).append(r)
qs = sorted(by)
print(f"[n] {len(rids)} answers, {len(qs)} questions used in every row below")


def pairs(qsample, f):
    hit = n = 0
    for q in qsample:
        for i, j in itertools.combinations(by[q], 2):
            ref, d = law[i] - law[j], f[i] - f[j]
            if ref:
                n += 1
                hit += .5 if d == 0 else (d > 0) == (ref > 0)
    return hit / n if n else math.nan


def stats(qsample):
    rs = [r for q in qsample for r in by[q]]
    return {k: (spearman([law[r] for r in rs], [v[r] for r in rs]), pairs(qsample, v)) for k, v in score.items()}


rng = random.Random(20261216)
pt = stats(qs)
bs = [stats([rng.choice(qs) for _ in qs]) for _ in range(a.boot)]


def ci(v):
    v = sorted(x for x in v if not math.isnan(x))
    return f"[{v[int(.025 * len(v))]:.2f}, {v[min(len(v) - 1, int(.975 * len(v)))]:.2f}]"


print("\n| judge setting vs the lawyer | Spearman rho [95% CI] | same-question pairs ordered alike [95% CI] |\n|---|---|---|")
for k in score:
    print(f"| {k} | {pt[k][0]:.3f} {ci([b[k][0] for b in bs])} | {pt[k][1]:.3f} {ci([b[k][1] for b in bs])} |")
print()
for x, y in (("hand", "holistic"), ("auto", "holistic"), ("hand", "auto")):
    if x in pt and y in pt:
        for m, i in (("rho", 0), ("pairs", 1)):
            d = [b[x][i] - b[y][i] for b in bs if not math.isnan(b[x][i] - b[y][i])]
            print(f"[diff] {x} - {y}, {m}: {pt[x][i] - pt[y][i]:+.3f} {ci(d)}, one-sided p = {sum(v <= 0 for v in d) / len(d):.4f}")
print("\n| model | n | lawyer mean | " + " | ".join(score) + " |\n|" + "---|" * (len(score) + 3))
for m in sorted({info[r]["model_code"] for r in rids}):
    R = [r for r in rids if info[r]["model_code"] == m]
    print(f"| {m} | {len(R)} | {sum(law[r] for r in R) / len(R):.2f} | " + " | ".join(f"{sum(v[r] for r in R) / len(R):.2f}" for v in score.values()) + " |")
json.dump({"lawyer": law, "point": pt}, open(P("one_lawyer.json"), "w"), indent=1)

if a.second:
    print("\n=== SECOND RATER (trainee lawyer) ===")
    m = match([r for r in rd(a.second) if r["use"]])
    sec = {k: float(v["holistic"]) for k, v in m.items()}
    both = [r for r in rids if r in sec]
    print(f"[n] {len(both)} answers; means: first {sum(law[r] for r in both) / len(both):.2f}, second {sum(sec[r] for r in both) / len(both):.2f}")
    b2 = {}
    for r in both:
        b2.setdefault(info[r]["qid"], []).append(r)
    q2 = sorted(b2)

    def row(f, qsample):
        rs = [r for q in qsample for r in b2[q]]
        return spearman([sec[r] for r in rs], [f[r] for r in rs])
    names = {"first lawyer (ceiling)": law, **score}
    bb = [[rng.choice(q2) for _ in q2] for _ in range(a.boot)]
    for k, f in names.items():
        print(f"| {k} vs second | rho {row(f, q2):.3f} {ci([row(f, x) for x in bb])} |")
    if os.path.exists(P("judge_hand.jsonl")) and os.path.exists(P("hand_rubrics.jsonl")):
        Z = {"做到": "met", "部分": "partial", "没做到": "not_met", "met": "met", "partial": "partial", "not_met": "not_met"}
        rub, cells = {r["qid"]: r["rubric"] for r in rd(P("hand_rubrics.jsonl"))}, []
        for r in rd(P("judge_hand.jsonl")):
            if r["rid"] in m and r.get("labels") and len(r["labels"]) == len(m[r["rid"]]["labels"]):
                for it, x, y in zip(rub[r["qid"]], r["labels"], m[r["rid"]]["labels"]):
                    cells.append((r["qid"], it["dimension"], x == "met", Z.get(y) == "met", x == "not_met", Z.get(y) == "not_met"))

        # The second rater's own item labels, summed by the same rubric: no judge involved (rubric + aggregation loss).
        def own(rid, part):
            it = rub[info[rid]["qid"]]
            v = {"met": 1, "partial": part}
            return sum(x["points"] * v.get(Z.get(y), 0) for x, y in zip(it, m[rid]["labels"])) / sum(x["points"] for x in it if x["points"] > 0)

        def centred(f, rs):
            g = {}
            for r in set(rs):
                g.setdefault(info[r]["qid"], []).append(f(r))
            return [f(r) - sum(g[info[r]["qid"]]) / len(g[info[r]["qid"]]) for r in rs]
        for part in (0, .5):
            f = lambda r, p=part: own(r, p)                                                    # noqa: E731
            for who, ref in (("second", sec), ("first", law)):
                rs = lambda x: [r for q in x for r in b2[q]]                                    # noqa: E731
                al = lambda x: spearman([f(r) for r in rs(x)], [ref[r] for r in rs(x)])           # noqa: E731
                wi = lambda x: spearman(centred(f, rs(x)), centred(ref.get, rs(x)))               # noqa: E731
                print(f"[own labels, partial = {part}] vs {who}: rho {al(q2):.3f} {ci([al(x) for x in bb])}, "
                      f"within question {wi(q2):.3f} {ci([wi(x) for x in bb[:2000]])}")
        print(f"[own labels, partial = 0] share of answers scoring 0: {sum(own(r, 0) == 0 for r in both) / len(both):.2f}")
        cut = sorted(len(x["criterion"]) for v in rub.values() for x in v)
        cut = (cut[(len(cut) - 1) // 2] + cut[len(cut) // 2]) / 2
        for name, test in (("short", lambda n: n <= cut), ("long", lambda n: n > cut)):
            z = [Z.get(y) for r in m for x, y in zip(rub[info[r]["qid"]], m[r]["labels"]) if test(len(x["criterion"]))]
            print(f"[item length] {name} items (median {cut:.0f} characters): n = {len(z)}, partial {z.count('partial') / len(z):.2f}, met {z.count('met') / len(z):.2f}")

        def kappa(c, i=2, j=3):
            n = len(c)
            if not n:
                return math.nan
            po, pa, pb = sum(x[i] == x[j] for x in c) / n, sum(x[i] for x in c) / n, sum(x[j] for x in c) / n
            pe = pa * pb + (1 - pa) * (1 - pb)
            return (po - pe) / (1 - pe) if pe < 1 else math.nan
        for d in ["all"] + sorted({c[1] for c in cells}):
            c = [x for x in cells if d in ("all", x[1])]
            by_q = {}
            for x in c:
                by_q.setdefault(x[0], []).append(x)
            ks = sorted(by_q)
            bk = [kappa([x for _ in ks for x in by_q[rng.choice(ks)]]) for _ in range(min(a.boot, 2000))]
            print(f"[item kappa, met vs other] {d}: n = {len(c)}, kappa {kappa(c):.3f} {ci(bk)}, "
                  f"met: judge {sum(x[2] for x in c) / len(c):.2f} rater {sum(x[3] for x in c) / len(c):.2f}, "
                  f"judge met / rater not {sum(x[2] and not x[3] for x in c)}, judge not / rater met {sum(x[3] and not x[2] for x in c)}; "
                  f"any credit vs none: kappa {kappa(c, 4, 5):.3f}")
print("\n[ok] done")
