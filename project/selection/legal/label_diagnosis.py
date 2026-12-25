#!/usr/bin/env python3
"""Where does a rubric score lose agreement: in the rubric, or in the judge? Prints numbers and ids only, no text.

    $PY label_diagnosis.py legal_second_rater.jsonl [--phase1 DIR] [--lawyer legal_lawyer_scores.jsonl]
                           [--items items.csv] [--boot 10000]

Uses the rater whose item labels match the expert rubric. Same answers as Table 1 of the report when --lawyer is given.
Exploratory (PREREG D-15): these analyses were chosen after the first results were seen.
Intervals: cluster bootstrap over questions, seed 20261216.
"""
import argparse, collections, csv, itertools, json, os, random, re, statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("labels")
ap.add_argument("--phase1", default=os.path.join(os.environ.get("D8_RUNS", "/ai/data/nlp/D8/runs"), "legal", "phase1"))
ap.add_argument("--lawyer", default="")
ap.add_argument("--items", default="")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
P = lambda f: os.path.join(a.phase1, f)                                          # noqa: E731
rd = lambda f: [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]     # noqa: E731
RANK = {"met": 2, "partial": 1}
ZH = {"做到": "met", "部分": "partial", "没做到": "not_met", "不适用": "na"}
rng = random.Random(20261216)


def grams(t):
    t = re.sub(r"\W", "", t or "")
    return {t[i:i + 4] for i in range(len(t) - 3)}


def spearman(x, y):
    def ranks(v):
        o = sorted(v)
        return [(o.index(k) + 1 + len(o) - o[::-1].index(k)) / 2 for k in v]
    x, y = ranks(x), ranks(y)
    mx, my = st.mean(x), st.mean(y)
    s = (sum((i - mx) ** 2 for i in x) * sum((j - my) ** 2 for j in y)) ** .5
    return sum((i - mx) * (j - my) for i, j in zip(x, y)) / s if s else float("nan")


resp = rd(P("responses.jsonl"))


def match(rows):
    """{rid: row}: sheet rows matched to answers by text, one to one inside each question."""
    out = {}
    for q in sorted({r["qid"] for r in rows}):
        R, S = [r for r in resp if r["qid"] == q], [r for r in rows if r["qid"] == q]
        G, H = [grams(r["text"]) for r in R], [grams(s["text"]) for s in S]
        sim = [[len(g & h) / max(1, len(g)) for g in G] for h in H]
        best = max(itertools.permutations(range(4)), key=lambda p: sum(sim[i][p[i]] for i in range(4)))
        out.update({R[j]["rid"]: S[i] for i, j in enumerate(best) if sim[i][j] >= 0.8})
    return out


rub = {r["qid"]: r["rubric"] for r in rd(P("hand_rubrics.jsonl"))}
judge = {r["rid"]: r["labels"] for r in rd(P("judge_hand.jsonl"))}
hol = {r["rid"]: r["score"] for r in rd(P("judge_holistic.jsonl"))}
rows = match(rd(a.labels))
qid = {r["rid"]: r["qid"] for r in resp}
human, ref = {k: [ZH.get(l, l) for l in v["labels"]] for k, v in rows.items()}, {k: float(v["holistic"]) for k, v in rows.items()}
ids_all = sorted(rows)
ids = ids_all
if a.lawyer:
    law = match([r for r in rd(a.lawyer) if r["use"]])
    ids = [i for i in ids_all if i in law]


def score(r, labels, partial):
    it = rub[qid[r]]
    return sum(x["points"] * {"met": 1, "partial": partial}.get(l, 0) for x, l in zip(it, labels)) / sum(x["points"] for x in it)


by = collections.defaultdict(list)
for i in ids:
    by[qid[i]].append(i)
qs = sorted(by)


def boot(f, n=a.boot):
    v = sorted(f([i for q in rng.choices(qs, k=len(qs)) for i in by[q]]) for _ in range(n))
    return f"{f(ids):.2f} [{v[int(.025 * n)]:.2f}, {v[int(.975 * n)]:.2f}]"


def rho(f, within=False):
    def g(s):
        x, y = [f[i] for i in s], [ref[i] for i in s]
        if within:
            x = [f[i] - st.mean(f[j] for j in by[qid[i]]) for i in s]
            y = [ref[i] - st.mean(ref[j] for j in by[qid[i]]) for i in s]
        return spearman(x, y)
    return g


def pairs(f):
    c = [0, 0, 0]
    for q in qs:
        for i, j in itertools.combinations(by[q], 2):
            d, e = ref[i] - ref[j], f[i] - f[j]
            if d:
                c[0 if d * e > 0 else 1 if e == 0 else 2] += 1
    return c


S = {"judge holistic": hol}
for p in (0, .5):
    S[f"judge labels, partial={p}"] = {i: score(i, judge[i], p) for i in ids}
    S[f"human labels, partial={p}"] = {i: score(i, human[i], p) for i in ids}
print(f"[n] {len(ids)} answers, {len(qs)} questions")
for k, f in S.items():
    r, t, w = pairs(f)
    print(f"[score] {k}: rho {boot(rho(f))}; within question {boot(rho(f, True))}; pairs right/tied/wrong {r}/{t}/{w}")
for x, y in (("judge holistic", "human labels, partial=0"), ("human labels, partial=0", "judge labels, partial=0"),
             ("human labels, partial=0.5", "human labels, partial=0"),
             ("human labels, partial=0.5", "judge labels, partial=0.5")):
    print(f"[paired] rho({x}) - rho({y}): {boot(lambda s: rho(S[x])(s) - rho(S[y])(s))}")
z = [i for i in ids if S["human labels, partial=0"][i] == 0]
print(f"[zero] human-label score is 0 for {len(z)}/{len(ids)} answers; with at least one partial: "
      f"{sum('partial' in human[i] for i in z)}; questions with only zeros: {sum(all(i in z for i in by[q]) for q in qs)}")

cells = [(i, n) for i in ids for n in range(len(rub[qid[i]]))]
gap = collections.Counter(RANK.get(judge[i][n], 0) - RANK.get(human[i][n], 0) for i, n in cells)
print(f"[labels] {len(cells)} labels, judge minus human in steps (met 2, partial 1, other 0): {dict(sorted(gap.items()))}")
tm = {c for c in cells if human[c[0]][c[1]] == "met"}
jm = {c for c in cells if judge[c[0]][c[1]] == "met"}
tp = sorted(c for c in cells if human[c[0]][c[1]] == "partial")
m = lambda s: st.mean(ref[i] for i, _ in s)                                       # noqa: E731
print(f"[boundary] judge withholds met: {len(tm - jm)} (mean human score {m(tm - jm):.2f}); both met: {len(tm & jm)} "
      f"({m(tm & jm):.2f}); judge adds met: {len(jm - tm)} ({m(jm - tm):.2f}); all answers {st.mean(ref[i] for i in ids):.2f}")


def rho_of(met):
    f = {i: sum(x["points"] for n, x in enumerate(rub[qid[i]]) if (i, n) in met) / sum(x["points"] for x in rub[qid[i]]) for i in ids}
    return rho(f)(ids)


real, sim = rho_of(jm), []
for _ in range(4000):
    sim.append(rho_of((tm - set(rng.sample(sorted(tm), len(tm - jm)))) | set(rng.sample(tp, len(jm - tm)))))
sim.sort()
print(f"[random errors] same number of met/partial flips at random: rho {st.mean(sim):.2f} [{sim[100]:.2f}, {sim[3899]:.2f}]; "
      f"real judge {real:.2f}; share of simulations at or below it {sum(x <= real for x in sim) / len(sim):.4f}")

if a.items:
    with open(a.items, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["question", "item", "dimension", "points", "answers", "met_disagreements", "judge_stricter", "judge_more_lenient"])
        for q in sorted(rub):
            rs = [i for i in ids_all if qid[i] == q]
            for n, x in enumerate(rub[q]):
                jo = sum(judge[i][n] == "met" != human[i][n] for i in rs)
                ho = sum(human[i][n] == "met" != judge[i][n] for i in rs)
                if jo + ho:
                    w.writerow([q, n + 1, x["dimension"], x["points"], len(rs), jo + ho, ho, jo])
