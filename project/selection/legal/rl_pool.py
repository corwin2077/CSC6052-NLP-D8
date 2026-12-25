"""Phase-2 question pools (R2): 216 training questions + 60 evaluation questions (20 H + 40 H2) from the LexRubric
consultation subset, disjoint from the 32 phase-1 candidates and from their near-duplicates.

    python3 selection/legal/rl_pool.py ~/data/LexRubric/data/falvzixun.json            # print + write runs/
    python3 selection/legal/rl_pool.py ~/data/LexRubric/data/falvzixun.json --write-ids  # refresh committed lists
    python3 selection/legal/rl_pool.py ~/data/LexRubric/data/falvzixun.json --check      # server: verify lists

Only ids, topics, lengths and SHA-256 of the question text are committed (rl_*_ids.txt, rl_pool_manifest.json);
the dataset text stays outside git. Standard library only.

Why the funnel differs from the phase-1 one (layers 2-6 of funnel_auto.py + manual review): those layers keep
76 questions, and every one of them is already a candidate or a manual exclusion, so they cannot supply ~300
training questions. Training therefore keeps every consultation question that a policy can answer from the
text alone (no attached documents, fits the prompt budget), whatever its topic. The fallback evaluation set
mirrors the candidates instead: the six civil topics, no excluded flags, topic quotas close to the candidate mix.

Layers:
  T1  consultation subset (falvzixun.json)
  T2  drop the 32 phase-1 candidates (candidates.py K)
  T3  drop every question in the same "case cluster" as a candidate. Clusters = connected components of:
      manual '重复' pairs in candidates.py X; character 5-gram containment >= NEAR_DUP; or >= CLUSTER_MIN_SHARED
      shared rare character 8-grams (document frequency <= CLUSTER_MAXDF). The last rule catches the same user
      asking about the same case several times in different words (names, companies, dates recur), which plain
      n-gram overlap misses. It over-merges some contract-review questions that share boilerplate; that only
      removes extra training questions, never leaks.
  T4  drop questions that depend on documents not in the text (funnel flag docs_heavy)
  T5  keep 30 <= length <= MAX_LEN characters (prompt budget: 1024 tokens after the chat template)
  H   fallback evaluation: from T5, six topics, none of the phase-1 excluded flags, a singleton case cluster,
      not a phase-1 manual exclusion (except '主题均衡', dropped only for topic balance), not in
      HOLDOUT_MANUAL_EXCLUDE (our review of the draft holdout), stratified by HOLDOUT_QUOTA, seeded
  H2  (plan B, 2026-12-14) 40 more evaluation questions from the training side, stratified by topic, drawn only
      from questions alone in their case cluster (all topics and flags): the evaluation then also covers the
      training distribution. Evaluation = H + H2 = 60 questions with LexRubric's expert rubrics.
  T6  training = T5 minus every case cluster that contains an H question, minus H2 (216 questions)
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_LEN = 1200
MIN_LEN = 30
NEAR_DUP = 0.15
SEED = 20261212
H2_SIZE = 40          # plan B (2026-12-14): evaluation = H (20, civil topics) + H2 (40, training distribution)
HOLDOUT_QUOTA = {"劳动": 5, "房产": 4, "债权债务": 4, "婚姻家庭继承": 3, "消费": 1, "侵权": 3}   # 20, ~ candidate mix
EXCLUDED_FLAGS = {"criminal", "crossborder", "corporate", "local", "docs_heavy", "academic", "outdated"}
HOLDOUT_OK_MANUAL = {"主题均衡"}
CLUSTER_N, CLUSTER_MAXDF, CLUSTER_MIN_SHARED = 8, 5, 12
# Manual review of the first draft holdout (2026-12-12): not civil consultation, or not answerable as a
# consultation. Reasons only; the question text stays out of git.
HOLDOUT_MANUAL_EXCLUDE = {
    "26199": "administrative law (land expropriation); topic keywords misfired",
    "21371": "administrative law (agency inaction)",
    "43408": "medical-trial death and an administrative complaint against a named physician",
    "43503": "asker is an arbitrator drafting an award, not a consultation",
    "9147": "many real personal names and addresses",
}
SOURCE = {"repo": "https://github.com/foggpoy/LexRubric", "commit": "a65cdbe", "file": "data/falvzixun.json",
          "license": "CC BY-NC 4.0"}


def _literals(path: str, names: tuple[str, ...]) -> dict:
    """Read module-level literals from the phase-1 scripts without executing them (they run on import)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            out[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(names) - set(out)
    if missing:
        raise RuntimeError(f"{path}: could not read {sorted(missing)}")
    return out


def phase1_rules() -> dict:
    lit = _literals(os.path.join(HERE, "funnel_auto.py"), ("TOP", "FLAGS"))
    lit.update(_literals(os.path.join(HERE, "candidates.py"), ("K", "X")))
    return lit


def candidate_ids() -> set[str]:
    return {k[0] for k in phase1_rules()["K"]}


def manual_duplicates() -> set[str]:
    return {k for k, (reason, _) in phase1_rules()["X"].items() if reason == "重复"}


def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", s)


def grams(s: str, n: int = 5) -> set[str]:
    s = _norm(s)
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def containment(a: set[str], b: set[str]) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def case_clusters(rows: dict, manual: dict) -> dict:
    """id -> cluster root (smallest id in the component). See layer T3 in the module docstring."""
    ids = sorted(rows, key=int)
    par = {i: i for i in ids}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[max(ra, rb, key=int)] = min(ra, rb, key=int)

    for k, (reason, note) in manual.items():                       # manual '重复': note names the partner id
        if reason == "重复":
            for partner in re.findall(r"\d{3,6}", note):
                if partner in rows and k in rows:
                    union(k, partner)
    big = {i: grams(rows[i]["q"], CLUSTER_N) for i in ids}
    df = collections.Counter(g for s in big.values() for g in s)
    owners = collections.defaultdict(list)
    for i in ids:
        for g in big[i]:
            if df[g] <= CLUSTER_MAXDF:
                owners[g].append(i)
    shared = collections.Counter()
    for members in owners.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                shared[(members[x], members[y])] += 1
    for (a, b), v in shared.items():
        if v >= CLUSTER_MIN_SHARED:
            union(a, b)
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            if containment(rows[ids[x]]["g"], rows[ids[y]]["g"]) >= NEAR_DUP:
                union(ids[x], ids[y])
    return {i: find(i) for i in ids}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def screen(q: str, top: dict, flags: dict) -> tuple[str, list[str]]:
    hits = {t: sum(q.count(k) for k in ks) for t, ks in top.items()}
    topic = max(hits, key=hits.get) if max(hits.values()) > 0 else "其他"
    return topic, [f for f, p in flags.items() if re.search(p, q)]


def build(dataset_path: str) -> dict:
    rules = phase1_rules()
    cands = {k[0] for k in rules["K"]}
    manual = rules["X"]
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)
    rows = {}
    for x in data:
        q = x["question"].strip()
        topic, fl = screen(q, rules["TOP"], rules["FLAGS"])
        rows[str(x["ID"])] = {"q": q, "len": len(q), "topic": topic, "flags": fl, "g": grams(q)}
    layers = []

    def layer(name, kept, before):
        layers.append({"layer": name, "kept": len(kept), "removed": len(before) - len(kept)})
        return kept

    t1 = sorted(rows, key=int)
    t1 = layer("T1 consultation subset", t1, t1)
    missing = cands - set(rows)
    if missing:
        raise RuntimeError(f"candidates not in dataset: {sorted(missing)}")
    t2 = layer("T2 minus phase-1 candidates", [i for i in t1 if i not in cands], t1)
    root = case_clusters(rows, manual)
    cand_roots = {root[c] for c in cands}
    t3 = layer("T3 minus case clusters of candidates", [i for i in t2 if root[i] not in cand_roots], t2)
    t4 = layer("T4 minus document-dependent", [i for i in t3 if "docs_heavy" not in rows[i]["flags"]], t3)
    t5 = layer(f"T5 length {MIN_LEN}-{MAX_LEN}", [i for i in t4 if MIN_LEN <= rows[i]["len"] <= MAX_LEN], t4)

    size = collections.Counter(root.values())
    eligible = [i for i in t5 if rows[i]["topic"] in HOLDOUT_QUOTA and not set(rows[i]["flags"]) & EXCLUDED_FLAGS
                and size[root[i]] == 1 and i not in HOLDOUT_MANUAL_EXCLUDE
                and (i not in manual or manual[i][0] in HOLDOUT_OK_MANUAL)]
    rng = random.Random(SEED)
    by_topic = collections.defaultdict(list)
    for i in eligible:
        by_topic[rows[i]["topic"]].append(i)
    holdout, short = [], 0
    for t, n in HOLDOUT_QUOTA.items():
        pool = sorted(by_topic[t], key=int)
        rng.shuffle(pool)
        holdout += pool[:n]
        short += max(0, n - len(pool))
    if short:      # a topic ran dry: fill from the remaining eligible questions, largest topics first
        rest = sorted((i for i in eligible if i not in holdout), key=int)
        rng.shuffle(rest)
        holdout += rest[:short]
    holdout = sorted(holdout, key=int)
    layers.append({"layer": "H fallback evaluation (from T5 eligible)", "kept": len(holdout),
                   "eligible": len(eligible)})
    h_roots = {root[h] for h in holdout}
    t6a = [i for i in t5 if root[i] not in h_roots]
    # H2 (2026-12-14, plan B): 40 more evaluation questions drawn from the training side, so the evaluation also
    # covers the training distribution (all topics and flags). Only questions alone in their case cluster are
    # drawn, so removing them never splits a case; quotas proportional to the topics of those singletons.
    singles = [i for i in t6a if size[root[i]] == 1]
    by_t = collections.defaultdict(list)
    for i in singles:
        by_t[rows[i]["topic"]].append(i)
    quota = {t: round(H2_SIZE * len(v) / len(singles)) for t, v in sorted(by_t.items())}
    while sum(quota.values()) != H2_SIZE:                     # rounding: adjust the largest topic
        t = max(quota, key=lambda k: len(by_t[k]))
        quota[t] += 1 if sum(quota.values()) < H2_SIZE else -1
    rng2 = random.Random(SEED + 2)
    h2 = []
    for t in sorted(quota):
        pool = sorted(by_t[t], key=int)
        rng2.shuffle(pool)
        h2 += pool[:quota[t]]
    h2 = sorted(h2, key=int)
    layers.append({"layer": "H2 in-distribution evaluation (singletons of T5 minus H clusters)", "kept": len(h2),
                   "eligible": len(singles)})
    h2_set = set(h2)
    t6 = layer("T6 training = T5 minus case clusters of H and H2", [i for i in t6a if i not in h2_set], t5)
    holdout_part = {**{i: "H" for i in holdout}, **{i: "H2" for i in h2}}
    holdout = sorted(holdout + h2, key=int)
    clusters = collections.defaultdict(list)
    for i in t6:
        clusters[root[i]].append(i)
    layers.append({"layer": "case clusters among training questions", "kept": len(clusters),
                   "multi_question_clusters": sum(len(v) > 1 for v in clusters.values())})

    def entry(i):
        r = rows[i]
        e = {"topic": r["topic"], "len": r["len"], "flags": r["flags"], "sha": sha(r["q"]), "cluster": root[i]}
        if i in holdout_part:
            e["part"] = holdout_part[i]
        return e

    with open(dataset_path, "rb") as f:
        file_sha = hashlib.sha256(f.read()).hexdigest()
    return {"source": {**SOURCE, "sha256": file_sha},
            "params": {"MAX_LEN": MAX_LEN, "MIN_LEN": MIN_LEN, "NEAR_DUP": NEAR_DUP, "SEED": SEED,
                       "CLUSTER": [CLUSTER_N, CLUSTER_MAXDF, CLUSTER_MIN_SHARED], "HOLDOUT_QUOTA": HOLDOUT_QUOTA,
                       "HOLDOUT_MANUAL_EXCLUDE": HOLDOUT_MANUAL_EXCLUDE, "H2_SIZE": H2_SIZE},
            "layers": layers,
            "train": {i: entry(i) for i in t6}, "holdout": {i: entry(i) for i in holdout},
            "candidate_clusters": sorted(cand_roots, key=int),
            "topic_counts": {"train": dict(collections.Counter(rows[i]["topic"] for i in t6)),
                             "holdout": dict(collections.Counter(rows[i]["topic"] for i in holdout))}}


def ids_path(name: str) -> str:
    return os.path.join(HERE, f"rl_{name}_ids.txt")


def read_ids(name: str) -> list[str]:
    with open(ids_path(name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def write_lists(m: dict) -> None:
    for name in ("train", "holdout"):
        with open(ids_path(name), "w", encoding="utf-8") as f:
            f.write(f"# LexRubric falvzixun IDs, phase-2 {name} pool; generated by rl_pool.py, do not edit\n")
            f.write("\n".join(m[name]) + "\n")
    with open(os.path.join(HERE, "rl_pool_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", default="runs/legal/rl_pool")
    ap.add_argument("--write-ids", action="store_true", help="overwrite the committed id lists and manifest")
    ap.add_argument("--check", action="store_true", help="exit 1 if the committed lists differ from a rebuild")
    a = ap.parse_args(argv)
    m = build(a.dataset)
    for L in m["layers"]:
        extra = {k: v for k, v in L.items() if k not in ("layer", "kept")}
        print(f"[layer] {L['layer']}: kept {L['kept']}", extra)
    print("[topics] train", m["topic_counts"]["train"])
    print("[topics] holdout", m["topic_counts"]["holdout"])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=1)
    if a.write_ids:
        write_lists(m)
        print("[ok] wrote", ids_path("train"), ids_path("holdout"))
    if a.check:
        ok = True
        for name in ("train", "holdout"):
            if read_ids(name) != list(m[name]):
                print(f"[FAIL] committed rl_{name}_ids.txt differs from the rebuild")
                ok = False
        with open(os.path.join(HERE, "rl_pool_manifest.json"), encoding="utf-8") as f:
            committed = json.load(f)
        bad = [i for name in ("train", "holdout") for i, e in m[name].items()
               if committed[name].get(i, {}).get("sha") != e["sha"]]
        if bad:
            print(f"[FAIL] question text differs for {len(bad)} ids, e.g. {bad[:5]} (different dataset commit?)")
            ok = False
        print("[ok] id lists and question hashes match" if ok else "[FAIL] see above")
        return 0 if ok else 1
    print(f"[ok] {len(m['train'])} train, {len(m['holdout'])} holdout -> {a.out}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
