"""Phase-2 config (R0): shared.toml + one profile + one condition + --set overrides -> one resolved dict.

    resolved = shared ⊕ profiles[<profile>] ⊕ conditions[<condition>] ⊕ CLI --set key=value

- conditions.toml holds the experiment conditions (holistic vs rubric). They may differ ONLY in the keys listed
  in `varies` (invariant 1: one change); tests/test_rl_contract.py enforces this.
- profiles hold operational settings applied equally to every condition (smoke run, pilot, 0.6B fallback,
  fallback evaluation set, fake judge before the relay model list arrives).
- Data paths, model names, judge endpoints and hyper-parameters are read from here only; swapping data or
  models means editing TOML, not code.
- configs/rl/local.toml (gitignored, optional) is merged right after shared.toml for machine-specific values only,
  e.g. `[policy] model = "/home/me/models/Qwen3-1.7B"`. Tests ignore it when D8_RL_NO_LOCAL=1.
"""
from __future__ import annotations

import copy
import json
import os

try:
    import tomllib
except ModuleNotFoundError:          # Python 3.10 on the GPU server
    import tomli as tomllib          # type: ignore

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))  # D8 project dir (resolved)


def code_version() -> str:
    """Release name from the server package (<root>/VERSION, written at deploy), else the git commit."""
    v = os.path.join(HERE, "..", "..", "..", "VERSION")
    if os.path.exists(v):
        with open(v, encoding="utf-8") as f:
            return f.read().strip()
    try:
        import subprocess
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE,
                              timeout=10).stdout.strip()
    except Exception:
        return ""
DEFAULT_DIR = os.path.join(HERE, "configs", "rl")


def _load(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def set_dotted(d: dict, key: str, value) -> None:
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
        if not isinstance(cur, dict):
            raise ValueError(f"cannot set {key}: {p} is not a table")
    cur[parts[-1]] = value


def get_dotted(d: dict, key: str, default=None):
    cur = d
    for p in key.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v and not k.endswith("_kwargs") and k != "extra_body":
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def parse_value(text: str):
    """CLI values: JSON if it parses (numbers, true/false, lists, {"a":1}), else the raw string."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def load_config(condition: str, *, profile: str | None = None, seed: int | None = None,
                overrides: list[str] | None = None, config_dir: str = DEFAULT_DIR) -> dict:
    shared = _load(os.path.join(config_dir, "shared.toml"))
    conds = _load(os.path.join(config_dir, "conditions.toml"))
    cfg = copy.deepcopy(shared)
    applied = []
    local = os.path.join(config_dir, "local.toml")       # gitignored, machine-specific (e.g. a local model path)
    if os.path.exists(local) and os.environ.get("D8_RL_NO_LOCAL") != "1":
        for k, v in _flatten(_load(local)).items():
            set_dotted(cfg, k, v)
            applied.append(("local.toml", k, v))
    profiles = [p.strip() for p in (profile or "").split(",") if p.strip()]   # e.g. "smoke,small"
    for name in profiles:
        prof = conds.get("profiles", {}).get(name)
        if prof is None:
            raise ValueError(f"unknown profile {name!r}; have {sorted(conds.get('profiles', {}))}")
        for k, v in prof.items():
            set_dotted(cfg, k, v)
            applied.append((f"profile:{name}", k, v))
    cond = conds.get("conditions", {}).get(condition)
    if cond is None:
        raise ValueError(f"unknown condition {condition!r}; have {sorted(conds.get('conditions', {}))}")
    for k, v in cond.items():
        set_dotted(cfg, k, v)
        applied.append(("condition", k, v))
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        set_dotted(cfg, k.strip(), parse_value(v.strip()))
        applied.append(("cli", k.strip(), v.strip()))
    if seed is not None:
        set_dotted(cfg, "project.seed", int(seed))
    cfg["_meta"] = {"condition": condition, "profile": "+".join(profiles), "applied": applied,
                    "varies": conds.get("varies", [])}
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    kind = get_dotted(cfg, "reward.kind")
    if kind not in ("holistic", "rubric"):
        raise ValueError(f"reward.kind must be holistic or rubric, got {kind!r}")
    judge = get_dotted(cfg, "reward.judge")
    if judge not in cfg.get("judges", {}):
        raise ValueError(f"reward.judge {judge!r} not in [judges]")
    jb = cfg["judges"][judge]["backend"]
    if jb not in cfg.get("backends", {}):
        raise ValueError(f"judge {judge} uses unknown backend {jb!r}")
    g = cfg.get("grpo", {})
    eff = g.get("per_device_train_batch_size", 1) * g.get("gradient_accumulation_steps", 1)
    if eff % g.get("num_generations", 1):
        raise ValueError(f"per_device_train_batch_size * gradient_accumulation_steps ({eff}) must be divisible "
                         f"by num_generations ({g.get('num_generations')})")


def run_name(cfg: dict) -> str:
    m = cfg["_meta"]
    name = f"{m['condition']}-s{get_dotted(cfg, 'project.seed', 0)}"
    return f"{m['profile']}-{name}" if m["profile"] else name


def runs_root() -> str:
    """Where `runs/` lives: $D8_RUNS on the server (persistent disk, outside the git checkout), else ./runs."""
    return os.environ.get("D8_RUNS") or os.path.join(HERE, "runs")


def project_path(cfg: dict, rel: str) -> str:
    if os.path.isabs(rel):
        return rel
    if rel == "runs" or rel.startswith("runs/"):
        return os.path.join(runs_root(), rel[5:])
    return os.path.join(HERE, rel)


def prompts_per_step(cfg: dict) -> int:
    g = cfg["grpo"]
    return g["per_device_train_batch_size"] * g["gradient_accumulation_steps"] // g["num_generations"]


def build_backend(cfg: dict, name: str, extra_body: dict | None = None):
    """extra_body: per-judge request fields merged over the backend's (judges.<j>.extra_body)."""
    spec = cfg["backends"][name]
    t = spec["type"]
    if t == "fake":
        from .fake_judge import FakeJudgeBackend
        return FakeJudgeBackend(latency_s=spec.get("latency_s", 0.0), fail_rate=spec.get("fail_rate", 0.0))
    if t == "openai":
        from nlpr.llm import OpenAICompatibleBackend
        if "FILL" in spec["base_url"]:
            raise ValueError(f"backend {name}: base_url not filled in (configs/rl/shared.toml)")
        return OpenAICompatibleBackend(spec["base_url"], spec.get("api_key_env", ""),
                                       timeout=int(spec.get("timeout_s", 120)),
                                       max_retries=int(spec.get("http_retries", 4)),
                                       extra_body={**(spec.get("extra_body") or {}), **(extra_body or {})})
    raise ValueError(f"unknown backend type {t!r}")


def build_reward(cfg: dict, run_dir: str | None, *, judge: str | None = None, kind: str | None = None,
                 tag: str = "train"):
    """The training reward (defaults from [reward]); evaluation reuses it with another judge / kind."""
    from ..reward import JudgeReward
    r = cfg["reward"]
    judge = judge or r["judge"]
    kind = kind or r["kind"]
    jspec = cfg["judges"][judge]
    if "FILL" in jspec["model"]:
        raise ValueError(f"judge {judge}: model not filled in (configs/rl/shared.toml)")
    price = cfg.get("prices", {}).get(judge, {})
    tdir = os.path.join(run_dir, "telemetry") if run_dir else None
    cache_dir = project_path(cfg, get_dotted(cfg, "project.cache_dir", "runs/rl/cache"))
    return JudgeReward(
        kind, build_backend(cfg, jspec["backend"], jspec.get("extra_body")), jspec["model"],
        domain=r.get("domain", "Chinese legal consultation"),
        partial_credit=r.get("partial_credit", 0.5), max_retries=r.get("max_retries", 3),
        max_concurrency=r.get("max_concurrency", 32), temperature=r.get("temperature", 0.0),
        max_tokens=jspec.get("max_tokens") or r.get(f"max_tokens_{kind}"),
        variant=json.dumps(jspec.get("extra_body") or {}, sort_keys=True),
        cache_path=os.path.join(cache_dir, f"{judge}-{kind}.jsonl") if r.get("cache", True) else None,
        telemetry_path=os.path.join(tdir, f"{tag}_{judge}_{kind}.jsonl") if tdir else None,
        price_in=price.get("input_per_m", 0.0), price_out=price.get("output_per_m", 0.0),
        price_cached=price.get("cached_input_per_m"),
        store_completions=r.get("store_completions", True), do_strip_think=r.get("strip_think", True),
        name=f"{kind}_{judge}",
    )
