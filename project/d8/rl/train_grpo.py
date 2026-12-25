"""R3 / R6: GRPO training of M7 with TRL's GRPOTrainer and vLLM colocated on the same GPU.

From the D8 project dir, one GPU per run:

    CUDA_VISIBLE_DEVICES=0 python3 rl.py train --condition rubric --profile smoke          # R3: fake judge, 20 steps
    CUDA_VISIBLE_DEVICES=0 python3 rl.py train --condition rubric --seed 0                 # R6: full run
    python3 rl.py train --condition rubric --profile smoke --dry-run                       # CPU: config + data + reward

Everything goes to runs/rl/<run name>/:
    config.resolved.json   resolved config, versions, git commit, GRPOConfig keys that were skipped
    metrics.jsonl          one line per logged step: TRL logs (reward mean/std, frac_reward_zero_std, completion
                           length, clipped ratio, entropy, ...) + judge/* metrics + step time + GPU memory
    telemetry/train_*.jsonl  one line per judged completion (reward, labels, evidence, latency, tokens, text)
    checkpoints/checkpoint-<step>/  model only (stored in bf16), every save_steps
    final/                 final weights
    summary.json           wall time, sec/step, peak memory, judge success rate and cost
and one RunRecord is appended to runs/rl/ledger.jsonl (invariant 2).

KL: beta = 0 (D23), so TRL loads no reference model and logs no KL; KL to M8 is computed offline on the
checkpoints in R7.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import subprocess
import sys
import time

from .. import templates as T
from .config import build_reward, get_dotted, load_config, project_path, prompts_per_step, run_name
from .contract import EVAL_SOURCES, TRAIN_SOURCES, ContractError, check_independent, read_samples, to_trl_row

MIN_TRL = (1, 10)     # unscorable (None) rewards are masked out of the group baseline from TRL 1.10 on


def _git_commit() -> str:
    from .config import code_version
    return code_version()


def _version(mod: str) -> str:
    try:
        return __import__(mod).__version__
    except Exception:
        return ""


def split_grpo_kwargs(grpo: dict, known: set[str]) -> tuple[dict, dict]:
    """Keep the [grpo] keys the installed GRPOConfig knows; return (kwargs, skipped)."""
    kw = {k: v for k, v in grpo.items() if k in known}
    skipped = {k: v for k, v in grpo.items() if k not in known}
    return kw, skipped


def to_bf16(ckpt_dir: str) -> float:
    """Rewrite a model-only checkpoint's fp32 weights as bf16 (halves disk: ~3.4 GB for 1.7B).

    The trainer keeps fp32 master weights; checkpoints are only for evaluation with vLLM in bf16, and with
    save_only_model they cannot resume training anyway. Returns the size in GB after conversion.
    """
    import torch
    from safetensors.torch import load_file, save_file
    total = 0
    for fn in sorted(os.listdir(ckpt_dir)):
        path = os.path.join(ckpt_dir, fn)
        if fn.endswith(".safetensors"):
            sd = load_file(path)
            if any(t.dtype == torch.float32 for t in sd.values()):
                sd = {k: (t.to(torch.bfloat16) if t.dtype == torch.float32 else t).contiguous() for k, t in sd.items()}
                tmp = path + ".tmp"
                save_file(sd, tmp, metadata={"format": "pt"})
                os.replace(tmp, path)
            total += os.path.getsize(path)
    cfg_path = os.path.join(ckpt_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            mc = json.load(f)
        for k in ("torch_dtype", "dtype"):
            if k in mc:
                mc[k] = "bfloat16"
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(mc, f, indent=2)
    idx_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            idx = json.load(f)
        idx.setdefault("metadata", {})["total_size"] = total
        with open(idx_path, "w", encoding="utf-8") as f:
            json.dump(idx, f, indent=2)
    return total / 2**30


def _parse_version(v: str) -> tuple[int, int]:
    parts = (v.split("+")[0].split(".") + ["0", "0"])[:2]
    return tuple(int("".join(ch for ch in p if ch.isdigit()) or 0) for p in parts)


def dry_run(cfg: dict, reward, samples: list) -> dict:
    """No GPU: score two made-up completions for two questions through the configured reward."""
    rows = [to_trl_row(s, T.POLICY_SYSTEM) for s in samples[:2]]
    prompts, comps, rubrics, ids = [], [], [], []
    for r in rows:
        for text in ("根据《民法典》相关规定，建议先保存证据并与对方协商；协商不成可以申请仲裁或起诉。", "不清楚。"):
            prompts.append(r["prompt"])
            comps.append([{"role": "assistant", "content": text}])
            rubrics.append(r["rubric"])
            ids.append(r["id"])
    out = reward(prompts, comps, rubric=rubrics, id=ids, step=-1)
    return {"rewards": out, "judge": reward.summary()}


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main(argv=None) -> int:
    """Wraps _main so every run dir ends with phase.txt and exit_code.txt (and failure.json on error)."""
    state = {"run_dir": None}
    try:
        rc = _main(argv, state)
    except BaseException as e:      # noqa: BLE001 - record, then re-raise
        if state["run_dir"]:
            import traceback
            _write(os.path.join(state["run_dir"], "phase.txt"), "failed\n")
            _write(os.path.join(state["run_dir"], "exit_code.txt"), "1\n")
            _write(os.path.join(state["run_dir"], "failure.json"),
                   json.dumps({"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]},
                              ensure_ascii=False, indent=1))
        raise
    if state["run_dir"]:
        _write(os.path.join(state["run_dir"], "phase.txt"), ("done" if rc == 0 else "failed") + "\n")
        _write(os.path.join(state["run_dir"], "exit_code.txt"), f"{rc}\n")
    return rc


def _main(argv, state) -> int:
    ap = argparse.ArgumentParser(description="GRPO training (D8 phase 2)")
    ap.add_argument("--condition", required=True, help="holistic | rubric (configs/rl/conditions.toml)")
    ap.add_argument("--profile", default="", help="comma-separated profiles, e.g. smoke or smoke,small")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override any config key")
    ap.add_argument("--dry-run", action="store_true", help="no GPU: check config, data and reward, then exit")
    ap.add_argument("--overwrite", action="store_true", help="redo a finished run (the old dir is kept, renamed)")
    a = ap.parse_args(argv)

    cfg = load_config(a.condition, profile=a.profile or None, seed=a.seed, overrides=a.set)
    name = run_name(cfg)
    run_dir = project_path(cfg, os.path.join(cfg["project"]["run_root"], name))
    if a.dry_run:
        run_dir = os.path.join(run_dir, "dry-run")
    elif os.path.exists(os.path.join(run_dir, "summary.json")) and not a.overwrite:
        print(f"[FAIL] {run_dir} already finished; pass --overwrite to redo it (the old dir is kept, renamed)")
        return 1
    elif os.path.exists(run_dir):      # never append to an old run's logs; keep it, renamed
        old = f"{run_dir}.prev-{dt.datetime.now():%m%d-%H%M%S}"
        os.rename(run_dir, old)
        print(f"[warn] moved the previous {name} to {old}")
    os.makedirs(run_dir, exist_ok=True)
    state["run_dir"] = run_dir
    _write(os.path.join(run_dir, "phase.txt"), "preparing\n")

    train = read_samples(project_path(cfg, cfg["data"]["train"]), TRAIN_SOURCES)
    eval_path = project_path(cfg, cfg["data"]["eval"])
    if os.path.exists(eval_path):
        ev = read_samples(eval_path, EVAL_SOURCES)
        check_independent(train, ev, allow_same_source=False)
        print(f"[ok] train {len(train)} / eval {len(ev)} questions are disjoint; rubric sources "
              f"{sorted({s.rubric_source for s in train})} vs {sorted({s.rubric_source for s in ev})}")
    else:
        print(f"[warn] eval file {eval_path} not built yet; independence not checked")
    if cfg["reward"]["kind"] == "rubric" and any(s.rubric_source == "placeholder" for s in train) \
            and cfg["reward"]["judge"] != "fake":
        raise ContractError("placeholder rubrics are only for the fake-judge smoke test")

    reward = build_reward(cfg, run_dir)
    print(f"[ok] run {name}: reward {reward.__name__}, {len(train)} training questions, "
          f"{prompts_per_step(cfg)} prompts x {cfg['grpo']['num_generations']} completions per step")

    if a.dry_run:
        res = dry_run(cfg, reward, train)
        print("[dry-run] rewards", [None if r is None else round(r, 3) for r in res["rewards"]])
        print("[dry-run] judge", json.dumps(res["judge"], ensure_ascii=False))
        reward.close()
        return 0

    # ---- GPU part (imports here so the CPU test suite never needs torch / trl)
    import torch
    import trl
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    if _parse_version(trl.__version__) < MIN_TRL:
        print(f"[FAIL] trl {trl.__version__} < {'.'.join(map(str, MIN_TRL))}: None rewards would become 0. "
              f"pip install -r requirements-gpu.txt")
        return 1
    cuda = torch.cuda.is_available()
    if not cuda and os.environ.get("D8_RL_ALLOW_CPU") != "1":    # CPU only for the tiny-model plumbing test
        print("[FAIL] no CUDA device")
        return 1

    pol = cfg["policy"]
    need = float(pol.get("min_free_gpu_gb", 0))
    if cuda and need:      # shared GPU: never start a run that will OOM later, never touch other processes
        free_gb = torch.cuda.mem_get_info()[0] / 2**30
        if free_gb < need:
            print(f"[FAIL] GPU has {free_gb:.1f} GB free, this run needs about {need:.0f} GB "
                  f"(policy.min_free_gpu_gb). Use a free GPU or a smaller profile (small / lora).")
            return 3
    revision = pol.get("revision") or None
    tok = AutoTokenizer.from_pretrained(pol["model"], revision=revision)
    system = T.POLICY_SYSTEM if pol.get("system_prompt", True) else None
    think = {"enable_thinking": bool(pol.get("enable_thinking", False))}

    def render(msgs):      # Qwen3: enable_thinking=False puts an empty <think></think> in the prompt
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **think)

    max_pt = int(get_dotted(cfg, "data.max_prompt_tokens", 1024))
    rows, dropped = [], []
    for s in train:
        row = to_trl_row(s, system, render=render)
        n_tok = len(tok(row["prompt"], add_special_tokens=False)["input_ids"])
        (rows if n_tok <= max_pt else dropped).append(row)
    print(f"[ok] {len(rows)} prompts fit in {max_pt} tokens; dropped {len(dropped)}")
    ds = Dataset.from_list(rows)

    known = {f.name for f in dataclasses.fields(GRPOConfig)}
    kw, skipped = split_grpo_kwargs(cfg["grpo"], known)
    if skipped:
        print(f"[warn] GRPOConfig in trl {trl.__version__} does not know {sorted(skipped)}; skipped")
    seed = int(cfg["project"]["seed"])
    kw.update(output_dir=os.path.join(run_dir, "checkpoints"), seed=seed, data_seed=seed, run_name=name)
    # fp32 master weights (bf16 autocast for compute): with lr 1e-6, bf16 weights would silently drop updates
    import transformers
    dtype_key = "dtype" if _parse_version(transformers.__version__) >= (5, 0) else "torch_dtype"
    model_init = {dtype_key: "float32", **({"revision": revision} if revision else {})}
    if "model_init_kwargs" in known:
        kw["model_init_kwargs"] = {**model_init, **(kw.get("model_init_kwargs") or {})}
    args = GRPOConfig(**kw)

    peft_config = None
    if get_dotted(cfg, "lora.enabled", False):
        from peft import LoraConfig
        lc = cfg["lora"]
        peft_config = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                 target_modules=lc["target_modules"], task_type="CAUSAL_LM")

    resolved = {k: v for k, v in cfg.items()}
    resolved["_runtime"] = {"run_dir": run_dir, "git_commit": _git_commit(), "started": dt.datetime.now().isoformat(),
                            "versions": {m: _version(m) for m in ("torch", "trl", "transformers", "vllm", "datasets",
                                                                  "accelerate", "peft")},
                            "grpo_skipped": skipped, "prompts_dropped": [r["id"] for r in dropped],
                            "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
                            "judge_template": T.JUDGE_TEMPLATE_VERSION}
    with open(os.path.join(run_dir, "config.resolved.json"), "w", encoding="utf-8") as f:
        json.dump(resolved, f, ensure_ascii=False, indent=1, default=str)

    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    peak = {"device_used_gb": 0.0, "torch_max_alloc_gb": 0.0, "torch_max_reserved_gb": 0.0}
    step_times: list[float] = []

    class MetricsCallback(TrainerCallback):
        def __init__(self):
            self.t = None

        def on_step_begin(self, args, state, control, **kw):
            self.t = time.time()

        def on_step_end(self, args, state, control, **kw):
            if self.t is not None:
                step_times.append(time.time() - self.t)

        def on_log(self, args, state, control, logs=None, **kw):
            free, total = torch.cuda.mem_get_info() if cuda else (0, 0)
            mem = {"device_used_gb": (total - free) / 2**30,
                   "torch_max_alloc_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
                   "torch_max_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if cuda else 0.0}
            for k, v in mem.items():
                peak[k] = max(peak[k], v)
            rec = {"step": state.global_step, "time": time.time(),
                   "step_time_s": step_times[-1] if step_times else None,
                   **{f"mem/{k}": round(v, 3) for k, v in mem.items()}, **(logs or {})}
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")

        def on_save(self, args, state, control, **kw):
            ck = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            if cfg["project"].get("bf16_checkpoints", True) and os.path.isdir(ck) and state.is_world_process_zero:
                gb = to_bf16(ck)
                print(f"[ok] checkpoint-{state.global_step} stored in bf16 ({gb:.1f} GB)")

    trainer = GRPOTrainer(model=pol["model"], reward_funcs=[reward], args=args, train_dataset=ds,
                          processing_class=tok, peft_config=peft_config, callbacks=[MetricsCallback()])
    started = time.time()
    t_iso = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    _write(os.path.join(run_dir, "phase.txt"), "training\n")
    trainer.train()
    wall = time.time() - started
    trainer.save_model(os.path.join(run_dir, "final"))
    if cfg["project"].get("bf16_checkpoints", True):
        to_bf16(os.path.join(run_dir, "final"))
    reward.close()

    steps = int(trainer.state.global_step)
    per_step = sorted(step_times[1:]) or step_times
    judge = reward.summary()
    summary = {"run": name, "condition": cfg["_meta"]["condition"], "profile": cfg["_meta"]["profile"], "seed": seed,
               "steps": steps, "wall_s": round(wall, 1), "gpu": resolved["_runtime"]["gpu"],
               "sec_per_step_median": round(per_step[len(per_step) // 2], 2) if per_step else None,
               "sec_per_step_max": round(max(per_step), 2) if per_step else None,
               "peak_memory_gb": {k: round(v, 2) for k, v in peak.items()},
               "judge": judge, "versions": resolved["_runtime"]["versions"],
               "prompts_dropped": len(dropped), "git_commit": resolved["_runtime"]["git_commit"]}
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)

    from nlpr.ledger import Ledger, config_hash, now
    from nlpr.schemas import RunRecord
    clean = {k: v for k, v in cfg.items() if k != "_meta"}
    Ledger(project_path(cfg, cfg["project"]["ledger"])).append(RunRecord(
        run_id=name + "-" + t_iso, project="D8", stage="grpo", condition=cfg["_meta"]["condition"], seed=seed,
        gpu_type=summary["gpu"], n_gpus=1, gpu_hours=wall / 3600, steps=steps,
        samples_seen=steps * prompts_per_step(cfg) * cfg["grpo"]["num_generations"], unique_prompts=len(rows),
        api_calls=int(judge["calls"]), api_cost_usd=float(judge["est_cost_usd"]), started=t_iso, finished=now(),
        config_hash=config_hash(clean), notes=f"profile={cfg['_meta']['profile']} reward={reward.__name__}"))
    print(f"[ok] {name}: {steps} steps in {wall / 60:.1f} min; median {summary['sec_per_step_median']} s/step; "
          f"peak device memory {summary['peak_memory_gb']['device_used_gb']} GB; "
          f"judge parse success {judge['parse_success_rate']}, None {judge['none']}")
    print(f"[ok] wrote {run_dir}/summary.json and metrics.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
