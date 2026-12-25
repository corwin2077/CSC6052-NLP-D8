"""Phase 2 as ONE unattended queue on the GPU node. Run from the D8 project dir with the D8 environment
(`source /ai/data/nlp/D8/env.sh` first, so the API key and paths are set).

    $PY rl.py queue start [--gpus 0,1,2,3] [--profile 4b_lora] [--from train] [--set grpo.save_steps=50]
                                                                                # detaches; refuses a second queue
    $PY rl.py queue status                                                      # read-only, any time
    $PY rl.py queue stop                                                        # stops only this queue's processes
    $PY rl.py queue add-gpus --gpus 1,2,3                                       # more GPUs for a running queue
    $PY rl.py queue start --gpus 0 --until train                                # stop after training

Stages, in order (a stage that is already done is skipped, so `start` after a failure resumes):
  preflight    API key, data files, GPUs idle, disk space, judges answer with thinking off (rl.py judge-check)
  prepare      in parallel: auto rubrics for the training set (R5; GPU B + API) | 2-step fake-judge smoke (GPU A)
  smoke        in parallel: 10-step real-judge smoke, rubric (GPU A) and holistic (GPU B); gates below
  train        holistic/rubric x seeds 0,1, one run per GPU (waves when fewer GPUs)
  eval_sample  base model first, then each run's checkpoints, one run per GPU
  eval_score   M6 rubric score + M9 holistic/pairwise (API), exploitation rate for the rubric runs
  export       text-free tables + top-reward samples (server only), then the result zip (`rl.py pack`)

Smoke gates (decided from training signals only, never from the held-out set; thresholds in configs/rl/shared.toml
[queue]): exit code 0; judge parse success >= 95%; mean reward in [0.03, 0.97] (else the policy is too weak/strong
for this judge); share of prompts whose 8 answers all got the same reward <= 0.75; no NaN loss; projected run time
<= 14 h. A failed gate stops the queue with the reason in failure.json; `status` shows it.

State lives in $D8_RUNS/rl/queue/: active.json (pid, process group, code version), stages.json, phase.txt,
exit_code.txt, failure.json, terminal.log, logs/<stage>-<part>.log.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time

from .config import code_version, load_config, project_path, run_name, runs_root

STAGES = ["preflight", "prepare", "smoke", "train", "eval_sample", "eval_score", "export"]
SPECS = [("holistic", 0), ("rubric", 0), ("holistic", 1), ("rubric", 1)]
GATE_DEFAULTS = {"smoke_steps": 10, "parse_success_min": 0.95, "reward_mean_min": 0.03, "reward_mean_max": 0.97,
                 "zero_std_max": 0.75, "max_hours": 14.0, "free_disk_gb": 160, "gpu_busy_mib": 4096,
                 "min_train_questions": 200}       # configs/rl/shared.toml [queue] overrides these


# ----------------------------------------------------------------------------- paths and small helpers

def qdir() -> str:
    return os.path.join(runs_root(), "rl", "queue")


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _read_json(path: str, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, path)


def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _alive(pid: int) -> bool:
    """True only if pid runs THIS queue (checks /proc cmdline, not just kill -0)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return False
    return "rl.py" in cmd and " queue run" in cmd


def _cfg(condition="rubric", profile="", seed=None, overrides=()):
    return load_config(condition, profile=profile or None, seed=seed, overrides=list(overrides))


def _profiles(*ps) -> str:
    return ",".join(p for p in ps if p)


def _rl() -> list[str]:
    return [sys.executable, "-u", os.path.join(project_path({}, ""), "rl.py")]


def _metrics(run_dir: str) -> list[dict]:
    out = []
    try:
        with open(os.path.join(run_dir, "metrics.jsonl"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    except OSError:
        pass
    return out


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else None


def gpu_table() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for line in out.strip().splitlines():
        i, used, total, util = [x.strip() for x in line.split(",")]
        rows.append({"index": int(i), "used_mib": int(used), "total_mib": int(total), "util": int(util)})
    return rows


# ----------------------------------------------------------------------------- the queue process

class Queue:
    def __init__(self, gpus: list[int], profile: str, sets: list[str] = ()):
        self.gpus, self.profile, self.sets = gpus, profile, list(sets)
        self.dir = qdir()
        os.makedirs(os.path.join(self.dir, "logs"), exist_ok=True)
        self.gates = {**GATE_DEFAULTS, **(_cfg(profile=profile, overrides=self.sets).get("queue") or {})}
        self.state = _read_json(os.path.join(self.dir, "stages.json"), {}) or {}
        for s in STAGES:
            self.state.setdefault(s, {"status": "pending"})

    # --- bookkeeping
    def save(self):
        _write_json(os.path.join(self.dir, "stages.json"), self.state)

    def mark(self, stage, status, **kw):
        st = self.state[stage]
        st["status"] = status
        st.update(kw)
        if status == "running":
            st["start"] = _now()
            st.pop("end", None)
            st.pop("note", None)
        else:
            st["end"] = _now()
        self.save()
        _write(os.path.join(self.dir, "phase.txt"), f"{status}:{stage}\n")
        print(f"[{_now()}] {stage}: {status} {kw.get('note', '')}", flush=True)

    def run_names(self) -> list[str]:
        return [run_name(_cfg(c, self.profile, s)) for c, s in SPECS]

    def extra(self) -> list[str]:
        """--set overrides given to `queue start`: passed to every training and evaluation command."""
        return sum((["--set", x] for x in self.sets), [])

    def run_dir(self, name: str) -> str:
        return os.path.join(runs_root(), "rl", name)

    # --- processes
    def spawn(self, args: list[str], log: str, gpu: int | None):
        env = dict(os.environ)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        f = open(os.path.join(self.dir, "logs", log + ".log"), "a", encoding="utf-8")
        f.write(f"\n===== {_now()} gpu={gpu} {' '.join(args)}\n")
        f.flush()
        p = subprocess.Popen(_rl() + args, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             cwd=project_path({}, ""), env=env)
        p._logfile = f
        return p

    @staticmethod
    def wait(procs) -> list[int]:
        rcs = []
        for p in procs:
            rcs.append(p.wait())
            p._logfile.close()
        return rcs

    def extra_gpus(self) -> list[int]:
        """GPUs added while the queue runs (`queue add-gpus`), once nvidia-smi shows them idle."""
        try:
            with open(os.path.join(self.dir, "gpus_extra.txt"), encoding="utf-8") as f:
                want = [int(x) for x in f.read().replace(",", " ").split()]
        except (OSError, ValueError):
            return []
        table = {r["index"]: r for r in gpu_table()}
        return [g for g in want if g not in self.gpus and g in table
                and table[g]["used_mib"] <= self.gates["gpu_busy_mib"]]

    def lanes(self, jobs):
        """jobs: [(args, log)] -> run on self.gpus, one per GPU at a time; returns {log: rc}."""
        pending, running, rcs = list(jobs), {}, {}
        free = list(self.gpus)
        while pending or running:
            for g in self.extra_gpus():
                self.gpus.append(g)
                free.append(g)
                print(f"[{_now()}] GPU {g} added to the queue", flush=True)
            while pending and free:
                args, log = pending.pop(0)
                g = free.pop(0)
                running[log] = (self.spawn(args, log, g), g)
            time.sleep(10)
            for log, (p, g) in list(running.items()):
                if p.poll() is not None:
                    p._logfile.close()
                    rcs[log] = p.returncode
                    free.append(g)
                    del running[log]
        return rcs

    # --- stages
    def preflight(self):
        problems = []
        cfg = _cfg(profile=self.profile)
        key_env = cfg["backends"][cfg["judges"]["train_judge"]["backend"]].get("api_key_env", "")
        if key_env and not os.environ.get(key_env):
            problems.append(f"{key_env} is not set: write /ai/data/nlp/D8/.deepseek_key, then source env.sh")
        for path in ("runs/rl/data/train_placeholder.jsonl", cfg["data"]["eval"]):
            if not os.path.exists(project_path(cfg, path)):
                problems.append(f"missing {project_path(cfg, path)}: run `$PY rl.py data build ...` first")
        table = {r["index"]: r for r in gpu_table()}
        for g in self.gpus:
            if g not in table:
                problems.append(f"GPU {g} not found by nvidia-smi")
            elif table[g]["used_mib"] > self.gates["gpu_busy_mib"]:
                problems.append(f"GPU {g} already uses {table[g]['used_mib']} MiB (another job?); choose idle GPUs "
                                f"with --gpus")
        free_gb = shutil.disk_usage(runs_root()).free / 2**30
        if free_gb < self.gates["free_disk_gb"]:
            problems.append(f"only {free_gb:.0f} GB free under {runs_root()} (checkpoints need about 140 GB); "
                            f"free space or start with --set grpo.save_steps=50")
        if problems:
            return False, "; ".join(problems)
        rc = self.wait([self.spawn(["judge-check"], "preflight-judges", None)])[0]
        if rc:
            return False, "judge-check failed (see logs/preflight-judges.log)"
        return True, f"GPUs {self.gpus} idle, {free_gb:.0f} GB free, judges ok"

    def prepare(self):
        train_auto = project_path({}, "runs/rl/data/train_auto.jsonl")
        jobs = [(["train", "--condition", "rubric", "--profile", _profiles(self.profile, "smoke"), "--overwrite"]
                 + self.extra() + ["--set", "grpo.max_steps=2", "--set", "grpo.save_steps=2"], "prepare-smoke_fake")]
        if not os.path.exists(train_auto):
            jobs.insert(0, (["rubrics", "all"], "prepare-rubrics"))
        rcs = self.lanes(jobs)
        bad = [k for k, v in rcs.items() if v]
        if bad:
            return False, f"failed: {bad} (see logs/)"
        n = sum(1 for line in open(train_auto, encoding="utf-8") if line.strip())
        if n < self.gates["min_train_questions"]:
            return False, f"only {n} training questions have rubrics"
        smoke = self.run_dir(run_name(_cfg("rubric", _profiles(self.profile, "smoke"))))
        s = _read_json(os.path.join(smoke, "summary.json"), {})
        return True, f"{n} training questions with auto rubrics; fake smoke {s.get('steps')} steps, " \
                     f"{s.get('sec_per_step_median')} s/step, peak {s.get('peak_memory_gb', {}).get('device_used_gb')} GB"

    def smoke_gate(self, name: str) -> tuple[bool, str, float | None]:
        d = self.run_dir(name)
        s = _read_json(os.path.join(d, "summary.json"))
        if not s:
            return False, f"{name}: no summary.json", None
        m = _metrics(d)
        judge = dict(s.get("judge", {}))
        if judge.get("parse_success_rate") is None and judge.get("cached", 0) > 0:
            judge["parse_success_rate"] = 1.0          # every verdict came from the cache (only parsed ones are cached)
        reward = _mean([r.get("reward") for r in m])
        zero = _mean([r.get("frac_reward_zero_std") for r in m])
        nan = any(isinstance(r.get("loss"), float) and math.isnan(r["loss"]) for r in m)
        sec = s.get("sec_per_step_median") or 0
        steps = int(_cfg(profile=self.profile, overrides=self.sets).get("grpo", {}).get("max_steps", 200))
        hours = sec * steps / 3600
        g = self.gates
        lo, hi = g["reward_mean_min"], g["reward_mean_max"]
        checks = [
            (judge.get("parse_success_rate") is not None and judge["parse_success_rate"] >= g["parse_success_min"],
             f"judge parse success {judge.get('parse_success_rate')}"),
            (reward is not None and lo <= reward <= hi, f"mean reward {reward if reward is None else round(reward, 3)}"),
            (zero is not None and zero <= g["zero_std_max"],
             f"no-spread share {zero if zero is None else round(zero, 2)}"),
            (not nan, "loss finite" if not nan else "NaN loss"),
            (hours <= g["max_hours"], f"{sec} s/step -> {hours:.1f} h for {steps} steps"),
        ]
        failed = [msg for ok, msg in checks if not ok]
        text = f"{name}: " + ", ".join(msg for _, msg in checks)
        return not failed, (text if not failed else f"{name} FAILED [{'; '.join(failed)}]  ({text})"), hours

    def smoke(self):
        sp = _profiles(self.profile, "smoke_real")
        names = [run_name(_cfg(c, sp)) for c in ("rubric", "holistic")]
        n = int(self.gates["smoke_steps"])
        jobs = [(["train", "--condition", c, "--profile", sp, "--overwrite"] + self.extra() +
                 ["--set", f"grpo.max_steps={n}", "--set", f"grpo.save_steps={n}"], f"smoke-{c}")
                for c in ("rubric", "holistic")]
        rcs = self.lanes(jobs)
        if any(rcs.values()):
            return False, f"smoke runs exited {rcs} (see logs/smoke-*.log and the run dirs' failure.json)"
        results = [self.smoke_gate(n) for n in names]
        note = " | ".join(r[1] for r in results)
        return all(r[0] for r in results), note

    def train(self):
        jobs = []
        for (c, seed), name in zip(SPECS, self.run_names()):
            if _read_json(os.path.join(self.run_dir(name), "summary.json")):
                print(f"[skip] {name} already finished", flush=True)
                continue
            args = ["train", "--condition", c, "--seed", str(seed)] + \
                (["--profile", self.profile] if self.profile else []) + self.extra()
            jobs.append((args, f"train-{name}"))
        rcs = self.lanes(jobs)
        done = [n for n in self.run_names() if _read_json(os.path.join(self.run_dir(n), "summary.json"))]
        conds = {n.rsplit("-s", 1)[0].split("-")[-1] for n in done}
        note = f"finished {done}; exit codes {rcs}"
        if not {"rubric", "holistic"} <= conds:
            return False, note + " -- need at least one finished run per condition"
        self.state["train"]["runs"] = done
        return True, note

    def finished_runs(self) -> list[str]:
        return self.state.get("train", {}).get("runs") or \
            [n for n in self.run_names() if _read_json(os.path.join(self.run_dir(n), "summary.json"))]

    def eval_args(self) -> list[str]:
        return (["--profile", self.profile] if self.profile else []) + self.extra()

    def eval_sample(self):
        runs = self.finished_runs()
        if self.wait([self.spawn(["eval", "sample"] + self.eval_args(), "eval_sample-base", self.gpus[0])])[0]:
            return False, "sampling the base model failed (logs/eval_sample-base.log)"
        rcs = self.lanes([(["eval", "sample", "--runs", r] + self.eval_args(), f"eval_sample-{r}") for r in runs])
        bad = [k for k, v in rcs.items() if v]
        return (not bad), (f"sampled base + {runs}" if not bad else f"failed: {bad}")

    def eval_score(self):
        runs = self.finished_runs()
        if self.wait([self.spawn(["eval", "score", "--runs"] + runs + self.eval_args(), "eval_score", None)])[0]:
            return False, "scoring failed (logs/eval_score.log)"
        rub = [r for r in runs if "-rubric-" in f"-{r}"]
        if rub and self.wait([self.spawn(["eval", "exploit", "--runs"] + rub + self.eval_args(), "eval_exploit",
                                         None)])[0]:
            return False, "exploitation analysis failed (logs/eval_exploit.log)"
        return True, f"scored {runs}"

    def export(self):
        runs = self.finished_runs()
        rcs = self.wait([self.spawn(["eval", "export", "--runs"] + runs + self.eval_args(), "export", None)])
        rcs += self.wait([self.spawn(["eval", "top", "--runs"] + runs + self.eval_args(), "export-top", None)])
        rcs += self.wait([self.spawn(["cost"] + self.extra(), "export-cost", None)])
        if any(rcs):
            return False, "export failed (logs/export*.log)"
        return True, "tables exported"

    def run(self, start_from: str = "", until: str = "") -> int:
        if start_from:
            for s in STAGES[STAGES.index(start_from):]:
                self.state[s] = {"status": "pending"}
            self.save()
        _write(os.path.join(self.dir, "exit_code.txt"), "")
        for stage in STAGES:
            if self.state[stage]["status"] == "done":
                print(f"[skip] {stage} (done)", flush=True)
                continue
            self.mark(stage, "running")
            try:
                ok, note = getattr(self, stage)()
            except Exception as e:                       # record, never swallow
                import traceback
                ok, note = False, f"{type(e).__name__}: {e}"
                traceback.print_exc()
            if not ok:
                self.mark(stage, "failed", note=note)
                _write_json(os.path.join(self.dir, "failure.json"), {"stage": stage, "note": note, "time": _now()})
                _write(os.path.join(self.dir, "exit_code.txt"), "1\n")
                self.pack()
                return 1
            self.mark(stage, "done", note=note)
            if stage == until and stage != STAGES[-1]:
                _write(os.path.join(self.dir, "phase.txt"), f"stopped_after:{stage}\n")
                _write(os.path.join(self.dir, "exit_code.txt"), "0\n")
                self.pack()
                print(f"[{_now()}] stopped after {stage} (--until); resume with `queue start --from "
                      f"{STAGES[STAGES.index(stage) + 1]}`", flush=True)
                return 0
            if stage in ("smoke", "train"):
                self.pack()                              # interim zip the user can bring back any time
        if os.path.exists(os.path.join(self.dir, "failure.json")):
            os.replace(os.path.join(self.dir, "failure.json"), os.path.join(self.dir, "failure.prev.json"))
        _write(os.path.join(self.dir, "phase.txt"), "done\n")
        _write(os.path.join(self.dir, "exit_code.txt"), "0\n")
        self.pack()
        return 0

    def pack(self):
        rc = self.wait([self.spawn(["pack"], "pack", None)])[0]
        if rc:
            print(f"[warn] pack exited {rc} (logs/pack.log)", flush=True)


# ----------------------------------------------------------------------------- commands

def cmd_start(a) -> int:
    d = qdir()
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    act = _read_json(os.path.join(d, "active.json"), {}) or {}
    if act.get("pid") and _alive(int(act["pid"])):
        print(f"[FAIL] a queue is already running (pid {act['pid']}, started {act.get('started')}); "
              f"see `$PY rl.py queue status`")
        return 1
    gpus = [int(x) for x in a.gpus.split(",")] if a.gpus else [r["index"] for r in gpu_table()]
    if not gpus:
        print("[FAIL] no GPU found (nvidia-smi)")
        return 1
    args = _rl() + ["queue", "run", "--gpus", ",".join(map(str, gpus))] + \
        (["--profile", a.profile] if a.profile else []) + (["--from", a.start_from] if a.start_from else []) + \
        (["--until", a.until] if a.until else []) + sum((["--set", x] for x in a.set), [])
    log = open(os.path.join(d, "terminal.log"), "a", encoding="utf-8")
    log.write(f"\n===== {_now()} start {' '.join(args)}\n")
    log.flush()
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         cwd=project_path({}, ""), env=dict(os.environ), start_new_session=True)
    _write_json(os.path.join(d, "active.json"), {"pid": p.pid, "pgid": p.pid, "started": _now(), "gpus": gpus,
                                                 "profile": a.profile, "set": a.set, "code": code_version(),
                                                 "argv": args})
    _write(os.path.join(d, "queue.pid"), f"{p.pid}\n")
    time.sleep(3)
    if p.poll() is not None:
        print(f"[FAIL] the queue exited at once with {p.returncode}; see {d}/terminal.log")
        return 1
    print(f"[ok] queue started: pid {p.pid}, GPUs {gpus}, profile {a.profile or '(default)'}, code {code_version()}")
    print(f"     state: {d}   check: $PY rl.py queue status")
    return 0


def cmd_run(a) -> int:
    import fcntl
    d = qdir()
    lock = open(os.path.join(d, "queue.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("[FAIL] another queue holds the lock")
        return 1
    q = Queue([int(x) for x in a.gpus.split(",")], a.profile, a.set)
    return q.run(a.start_from, a.until)


def _progress(run_dir: str) -> str:
    m = _metrics(run_dir)
    cfg = _read_json(os.path.join(run_dir, "config.resolved.json"), {}) or {}
    total = (cfg.get("grpo") or {}).get("max_steps")
    phase = open(os.path.join(run_dir, "phase.txt")).read().strip() if os.path.exists(
        os.path.join(run_dir, "phase.txt")) else "?"
    if not m:
        return f"{phase}"
    step = m[-1].get("step")
    times = [r["step_time_s"] for r in m[-20:] if r.get("step_time_s")]
    sec = sorted(times)[len(times) // 2] if times else None
    eta = f", ETA {(total - step) * sec / 3600:.1f} h" if sec and total else ""
    rew = _mean([r.get("reward") for r in m[-10:]])
    return (f"{phase}, step {step}/{total}, {sec if sec is None else round(sec, 1)} s/step{eta}, reward(last 10 logs) "
            f"{rew if rew is None else round(rew, 3)}")


def cmd_status(a) -> int:
    d = qdir()
    act = _read_json(os.path.join(d, "active.json"), {}) or {}
    st = _read_json(os.path.join(d, "stages.json"), {}) or {}
    if not act:
        print(f"[info] no queue has been started ({d})")
        return 0
    pid = int(act.get("pid", 0))
    phase = open(os.path.join(d, "phase.txt")).read().strip() if os.path.exists(os.path.join(d, "phase.txt")) else "?"
    ec = open(os.path.join(d, "exit_code.txt")).read().strip() if os.path.exists(os.path.join(d, "exit_code.txt")) else ""
    print(f"queue pid {pid} {'RUNNING' if _alive(pid) else 'not running'}; phase {phase}; exit code {ec or '-'}; "
          f"started {act.get('started')}; GPUs {act.get('gpus')}; profile {act.get('profile') or '(default)'}; "
          f"code {act.get('code')}")
    for s in STAGES:
        x = st.get(s, {})
        print(f"  {s:12s} {x.get('status', 'pending'):8s} {x.get('start', '') or '':19s} {x.get('end', '') or '':19s} "
              f"{x.get('note', '')}")
    prof = act.get("profile") or ""
    for c, seed in SPECS:
        name = run_name(_cfg(c, prof, seed))
        rd = os.path.join(runs_root(), "rl", name)
        if os.path.isdir(rd):
            print(f"  run {name}: {_progress(rd)}")
    fail = _read_json(os.path.join(d, "failure.json"))
    if fail and not _alive(pid):
        print(f"[FAIL] stage {fail['stage']}: {fail['note']}")
    for r in gpu_table():
        print(f"  GPU {r['index']}: {r['used_mib']}/{r['total_mib']} MiB, util {r['util']}%")
    out = os.path.join(os.path.dirname(runs_root()), "outbox", "d8rl-results.zip")
    if os.path.exists(out):
        print(f"  result zip: {out} ({dt.datetime.fromtimestamp(os.path.getmtime(out)):%m-%d %H:%M})")
    return 0


def cmd_stop(a) -> int:
    act = _read_json(os.path.join(qdir(), "active.json"), {}) or {}
    pid = int(act.get("pid", 0))
    if not pid or not _alive(pid):
        print("[info] no running queue")
        return 0
    os.killpg(int(act.get("pgid", pid)), signal.SIGTERM)       # the queue and the jobs it started, nothing else
    print(f"[ok] sent SIGTERM to process group {act.get('pgid', pid)}; `queue status` shows what finished")
    return 0


def cmd_add_gpus(a) -> int:
    """Give a running queue more GPUs: it starts the next waiting job on each as soon as nvidia-smi shows it idle."""
    if not a.gpus:
        print("[FAIL] --gpus 1,2,3")
        return 1
    path = os.path.join(qdir(), "gpus_extra.txt")
    old = []
    if os.path.exists(path):
        old = [x for x in open(path, encoding="utf-8").read().replace(",", " ").split()]
    new = sorted({*old, *[x.strip() for x in a.gpus.split(",") if x.strip()]}, key=int)
    _write(path, ",".join(new) + "\n")
    print(f"[ok] the queue may also use GPUs {new} (idle ones are taken at the next free slot)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="D8 phase-2 unattended queue")
    ap.add_argument("cmd", choices=["start", "run", "status", "stop", "add-gpus"])
    ap.add_argument("--gpus", default="", help="comma-separated GPU indices (default: all GPUs nvidia-smi lists)")
    ap.add_argument("--profile", default="", help="e.g. 4b_lora or pilot; applied to every training/eval stage")
    ap.add_argument("--from", dest="start_from", default="", choices=[""] + STAGES,
                    help="redo this stage and every later one")
    ap.add_argument("--until", default="", choices=[""] + STAGES, help="stop after this stage")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="config override for every training/eval command, e.g. grpo.save_steps=50")
    a = ap.parse_args(argv)
    return {"start": cmd_start, "run": cmd_run, "status": cmd_status, "stop": cmd_stop,
            "add-gpus": cmd_add_gpus}[a.cmd](a)
