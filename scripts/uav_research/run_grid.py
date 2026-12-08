#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Launch L1 x L2 x seed training runs, one job per GPU at a time.

A seed is one complete, independent training run (4096 parallel envs are NOT 4096 samples).
Every run is recorded in <log_root>/grid_manifest.csv with the git commit it was trained from;
by default the script refuses to start from a dirty working tree so "which code produced run 47"
always has an answer. Tag the commit of each batch (git tag grid-YYYYMMDD) before launching.

Examples (run from the IsaacLab root, inside the env_isaaclab conda env). install.sh replaces Isaac Lab's train.py and
play.py with ours; these two files do not count as uncommitted changes.

  # one cell of the article, GRU with DC-lambda, seeds 1-5, on two GPUs
  python scripts/uav_research/run_grid.py --tasks Isaac-UAV-SAR-Arena12-Direct-v0 --l2 gru --l1 dualclip_lamsched \
      --seeds 1 2 3 4 5 --gpus 0 1

  # the main grid of the article (6 networks x 4 PPO versions x 5 seeds); run_batch.sh all does this with GPU-memory-
  # aware placement and the tests that follow
  python scripts/uav_research/run_grid.py --tasks Isaac-UAV-SAR-Arena12-Direct-v0 \
      --l2 mlp lstm gru gtrxl xlstm mamba --l1 ppo dualclip lamsched dualclip_lamsched --seeds 1 2 3 4 5 --gpus 0 1

  # add --dry-run to print the commands only

Run folders are logs/rsl_rl/sar_arena12_<l2>_<l1>/<date>_<time>_<l2>_<l1>_s<seed>/. A run that already has its final
checkpoint, in such a folder or in the undated folder <l2>_<l1>_s<seed>/ of trained_policies.zip, is skipped.

Resume-safe: a run whose stdout log (logs/rsl_rl/_grid_stdout/<task>_<run_name>.log) ends with
"Training time:", or whose folder holds its final checkpoint, is finished and is skipped. A run that was cut off
(power failure, reboot, kill) continues from its latest complete checkpoint in a new folder; the earlier part is moved
to logs/rsl_rl/_resumed_parts/ (a part without any checkpoint to logs/rsl_rl/_interrupted/), so partial runs are never
mixed with complete ones. After an interruption just relaunch the same command.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import os
import re
import queue
import subprocess
import sys
import threading
import time
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRAIN = os.path.join(ROOT, "scripts", "reinforcement_learning", "rsl_rl", "train.py")


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def experiment_dir(log_root: str, task: str, l2: str, l1: str) -> str | None:
    """Log directory used by the task's agent config (experiment_name = <task_tag>_<l2>_<l1>)."""
    if "UAV-SAR-Outdoor" in task or "UAV-SAR-Indoor" in task or "UAV-SAR-Arena" in task:  # own folders, outside the 12 m globs (uav_sar_*)
        return os.path.join(log_root, outdoor_experiment(task, l2, l1))
    tag = "uav_sar" if "UAV-SAR" in task else "quadcopter" if "Quadcopter" in task else None
    return os.path.join(log_root, f"{tag}_{l2}_{l1}") if tag else None


def outdoor_experiment(task: str, l2: str, l1: str) -> str:
    """sar_outdoor<size>_<l2>_<l1> (outdoor), sar_indoor<size>_<l2>_<l1> (indoor building) or sar_arena<size>_<l2>_<l1>
    (12 m arena with the indoor localisation)."""
    where = "Outdoor" if "Outdoor" in task else "Indoor" if "Indoor" in task else "Arena"
    size = "".join(ch for ch in task.split(where)[1].split("-")[0] if ch.isdigit())
    tag = ("privpos" if "PrivPos" in task else "fs120" if "FS120" in task else "estpos" if "EstPos" in task
           else "") if where == "Arena" else "" # controls
    return f"sar_{where.lower()}{size}{tag}_{l2}_{l1}"


def is_finished(stdout_log: str) -> bool:
    if not os.path.isfile(stdout_log):
        return False
    with open(stdout_log, "rb") as f:
        f.seek(max(0, os.path.getsize(stdout_log) - 200_000))
        return b"Training time:" in f.read()


def _checkpoints(run_dir: str) -> list[int]:
    return sorted(int(m.group(1)) for f in os.listdir(run_dir) if (m := re.fullmatch(r"model_(\d+)\.pt", f)))


_CK_OK: dict[tuple, bool] = {}


def checkpoint_ok(path: str) -> bool:
    """True if a checkpoint file is complete (torch.save writes a zip; a kill during the write leaves it truncated)."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _CK_OK:
        try:
            with zipfile.ZipFile(path) as z:
                _CK_OK[key] = z.testzip() is None
        except (zipfile.BadZipFile, OSError):
            _CK_OK[key] = False
    return _CK_OK[key]


def _planned_total(run_dir: str) -> int | None:
    """Total iterations the run was meant to reach: its start checkpoint (if it was itself a resume) + max_iterations."""
    path = os.path.join(run_dir, "params", "agent.yaml")
    if not os.path.isfile(path):
        return None
    text = open(path).read()
    mi = re.search(r"^max_iterations:\s*(\d+)", text, re.M)
    if not mi:
        return None
    start = 0
    if re.search(r"^resume:\s*true", text, re.M):
        lc = re.search(r"^load_checkpoint:\s*model_(\d+)\.pt", text, re.M)
        start = int(lc.group(1)) if lc else 0
    return start + int(mi.group(1))


def same_run(name: str, run_name: str) -> bool:
    """Folder of this run: <date>_<time>_<run_name> as rsl_rl names it, or <run_name> as in the published data."""
    return name == run_name or name.endswith("_" + run_name)


def has_final_checkpoint(log_root: str, job: dict) -> bool:
    """True if a folder of this run (dated, or undated as in trained_policies.zip) holds its final checkpoint."""
    exp = experiment_dir(log_root, job["task"], job["l2"], job["l1"])
    if not exp or not os.path.isdir(exp):
        return False
    for name in os.listdir(exp):
        d = os.path.join(exp, name)
        if same_run(name, job["run_name"]) and os.path.isdir(d):
            cks, total = _checkpoints(d), _planned_total(d)
            if cks and total and cks[-1] >= total - 1 and checkpoint_ok(os.path.join(d, f"model_{cks[-1]}.pt")):
                return True
    return False


def find_resume(log_root: str, job: dict):
    """Latest complete checkpoint of an unfinished run: (run dir name, checkpoint iteration N, planned total) or None."""
    exp = experiment_dir(log_root, job["task"], job["l2"], job["l1"])
    if not exp or not os.path.isdir(exp):
        return None
    best = None
    for name in sorted(os.listdir(exp)):
        d = os.path.join(exp, name)
        if not (same_run(name, job["run_name"]) and os.path.isdir(d)):
            continue
        cks = [c for c in _checkpoints(d) if checkpoint_ok(os.path.join(d, f"model_{c}.pt"))]  # skip a damaged latest
        total = _planned_total(d)
        if cks and total and cks[-1] < total - 1 and (best is None or cks[-1] > best[1]):
            best = (name, cks[-1], total)
    return best


def quarantine_partial(log_root: str, job: dict, keep: str | None = None) -> list[str]:
    """Move earlier log directories of an unfinished run out of the analysis path (except the one resumed from):
    pieces with checkpoints to _resumed_parts/, pieces without to _interrupted/."""
    exp = experiment_dir(log_root, job["task"], job["l2"], job["l1"])
    moved = []
    if not exp or not os.path.isdir(exp):
        return moved
    for name in sorted(os.listdir(exp)):
        if name == keep:
            continue
        if same_run(name, job["run_name"]):
            # a part with checkpoints is an earlier piece of a resumed run (kept for the learning curve); one without
            # checkpoints never got far enough to resume from
            part = "_resumed_parts" if _checkpoints(os.path.join(exp, name)) else "_interrupted"
            dst = os.path.join(log_root, part, os.path.basename(exp))
            os.makedirs(dst, exist_ok=True)
            os.rename(os.path.join(exp, name), os.path.join(dst, name))
            moved.append(f"{name} -> {part}/")
    return moved


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    return float("inf")


def build_jobs(args) -> list[dict]:
    sweeps = [[]]
    for spec in args.sweep:
        key, values = spec.split("=", 1)
        sweeps = [prev + [f"{key}={v}"] for prev in sweeps for v in values.split(",")]
    jobs = []
    for task, l2, l1, sweep, seed in itertools.product(args.tasks, args.l2, args.l1, sweeps, args.seeds):
        suffix = "".join(f"_{s.split('=')[0].split('.')[-1]}{s.split('=', 1)[1]}" for s in sweep)
        tag = ("fs8" if "FS8" in task else "fs120" if "FS120" in task else "privpos" if "PrivPos" in task
               else "estpos" if "EstPos" in task
               else "privstate" if "PrivState" in task else "")
        run_name = f"{l2}_{l1}{('_' + tag) if tag else ''}{suffix}_s{seed}"
        cmd = [
            os.path.join(ROOT, "isaaclab.sh"), "-p", TRAIN,
            "--task", task, "--agent", f"rsl_rl_{l2}_{l1}_cfg_entry_point",
            "--seed", str(seed), "--run_name", run_name, "--headless",
        ]
        if "UAV-SAR-Outdoor" in task or "UAV-SAR-Indoor" in task or "UAV-SAR-Arena" in task:  # hydra override (train.py ignores --experiment_name)
            sweep = sweep + [f"agent.experiment_name={outdoor_experiment(task, l2, l1)}"]
        if args.num_envs:
            cmd += ["--num_envs", str(args.num_envs)]
        if args.max_iterations:
            cmd += ["--max_iterations", str(args.max_iterations)]
        cmd += sweep + args.extra
        jobs.append(dict(task=task, l2=l2, l1=l1, seed=seed, sweep=" ".join(sweep), run_name=run_name, cmd=cmd))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--l2", nargs="+", required=True, help="mlp lstm gru gtrxl xlstm mamba")
    p.add_argument("--l1", nargs="+", required=True, help="ppo dualclip lamsched dualclip_lamsched")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--gpus", nargs="+", default=["0"])
    p.add_argument("--num_envs", type=int, default=None)
    p.add_argument("--max_iterations", type=int, default=None)
    p.add_argument("--sweep", action="append", default=[], help="hydra key=v1,v2,... (repeatable, cartesian)")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra args passed to train.py")
    p.add_argument("--min-free-gb", type=float, default=8.0,
                   help="wait before starting a job until this much RAM is available (each job needs ~5 GB; "
                        "8 concurrent jobs exhausted the 30 GB machine and crashed it)")
    p.add_argument("--start-gap", type=int, default=90,
                   help="seconds between job starts, so the RAM check sees the previous job's full footprint")
    p.add_argument("--allow-dirty", action="store_true", help="allow launching from an uncommitted tree")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-resume", action="store_true",
                   help="start unfinished runs from scratch instead of continuing from their latest checkpoint")
    p.add_argument("--allow-concurrent", action="store_true",
                   help="start even if other train.py processes are running (never use when resuming)")
    args = p.parse_args()

    # install.sh replaces Isaac Lab's train.py and play.py with ours: these two do not count as uncommitted changes
    changed = [ln for ln in git("status", "--porcelain", "--untracked-files=no").splitlines()
               if not ln.rstrip().endswith(("rsl_rl/train.py", "rsl_rl/play.py"))]
    commit, dirty = git("rev-parse", "HEAD"), bool(changed)
    if dirty and not args.allow_dirty and not args.dry_run:
        sys.exit("Working tree has uncommitted changes. Commit (and tag) first, or pass --allow-dirty.")
    describe = git("describe", "--tags", "--always", "--dirty")

    log_root = os.path.join(ROOT, "logs", "rsl_rl")
    out_dir = os.path.join(log_root, "_grid_stdout")
    jobs = build_jobs(args)
    done = [j for j in jobs if is_finished(os.path.join(out_dir, f"{j['task']}_{j['run_name']}.log"))
            or has_final_checkpoint(log_root, j)]
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} runs to do, {len(done)} already finished (skipped) | commit {describe} | GPUs {args.gpus}")
    for j in done:
        print(f"  skip (finished): {j['task']} {j['run_name']}")
    if args.dry_run:
        for j in jobs:
            print(" ".join(j["cmd"]))
        return

    running = subprocess.run(["pgrep", "-f", "reinforcement_learning/rsl_rl/train.py"], capture_output=True, text=True)
    if running.stdout.strip() and not args.allow_concurrent:
        sys.exit("Other train.py processes are running (is the grid still going?). Refusing to start, so live runs "
                 "are not treated as interrupted. Wait for them, or pass --allow-concurrent if this is intended.")
    os.makedirs(log_root, exist_ok=True)
    for j in jobs:
        res = None if args.no_resume else find_resume(log_root, j)
        if res:  # continue from the latest checkpoint instead of starting again
            name, it, total = res
            j["resume_from"] = name
            j["cmd"] = [a for a in j["cmd"]]
            if "--max_iterations" in j["cmd"]:
                k = j["cmd"].index("--max_iterations")
                del j["cmd"][k:k + 2]
            # train.py's own CLI flags (a hydra agent.resume=True would be overwritten by its --resume default)
            k = j["cmd"].index("--headless")
            j["cmd"][k:k] = ["--max_iterations", str(total - it), "--resume", "--load_run", name,
                             "--checkpoint", f"model_{it}.pt"]
            print(f"  resume {j['run_name']} from {name}/model_{it}.pt ({total - it} iterations to {total - 1})",
                  flush=True)
        moved = quarantine_partial(log_root, j, keep=j.get("resume_from"))
        if moved:
            print(f"  moved partial run(s) to _interrupted/: {moved}", flush=True)
    manifest = os.path.join(log_root, "grid_manifest.csv")
    new_file = not os.path.exists(manifest)
    lock = threading.Lock()
    start_lock = threading.Lock()
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)

    def worker(gpu: str):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"{j['task']}_{j['run_name']}.log"), "a" if j.get("resume_from") else "w") as f:
                with start_lock:  # one job starts at a time, and only when enough RAM is free
                    while mem_available_gb() < args.min_free_gb:
                        print(f"[gpu {gpu}] waiting: {mem_available_gb():.1f} GB RAM available "
                              f"< {args.min_free_gb} GB", flush=True)
                        time.sleep(60)
                    start = dt.datetime.now().isoformat(timespec="seconds")
                    proc = subprocess.Popen(j["cmd"], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
                    time.sleep(args.start_gap)
                rc = proc.wait()
            with lock:
                with open(manifest, "a", newline="") as f:
                    w = csv.writer(f)
                    w.writerow([start, dt.datetime.now().isoformat(timespec="seconds"), commit, describe,
                                j["task"], j["l2"], j["l1"], j["seed"], j["sweep"], j["run_name"], gpu, rc])
                print(f"[gpu {gpu}] rc={rc} {j['task']} {j['run_name']}", flush=True)
                if rc == 0 and j.get("resume_from"):  # the finished run lives in a new folder; park the earlier part
                    exp = experiment_dir(log_root, j["task"], j["l2"], j["l1"])
                    dst = os.path.join(log_root, "_resumed_parts", os.path.basename(exp))
                    os.makedirs(dst, exist_ok=True)
                    os.rename(os.path.join(exp, j["resume_from"]), os.path.join(dst, j["resume_from"]))

    if new_file:
        with open(manifest, "w", newline="") as f:
            csv.writer(f).writerow(["start", "end", "commit", "describe", "task", "l2", "l1", "seed", "sweep",
                                    "run_name", "gpu", "returncode"])
    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
