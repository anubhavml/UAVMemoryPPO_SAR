"""Central, GPU-safe scheduler for the 12 m arena grid (Isaac-UAV-SAR-Arena12-Direct-v0).

Networks are requested with run_batch.sh (mlp, lstm, gru, gtrxl, xlstm, mamba, or memory / all); every request goes
into one list and ONE scheduler process starts all work, so the GPU rules hold whatever was requested and when:
  training   per requested network: 4 PPO versions x seeds 1-5, 96 x 1500 iterations (rsl_rl_arena12_cfg.py)
  tests      once all 20 runs of a network are finished: the 40 tiered conditions (evaluate_conditions.TIER_CONDITIONS),
             then the 6 conditions of the 15 m arena test (evaluate_conditions.ARENA15_CONDITIONS, a15_*; a15_easy01 is queued
             after controls and baselines), test seed 6,
             512 layouts each -> <E>/testseed6/<condition>/<network>.csv
  placement  at most 4 jobs, at most 2 per GPU, and a job starts on a GPU only if its measured memory still fits
             (GPU_GB below: Mamba and xLSTM never share a GPU, two Mamba never share one), counting GPU memory that
             programs outside the grid (other projects) use at that moment; a job starts only with
             enough host RAM (below) and >= 60 s after the previous start; heavier training first, tests fill gaps
  host RAM   RAM is budgeted like GPU memory: a job starts only if MemAvailable, minus what the running jobs will
             still grow into (expected size - current size), leaves its expected size + RAM_RESERVE_GB. Expected
             sizes start at RAM_GB / EVAL_RAM_GB and are raised to the largest size seen (scheduler/ram_peaks.json)
  recovery   unfinished runs continue from their latest complete checkpoint (run_grid.find_resume); a failed job is
             retried (up to 3 tries, each resuming); a job killed by SIGKILL (RAM watchdog / kernel OOM killer) is
             resumed without using a try (up to MAX_MEM_KILLS times), and so is a job that stopped with a CUDA out-of-memory
             error (another program took GPU memory after it started); the RAM watchdog runs alongside
  controls   "controls" requested: the mechanism-control cells CONTROLS (rsl_rl_grid_cfg.CONTROL_ARMS) x seeds 1-5,
             each cell tested on the 40 + 6 conditions once its 5 runs are done -> <E>/testseed6_controls/<cond>/<net>_<l1>.csv
  baselines  "baselines" requested: the classical baselines BASELINES (sar_baselines.py) on the 40 + 6 conditions, same
             test seed and layouts -> <E>/testseed6_baselines/<cond>/baselines.csv
The requested list (<E>/scheduler/requested.txt) survives stops and reboots, so "run_batch.sh resume" restarts the
scheduler and it continues everything requested before. The scheduler exits when all requested work is done.

    python scripts/uav_research/scheduler.py [--test]     (normally started by run_batch.sh)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_grid as rg  # noqa: E402

TASK = "Isaac-UAV-SAR-Arena12-Direct-v0"
NETS = ["mlp", "lstm", "gru", "gtrxl", "xlstm", "mamba"]
L1 = ["ppo", "dualclip", "lamsched", "dualclip_lamsched"]
SEEDS = [1, 2, 3, 4, 5]
# mechanism controls: noise floor 0.5 under plain PPO (memory: GRU, LSTM; MLP for the interaction)
# and noise cap 1.0 under "both" (MLP only; memory networks stay at or below ~1.0 anyway)
CONTROLS = [("gru", "ppo_floor05"), ("lstm", "ppo_floor05"), ("mlp", "ppo_floor05"), ("mlp", "dualclip_lamsched_cap1")]
# classical baselines, on the training condition ("nominal") with layout seed 1, then frozen
# (rule: highest success, ties by victims found; lawnmower_priv reuses the lawnmower's settings):
# logs/eval/baseline_tuning
BASELINES = ["lawnmower@lawnmower:altitude=4.5,lane_spacing=4.2",
             "belief@belief:altitude=4.0,belief_dist_scale=2.0",
             "lawnmower_priv@lawnmower_priv:altitude=4.5,lane_spacing=4.2"]
# GPU memory per job (GB, nvidia-smi incl. CUDA context, measured on the 12 m arena with 4096 envs)
GPU_GB = {"mamba": 15.0, "xlstm": 9.4, "gtrxl": 6.8, "gru": 3.8, "lstm": 3.8, "mlp": 3.8}
EVAL_GB = 3.0
GPU_CAP_GB = float(os.environ.get("GPU_CAP_GB", 19.8))  # usable memory per GPU (RTX 4000 SFF Ada, 20475 MiB)
GPUS = os.environ.get("GPUS", "0 1").split()  # GPU ids (launcher_env.sh exports every GPU of nvidia-smi)
MAX_JOBS, MAX_PER_GPU = 4, 2
START_GAP_S, MAX_TRIES, MAX_MEM_KILLS = 60, 3, 10
# host RAM per job (GB, RSS of the job's process tree; 4.45 GB measured for LSTM training), raised to the
# largest size seen per network; RAM_RESERVE_GB stays free for the desktop and the watchdog's 3 GB limit
RAM_GB, EVAL_RAM_GB, RAM_RESERVE_GB = 4.6, 3.5, 5.0
TOTAL_ITERS = 1500
E = os.path.join(rg.ROOT, "logs", "eval", "test_without_limit")
LOG_ROOT = os.path.join(rg.ROOT, "logs", "rsl_rl")


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def say(msg):
    print(f"[{now()}] {msg}", flush=True)


class Scheduler:
    def __init__(self, test: bool):
        self.test = test
        self.state = os.path.join(E, "scheduler_test" if test else "scheduler")
        os.makedirs(self.state, exist_ok=True)
        self.requested_file = os.path.join(self.state, "requested.txt")
        self.tries_file = os.path.join(self.state, "tries.json")
        self.tries = json.load(open(self.tries_file)) if os.path.exists(self.tries_file) else {}
        self.kills_file = os.path.join(self.state, "mem_kills.json")
        self.mem_kills = json.load(open(self.kills_file)) if os.path.exists(self.kills_file) else {}
        self.peaks_file = os.path.join(self.state, "ram_peaks.json")
        self.ram_peaks = json.load(open(self.peaks_file)) if os.path.exists(self.peaks_file) else {}
        self.running: dict[str, dict] = {}
        self.last_start = 0.0
        self.seeds = [1] if test else SEEDS
        self.l1 = ["ppo", "dualclip"] if test else L1
        self.total = 3 if test else TOTAL_ITERS
        self.final_ck = f"model_{self.total - 1}.pt"
        sys.path.insert(0, os.path.join(rg.ROOT, "scripts", "uav_research"))
        from evaluate_conditions import ARENA15_CONDITIONS, ARENA15_EXTRA, TIER_CONDITIONS
        self.conditions = ["t_easy01", "t_comb04"] if test else list(TIER_CONDITIONS) + list(ARENA15_CONDITIONS)
        self.late_conditions = {f"a15_{c[2:]}" for c in ARENA15_EXTRA}
        self.testdir = os.path.join(self.state, "testseed6") if test else os.path.join(E, "testseed6")

    # ── requested networks ──────────────────────────────────────────────
    def requested(self) -> list[str]:
        if not os.path.exists(self.requested_file):
            return []
        nets = [n.strip() for n in open(self.requested_file) if n.strip()]
        return [n for n in NETS if n in nets]  # fixed order, no duplicates

    def requested_extra(self, what: str) -> bool:
        """'controls' / 'baselines' requested (run_batch.sh controls | baselines)."""
        return os.path.exists(self.requested_file) and what in {n.strip() for n in open(self.requested_file)}

    # ── training jobs ───────────────────────────────────────────────────
    def run_name(self, net, l1, seed):
        return f"{net}_{l1}_s{seed}"

    def exp_name(self, net, l1):
        return ("_schedtest_" if self.test else "") + rg.outdoor_experiment(TASK, net, l1)

    def stdout_log(self, rn):
        if self.test:
            return os.path.join(self.state, "stdout", f"{TASK}_{rn}.log")
        return os.path.join(LOG_ROOT, "_grid_stdout", f"{TASK}_{rn}.log")

    def run_dir_done(self, net, l1, seed):
        exp = os.path.join(LOG_ROOT, self.exp_name(net, l1))
        rn = self.run_name(net, l1, seed)
        if not os.path.isdir(exp):
            return None
        for d in sorted(os.listdir(exp)):
            if rg.same_run(d, rn) and rg.checkpoint_ok(os.path.join(exp, d, self.final_ck)):
                return os.path.join(exp, d)
        return None

    def train_jobs(self, nets):
        jobs = []
        cells = [(n, l1) for n in sorted(nets, key=lambda n: -GPU_GB[n]) for l1 in self.l1]  # heavier networks first
        if self.requested_extra("controls") and not self.test:
            cells += CONTROLS
        for seed in self.seeds:  # seed-major: seed 1 of every PPO version first
            for net, l1 in cells:
                key = f"train:{self.run_name(net, l1, seed)}"
                if self.run_dir_done(net, l1, seed) or key in self.running or self.failed(key):
                    continue
                jobs.append(dict(key=key, kind="train", net=net, l1=l1, seed=seed, gb=GPU_GB[net]))
        return jobs

    def train_cmd(self, j):
        rn = self.run_name(j["net"], j["l1"], j["seed"])
        a = SimpleNamespace(tasks=[TASK], l2=[j["net"]], l1=[j["l1"]], seeds=[j["seed"]], sweep=[], extra=[],
                            num_envs=256 if self.test else None, max_iterations=self.total if self.test else None)
        job = rg.build_jobs(a)[0]
        cmd = [c if not c.startswith("agent.experiment_name=") else f"agent.experiment_name={self.exp_name(j['net'], j['l1'])}"
               for c in job["cmd"]]
        cmd[cmd.index("--run_name") + 1] = rn
        job.update(run_name=rn, cmd=cmd)
        resume = None
        if not self.test:
            resume = rg.find_resume(LOG_ROOT, job)
            if resume:
                name, it, total = resume
                if "--max_iterations" in cmd:
                    k = cmd.index("--max_iterations")
                    del cmd[k:k + 2]
                k = cmd.index("--headless")
                cmd[k:k] = ["--max_iterations", str(total - it), "--resume", "--load_run", name,
                            "--checkpoint", f"model_{it}.pt"]
                say(f"resume {rn} from {name}/model_{it}.pt ({total - it} iterations to {total - 1})")
            moved = rg.quarantine_partial(LOG_ROOT, job, keep=resume[0] if resume else None)
            if moved:
                say(f"moved earlier part(s) of {rn} out of the analysis folder: {moved}")
        return cmd, resume, job

    # ── test jobs ───────────────────────────────────────────────────────
    def net_runs(self, net, l1s=None):
        dirs = [self.run_dir_done(net, l1, s) for l1 in (l1s or self.l1) for s in self.seeds]
        return dirs if all(dirs) else None

    def csv_rows(self, path):
        return sum(1 for _ in csv.DictReader(open(path))) if os.path.exists(path) else 0

    def test_jobs(self, nets):
        jobs, late = [], []  # late: main-grid tests of the added 15 m conditions, queued after controls and baselines
        for net in nets:
            runs = self.net_runs(net)
            if not runs:
                continue
            for c in self.conditions:
                key = f"test:{net}:{c}"
                out = os.path.join(self.testdir, c, f"{net}.csv")
                if self.csv_rows(out) >= len(runs) or key in self.running or self.failed(key):
                    continue
                (late if c in self.late_conditions else jobs).append(
                    dict(key=key, kind="test", net=net, label=net, cond=c, runs=runs, need=len(runs), out=out, gb=EVAL_GB))
        if self.test:
            return jobs + late
        if self.requested_extra("controls"):
            for net, l1 in CONTROLS:
                runs = self.net_runs(net, [l1])
                if not runs:
                    continue
                for c in self.conditions:
                    key = f"test:{net}_{l1}:{c}"
                    out = os.path.join(E, "testseed6_controls", c, f"{net}_{l1}.csv")
                    if self.csv_rows(out) >= len(runs) or key in self.running or self.failed(key):
                        continue
                    jobs.append(dict(key=key, kind="test", net=net, label=f"{net}_{l1}", cond=c, runs=runs,
                                     need=len(runs), out=out, gb=EVAL_GB))
        if self.requested_extra("baselines"):
            for c in self.conditions:
                key = f"baseline:{c}"
                out = os.path.join(E, "testseed6_baselines", c, "baselines.csv")
                if self.csv_rows(out) >= len(BASELINES) or key in self.running or self.failed(key):
                    continue
                jobs.append(dict(key=key, kind="test", net="baseline", label="baselines", cond=c, runs=None,
                                 need=len(BASELINES), out=out, gb=EVAL_GB))
        return jobs + late

    def test_cmd(self, j):
        if j["net"] == "baseline":
            return ["python", os.path.join(rg.ROOT, "scripts", "uav_research", "evaluate_baselines.py"), "--task", TASK,
                    "--condition", j["cond"], "--num_envs", "512", "--seed", "6", "--baselines", *BASELINES,
                    "--out", j["out"], "--per_episode", os.path.join(os.path.dirname(os.path.dirname(j["out"])), "episodes"),
                    "--headless"]
        return ["python", os.path.join(rg.ROOT, "scripts", "uav_research", "evaluate_sar.py"), "--task", TASK,
                "--condition", j["cond"], "--num_envs", "64" if self.test else "512", "--seed", "6", "--runs", *j["runs"],
                "--checkpoint", self.final_ck, "--out", j["out"], "--per_episode", os.path.join(self.testdir, "episodes"),
                "--headless"]

    # ── bookkeeping ─────────────────────────────────────────────────────
    def failed(self, key):
        return self.tries.get(key, 0) >= MAX_TRIES

    def save_tries(self):
        json.dump(self.tries, open(self.tries_file, "w"), indent=1)

    # ── host RAM ────────────────────────────────────────────────────────
    @staticmethod
    def _procs():
        """(children by parent pid, RSS bytes by pid) for all processes."""
        children, rss = {}, {}
        for p in os.listdir("/proc"):
            if not p.isdigit():
                continue
            try:
                stat = open(f"/proc/{p}/stat").read()
                fields = stat[stat.rindex(")") + 2:].split()
                children.setdefault(int(fields[1]), []).append(int(p))
                rss[int(p)] = int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
            except (OSError, ValueError, IndexError):
                continue
        return children, rss

    @classmethod
    def tree_pids(cls, pid, children=None) -> list[int]:
        children = children if children is not None else cls._procs()[0]
        out, todo = [], [pid]
        while todo:
            q = todo.pop()
            out.append(q)
            todo += children.get(q, [])
        return out

    @classmethod
    def tree_rss_gb(cls, pid) -> float:
        """RSS of a process and all its descendants (the job's bash wrapper + Isaac python)."""
        children, rss = cls._procs()
        return sum(rss.get(q, 0) for q in cls.tree_pids(pid, children)) / 2**30

    def gpu_foreign_gb(self) -> dict:
        """GPU memory (GB) per GPU used by processes that are not grid jobs (other projects, desktop)."""
        foreign = {g: 0.0 for g in GPUS}
        try:
            q = lambda what: subprocess.run(["nvidia-smi", f"--query-{what}", "--format=csv,noheader,nounits"],
                                            capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
            index = dict(reversed(line.split(", ")) for line in q("gpu=index,uuid"))
            apps = [line.split(", ") for line in q("compute-apps=gpu_uuid,pid,used_memory") if line.strip()]
        except (OSError, subprocess.SubprocessError, ValueError):
            return foreign
        children = self._procs()[0]
        ours = {q for r in self.running.values() for q in self.tree_pids(r["proc"].pid, children)}
        for uuid, pid, mib in apps:
            if int(pid) not in ours and index.get(uuid) in foreign:
                foreign[index[uuid]] += float(mib) / 1024
        return foreign

    def ram_key(self, j):
        return f"{j['kind']}:{j['net']}"

    def ram_expected(self, j):
        return max(RAM_GB if j["kind"] == "train" else EVAL_RAM_GB, self.ram_peaks.get(self.ram_key(j), 0.0))

    def ram_headroom(self):
        """MemAvailable minus what the running jobs will still grow into; also records each job's peak size."""
        grow, changed = 0.0, False
        for r in self.running.values():
            cur = self.tree_rss_gb(r["proc"].pid)
            k = self.ram_key(r)
            if cur > self.ram_peaks.get(k, 0.0) + 0.05:
                self.ram_peaks[k] = round(cur, 2)
                changed = True
            grow += max(0.0, self.ram_expected(r) - cur)
        if changed:
            json.dump(self.ram_peaks, open(self.peaks_file, "w"), indent=1)
        return rg.mem_available_gb() - grow

    def gpu_use(self):
        use = {g: [0.0, 0] for g in GPUS}
        for r in self.running.values():
            use[r["gpu"]][0] += r["gb"]
            use[r["gpu"]][1] += 1
        return use

    def choose_gpu(self, gb, foreign=None):
        use = self.gpu_use()
        foreign = foreign or {g: 0.0 for g in GPUS}
        fits = [g for g in GPUS if use[g][1] < MAX_PER_GPU and use[g][0] + foreign[g] + gb <= GPU_CAP_GB]
        return min(fits, key=lambda g: use[g][0] + foreign[g]) if fits else None

    def start(self, j, gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        env.pop("UAV_GPU_MEM_FRACTION", None)
        if j["kind"] == "train":
            cmd, resume, job = self.train_cmd(j)
            if j["net"] == "mamba":
                env["UAV_GPU_MEM_FRACTION"] = "0.72"  # caching-allocator cap, so its neighbour keeps its share
            os.makedirs(os.path.dirname(self.stdout_log(job["run_name"])), exist_ok=True)
            log = open(self.stdout_log(job["run_name"]), "a" if resume else "w")
            j.update(resume=resume, job=job)
        else:
            cmd = self.test_cmd(j)
            os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
            log = open(os.path.join(self.state, f"test_{j['label']}_{j['cond']}.log"), "a")
        proc = subprocess.Popen(cmd, cwd=rg.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.running[j["key"]] = dict(j, proc=proc, gpu=gpu, log=log, start=now())
        self.last_start = time.time()
        say(f"start {j['key']} on GPU {gpu} ({j['gb']} GB; GPU use now {self.gpu_use()[gpu][0]:.1f} GB, "
            f"{len(self.running)} jobs)")

    def poll(self):
        for key, r in list(self.running.items()):
            rc = r["proc"].poll()
            if rc is None:
                continue
            r["log"].close()
            del self.running[key]
            if r["kind"] == "train":
                job = r["job"]
                manifest = os.path.join(self.state if self.test else LOG_ROOT, "grid_manifest.csv")
                new_file = not os.path.exists(manifest)
                with open(manifest, "a", newline="") as f:
                    if new_file:
                        csv.writer(f).writerow(["start", "end", "commit", "describe", "task", "l2", "l1", "seed",
                                                "sweep", "run_name", "gpu", "returncode"])
                    csv.writer(f).writerow([r["start"], now(), rg.git("rev-parse", "HEAD"),
                                            rg.git("describe", "--tags", "--always", "--dirty"), TASK, r["net"], r["l1"],
                                            r["seed"], "", job["run_name"], r["gpu"], rc])
                if rc == 0 and r.get("resume"):  # the finished run lives in a new folder; park the earlier part
                    exp = os.path.join(LOG_ROOT, self.exp_name(r["net"], r["l1"]))
                    dst = os.path.join(LOG_ROOT, "_resumed_parts", os.path.basename(exp))
                    os.makedirs(dst, exist_ok=True)
                    src = os.path.join(exp, r["resume"][0])
                    if os.path.isdir(src):
                        os.rename(src, os.path.join(dst, r["resume"][0]))
                ok = rc == 0 and self.run_dir_done(r["net"], r["l1"], r["seed"])
            else:
                ok = rc == 0 and self.csv_rows(r["out"]) >= r["need"]
            mem = None if ok else "host RAM" if rc in (-9, 137) else "GPU memory" if self.cuda_oom(r["log"].name) else None
            if ok:
                say(f"done  {key}")
            elif mem and self.mem_kills.get(key, 0) < MAX_MEM_KILLS:  # RAM watchdog / OOM killer / CUDA out of memory
                self.mem_kills[key] = self.mem_kills.get(key, 0) + 1
                json.dump(self.mem_kills, open(self.kills_file, "w"), indent=1)
                say(f"KILLED {key} for {mem} (rc={rc}, memory kill {self.mem_kills[key]}/{MAX_MEM_KILLS}, not counted "
                    f"as a try; it continues from its latest complete checkpoint when memory allows)")
            else:
                self.tries[key] = self.tries.get(key, 0) + 1
                self.save_tries()
                left = MAX_TRIES - self.tries[key]
                say(f"FAILED {key} (rc={rc}, try {self.tries[key]}/{MAX_TRIES}; "
                    + (f"will retry, resuming from its latest checkpoint)" if left > 0 else "giving up)"))

    @staticmethod
    def cuda_oom(log_path) -> bool:
        try:
            with open(log_path, "rb") as f:
                f.seek(max(0, os.path.getsize(log_path) - 50_000))
                tail = f.read()
        except OSError:
            return False
        return any(m in tail for m in (b"CUDA out of memory", b"OutOfMemoryError", b"CUBLAS_STATUS_ALLOC_FAILED"))

    # ── main loop ───────────────────────────────────────────────────────
    def loop(self):
        say(f"scheduler started (pid {os.getpid()}){' TEST MODE' if self.test else ''}; requested: {self.requested()}")
        idle_announced = False
        while True:
            self.poll()
            nets = self.requested()
            pending = self.train_jobs(nets) + self.test_jobs(nets)
            if not pending and not self.running:
                failed = [k for k, v in self.tries.items() if v >= MAX_TRIES]
                say(f"done: all requested work finished for {nets}" + (f"; FAILED (need attention): {failed}" if failed else ""))
                return
            headroom = self.ram_headroom()
            if pending and len(self.running) < MAX_JOBS and time.time() - self.last_start >= START_GAP_S:
                foreign = self.gpu_foreign_gb()
                for j in pending:
                    gpu = self.choose_gpu(j["gb"], foreign)
                    if gpu is None:
                        continue
                    need = self.ram_expected(j) + RAM_RESERVE_GB
                    if headroom < need:
                        if idle_announced != "ram":
                            say(f"{len(pending)} jobs waiting for host RAM (headroom {headroom:.1f} GB < {need:.1f} GB "
                                f"for {j['key']}; {len(self.running)} jobs running)")
                            idle_announced = "ram"
                        break
                    self.start(j, gpu)
                    idle_announced = False
                    break
                else:
                    if idle_announced != "gpu":
                        other = {g: round(v, 1) for g, v in foreign.items() if v >= 0.5}
                        say(f"{len(pending)} jobs waiting for GPU memory ({self.gpu_use()}"
                            + (f"; used by other programs: {other} GB" if other else "") + ")")
                        idle_announced = "gpu"
            time.sleep(5 if self.test else 20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test", action="store_true", help="tiny end-to-end check (3 iterations, 256 envs, 2 conditions)")
    a = p.parse_args()
    if a.test:
        START_GAP_S = 5
    Scheduler(a.test).loop()
