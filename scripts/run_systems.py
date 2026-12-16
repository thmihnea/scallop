#!/usr/bin/env python
"""Unattended SCALLOP training, Job 3 and evaluation for the larger peptides, on one GPU.

Per system (aaa, then ace_aaa_nme, then aaaaaa), under scallop-checkpoints/<system>/:
  1. the 8 base runs: 100k steps from pretrain_v_400k.pt, into <run>/dlogpdt/;
  2. Job 3 on the 6 runs that are not triangle no-cycle: 10k steps from the run's 100k checkpoint,
     into <run>/fine-tune-10k-iw-frozen-power-2/;
  3. the recipe-v1 eval of those 14 checkpoints, into <run>/eval/dlogpdt/ and
     <run>/fine-tune-10k-iw-frozen-power-2/eval/.
A job starts once its input exists and there is room: fewer than --slots jobs (--max_evals evals)
running, --min_free_gpu_gb free on the GPU, and its disk need left under the soft quota.
After each eval, <system>/results.txt (ESS and W2 per run, split and stage) and <system>/results.tgz
(that table, the metrics JSONs and the test Ramachandran plots) are rewritten.

Unused files are deleted as the run goes: older step checkpoints of running trainings; every
checkpoint of a finished training except its final _step*.pt; proposal-pool.pt and
resampling-mala.pt of every finished eval (one with ts_metrics.json) under scallop-checkpoints/.

Rerun the same command to resume: finished jobs are skipped and interrupted trainings continue from
their newest checkpoint. Ctrl-C stops every job cleanly. Logs: scallop-checkpoints/<system>/logs/.
"""

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(REPO, "scallop-checkpoints")
ATOMS = {"aaa": 33, "ace_aaa_nme": 42, "aaaaaa": 63}  # only scales ETA guesses across systems
RUNS = [f"{o}{w}-{c}" for o in ("square", "triangle") for w in ("", "-weight") for c in ("cycle", "no-cycle")]
JOB3 = "fine-tune-10k-iw-frozen-power-2"
STEPS = {"base": 100_000, "job3": 110_000}
NEED_GB = {"base": 0.5, "job3": 0.5, "eval": 1.5}  # disk a job can fill before pruning catches up
STAGES, METRICS = ("proposal", "resampled", "relaxed-1024"), ("effective-sample-size", "energy-w2", "torus-w2", "tica-w2")
ATTEMPTS, TICK, RETRY = 3, 30, 600  # tries per job, seconds per loop, seconds before a retry
STALL = {"base": 2 * 3600, "job3": 2 * 3600, "eval": 12 * 3600}  # restart a training without progress / an eval this long


def emit(text):
    print(text, flush=True)
    with open(os.path.join(CKPT, "run_systems.log"), "a") as fh:
        fh.write(text + "\n")


def say(msg):
    emit(time.strftime("[%a %d %b %H:%M] ") + msg)


def fmt(s):
    s = int(s)
    return f"{s // 86400}d {s % 86400 // 3600}h" if s >= 86400 else f"{s // 3600}h {s % 3600 // 60:02d}m"


class Job:
    def __init__(self, system, run, kind, train=None):
        self.system, self.run, self.kind, self.train = system, run, kind, train  # train: job whose checkpoint this needs
        root = os.path.join(CKPT, system, run)
        if kind == "eval":
            self.folder = f"{root}/eval/dlogpdt" if train.kind == "base" else f"{root}/{JOB3}/eval"
        else:
            self.folder = f"{root}/dlogpdt" if kind == "base" else f"{root}/{JOB3}"
        self.name = f"{system}/{run}/" + (f"eval-{train.kind}" if kind == "eval" else kind)
        self.log = os.path.join(CKPT, system, "logs", f"{run}_{self.name.rsplit('/', 1)[1]}.log")
        self.proc, self.started, self.moved, self.killed, self.rate, self.progress = None, 0.0, 0.0, 0.0, None, []
        self.attempts, self.retry_at, self.failed, self.resumed, self.log_start = 0, 0.0, False, False, 0

    def done(self):
        if self.kind == "eval":
            return os.path.exists(os.path.join(self.folder, "ts_metrics.json"))
        return os.path.exists(os.path.join(self.folder, "DONE")) and self.final_ckpt() is not None

    def blocked(self):
        return self.train is not None and (self.train.failed or self.train.blocked())

    def final_ckpt(self):
        found = glob.glob(os.path.join(self.folder, f"*_step{STEPS[self.kind]}.pt"))
        return max(found, key=os.path.getmtime) if found else None

    def newest(self):
        found = [p for p in glob.glob(os.path.join(self.folder, "*.pt")) if "_best_" not in os.path.basename(p)]
        return max(found, key=os.path.getmtime) if found else None

    def command(self, placeholder=False):
        def ckpt(job):
            return job.final_ckpt() or (placeholder and f"{job.folder}/<NAME>_step{STEPS[job.kind]}.pt")
        common = [sys.executable, "py/launchers/eval_peptide_ts.py" if self.kind == "eval" else "py/launchers/learn.py",
                  "--cfg_path", f"configs.{self.system}", "--mode", "dlogpdt", "--ts_data_dir", "datasets/ts"]
        if self.kind == "eval":
            return common + ["--eval_recipe", "v1", "--batch_size", "2000", "--n_workers", "8",
                             "--ckpt_path", ckpt(self.train), "--out_dir", self.folder]
        cmd = common + ["--offdiag_time_order", "square" if self.run.startswith("square") else "forward"]
        if "-weight" in self.run:
            cmd += ["--use_weight", "--logvar_channels", "128"]
        if self.kind == "job3" or not self.run.endswith("no-cycle"):
            cmd.append("--enforce_cycle_loss")
        start = os.path.join(CKPT, self.system, "pretrain_v_400k.pt") if self.kind == "base" else ckpt(self.train)
        resume = self.newest()
        cmd += ["--network_load_path", resume or start] + (["--resume_optimizer"] if resume or self.kind == "job3" else [])
        cmd += ["--teacher_load_path", start, "--total_steps", str(STEPS[self.kind]), "--output_folder", self.folder]
        if self.kind == "job3":
            cmd += ["--diag_teacher_source", "conditional", "--offdiag_teacher_source", "ema",
                    "--importance_weights", "frozen", "--log_dispersion", "--log_dispersion_power", "2",
                    "--wandb_name_suffix", f"_{JOB3}-{self.run}"]
        return cmd


def build_jobs(systems):
    jobs = []
    for system in systems:
        base = {run: Job(system, run, "base") for run in RUNS}
        job3 = {run: Job(system, run, "job3", base[run]) for run in RUNS
                if not (run.startswith("triangle") and run.endswith("no-cycle"))}
        jobs += [*base.values(), *job3.values()]
        jobs += [Job(system, j.run, "eval", j) for j in (*base.values(), *job3.values())]
    return jobs


def last_step(folder):
    try:
        with open(os.path.join(folder, "metrics.jsonl"), "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 65536))
            lines = fh.read().decode(errors="ignore").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            return int(json.loads(line)["step"])
        except (ValueError, KeyError, TypeError):
            continue
    return None


def quota():
    """(used, soft, hard) in GB from `quota -s`, or None."""
    try:
        out = subprocess.run(["quota", "-s"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"([\d.]+)([KMGT])\*?\s+([\d.]+)([KMGT])\s+([\d.]+)([KMGT])", out)
    unit = {"K": 2 ** -20, "M": 2 ** -10, "G": 1, "T": 2 ** 10}
    return tuple(float(m.group(i)) * unit[m.group(i + 1)] for i in (1, 3, 5)) if m else None


def gpu_free_gb(gpu):
    try:
        out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.total,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout
        total, used = map(float, out.strip().split(","))
        return (total - used) / 1024
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def remove(path):
    try:
        size = os.path.getsize(path)
        os.remove(path)
        say(f"deleted {os.path.relpath(path, CKPT)} ({size / 2 ** 20:.0f} MB)")
    except OSError:
        pass


def prune(jobs):
    for job in jobs:
        if job.kind == "eval":
            continue
        pts = glob.glob(os.path.join(job.folder, "*.pt"))
        if job.done() and job.final_ckpt():
            doomed = [p for p in pts if p != job.final_ckpt()]
        elif job.proc is not None:
            steps = sorted((int(m.group(1)), p) for p in pts if (m := re.search(r"_step(\d+)\.pt$", p)))
            doomed = [p for _, p in steps[:-1]]
        else:
            doomed = []
        for path in doomed:
            remove(path)
    for metrics in glob.glob(os.path.join(CKPT, "**", "ts_metrics.json"), recursive=True):
        for name in ("proposal-pool.pt", "resampling-mala.pt"):
            if os.path.exists(os.path.join(os.path.dirname(metrics), name)):
                remove(os.path.join(os.path.dirname(metrics), name))


def write_results(system):
    rows, members = [], []
    for run in RUNS:
        for label, folder in (("100k", f"{CKPT}/{system}/{run}/eval/dlogpdt"), ("job3", f"{CKPT}/{system}/{run}/{JOB3}/eval")):
            if not os.path.exists(f"{folder}/ts_metrics.json"):
                continue
            for split in ("val", "test"):
                for stage in STAGES:
                    path = f"{folder}/metrics-{stage}-{split}.json"
                    if os.path.exists(path):
                        with open(path) as fh:
                            m = json.load(fh)
                        rows += [(run, label, split, stage, k, m[f"{stage}/{split}/{k}"])
                                 for k in METRICS if f"{stage}/{split}/{k}" in m]
            members += glob.glob(f"{folder}/*.json")
            members += [p for stage in STAGES for p in glob.glob(f"{folder}/plots/{stage}/test/*rama*.png")]
    table = os.path.join(CKPT, system, "results.txt")
    with open(table, "w") as fh:
        fh.write(f"{'run':<24}{'ckpt':<6}{'split':<6}{'stage':<14}{'metric':<23}value\n")
        fh.writelines(f"{r:<24}{lab:<6}{sp:<6}{st:<14}{k:<23}{v:.6g}\n" for r, lab, sp, st, k, v in rows)
    with tarfile.open(f"{table[:-4]}.tgz.tmp", "w:gz") as tar:
        for path in [table, *members]:
            tar.add(path, arcname=os.path.relpath(path, CKPT))
    os.replace(f"{table[:-4]}.tgz.tmp", f"{table[:-4]}.tgz")


class Eta:
    """Job lengths from this machine: finished wall times, else live seconds per step, else guesses."""

    def __init__(self):
        self.walls, self.rates = {}, {}

    def lookup(self, table, kind, system):
        if (kind, system) in table:
            return table[kind, system], True
        for (k, s), v in table.items():  # same kind on another system, scaled by size
            if k == kind:
                return v * ATOMS[system] / ATOMS[s], False
        return None, False

    def length(self, kind, system):
        """(seconds, measured) for one whole job."""
        walls = {k: sum(v) / len(v) for k, v in self.walls.items()}
        wall, exact = self.lookup(walls, kind, system)
        if wall is not None and exact:
            return wall, True
        if kind == "eval":
            return wall or 3600 * ATOMS[system] / 33, False
        rate, exact = self.lookup(self.rates, kind, system)
        if rate is None and kind == "job3":
            rate = self.lookup(self.rates, "base", system)[0]
            rate = rate and 1.5 * rate
        if rate is None:
            return wall, False
        return 10_000 * rate + 900 if kind == "job3" else 100_000 * rate + 600, exact

    def left(self, job):
        """(seconds, measured) still needed by a queued or running job."""
        if job.proc is not None and job.rate is not None:
            return (STEPS[job.kind] - job.progress[-1][1]) * job.rate, True
        total, exact = self.length(job.kind, job.system)
        if total is None:
            return None, False
        return (max(total - (time.time() - job.started), 0) if job.proc else total), exact

    def sample(self, job):
        step = last_step(job.folder)
        if step is None:
            return
        if not job.progress or step != job.progress[-1][1]:
            job.moved = time.time()
        job.progress = [p for p in job.progress if p[0] >= time.time() - 3700] + [(time.time(), step)]
        t0, s0 = next(p for p in job.progress if p[0] >= job.progress[-1][0] - 3600)
        t1, s1 = job.progress[-1]
        if s1 > s0 and t1 - t0 >= 300:
            job.rate = self.rates[job.kind, job.system] = (t1 - t0) / (s1 - s0)


def status(jobs, eta, disk, gpu):
    running = [j for j in jobs if j.proc]
    pending = [j for j in jobs if not j.done() and not j.failed and not j.blocked()]
    counts = {k: (sum(j.done() for j in jobs if j.kind == k), sum(j.kind == k for j in jobs)) for k in ("base", "job3", "eval")}
    head = " | ".join(f"{k} {d}/{n}" for k, (d, n) in counts.items())
    head += f" | running {len(running)} | failed {sum(j.failed or j.blocked() for j in jobs)}"
    head += f" | disk {disk[0]:.1f}/{disk[1]:.1f} GB" if disk else " | disk ?"
    head += f" | GPU free {gpu:.0f} GB" if gpu is not None else ""
    lines = [time.strftime("[%a %d %b %H:%M] ") + head]
    for j in running:
        step = j.progress[-1][1] if j.progress else None
        if j.kind != "eval" and step is not None:
            lines.append(f"    {j.name}: step {step:,}/{STEPS[j.kind]:,}"
                         + (f", {j.rate:.2f} s/step, {fmt((STEPS[j.kind] - step) * j.rate)} left" if j.rate else ""))
        else:
            lines.append(f"    {j.name}: running for {fmt(time.time() - j.started)}")
    lefts = [eta.left(j) for j in pending]
    if not pending:
        lines.append("    ETA: nothing left")
    elif any(s is None for s, _ in lefts):
        lines.append("    ETA: after ~10 min of training progress")
    else:
        wall = sum(s for s, _ in lefts) / max(1, len(running))
        guessed = "" if all(m for _, m in lefts) else " (provisional: some job lengths are still guesses)"
        lines.append(f"    ETA: {fmt(wall)} -> {time.strftime('%a %d %b %H:%M', time.localtime(time.time() + wall))}{guessed}")
    text = "\n".join(lines)
    emit(text)
    with open(os.path.join(CKPT, "run_systems.status"), "w") as fh:
        fh.write(text + "\n")


def launch(job, gpu):
    os.makedirs(job.folder, exist_ok=True)
    os.makedirs(os.path.dirname(job.log), exist_ok=True)
    job.resumed = job.kind != "eval" and job.newest() is not None
    cmd = job.command()
    with open(job.log, "a") as log:
        log.write(f"\n=== {time.ctime()}, attempt {job.attempts + 1}: {' '.join(cmd)}\n")
        log.flush()
        job.log_start = log.tell()
        job.proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"})
    job.started = job.moved = time.time()
    job.killed, job.progress, job.rate = 0.0, [], None
    job.attempts += 1
    say(f"started {job.name}" + (" (resuming)" if job.resumed else ""))


def finish(job, code, eta, forgive_oom):
    """Book a finished process; True if it ran out of GPU memory (then not counted as an attempt)."""
    wall, job.proc = time.time() - job.started, None
    if code == 0 and job.kind != "eval" and job.final_ckpt():
        with open(os.path.join(job.folder, "DONE"), "w") as fh:
            fh.write(time.ctime() + "\n")
    if job.done():
        if not job.resumed and job.attempts == 1:
            eta.walls.setdefault((job.kind, job.system), []).append(wall)
        say(f"finished {job.name} in {fmt(wall)}")
        if job.kind == "eval":
            write_results(job.system)
        return False
    with open(job.log, "rb") as fh:  # this attempt's output only
        fh.seek(max(job.log_start, os.path.getsize(job.log) - 20000))
        oom = re.search(rb"CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED", fh.read()) is not None
    if oom and forgive_oom:
        job.attempts -= 1
        job.retry_at = time.time() + RETRY
        say(f"{job.name} ran out of GPU memory; retrying in {RETRY // 60} min")
    elif job.attempts >= ATTEMPTS:
        job.failed = True
        say(f"FAILED {job.name} (exit {code}) after {ATTEMPTS} attempts; see {job.log}")
    else:
        job.retry_at = time.time() + RETRY
        say(f"{job.name} exited with {code}; retrying in {RETRY // 60} min ({job.attempts}/{ATTEMPTS}); see {job.log}")
    return oom


def stop(*_):
    raise KeyboardInterrupt


def kill(job, sig):
    try:
        os.killpg(job.proc.pid, sig)
    except ProcessLookupError:
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=list(ATOMS), choices=list(ATOMS))
    p.add_argument("--gpu", default="0")
    p.add_argument("--slots", type=int, default=4, help="jobs at once on the GPU")
    p.add_argument("--max_evals", type=int, default=2, help="evals at once (each uses 8 OpenMM workers)")
    p.add_argument("--min_free_gpu_gb", type=float, default=10.0)
    p.add_argument("--disk_margin_gb", type=float, default=1.0, help="kept free under the soft quota")
    p.add_argument("--launch_gap", type=int, default=180, help="seconds between launches, so GPU memory settles")
    p.add_argument("--status_every", type=int, default=900)
    p.add_argument("--dry_run", action="store_true", help="print the jobs and commands, run nothing")
    args = p.parse_args()
    jobs = build_jobs(args.systems)
    if args.dry_run:
        for job in jobs:
            print(f"{job.name}{' (done)' if job.done() else ''}\n    {' '.join(job.command(placeholder=True))}")
        return
    os.chdir(REPO)
    clash = subprocess.run(["pgrep", "-af", r"run_systems\.py|py/launchers/(learn|eval_peptide_ts)\.py"],
                           capture_output=True, text=True).stdout.splitlines()
    clash = [c for c in clash if c.split()[0] != str(os.getpid())
             and (re.search(r"python\S* \S*run_systems\.py", c) or any(f"{CKPT}/{s}/" in c for s in args.systems))]
    if clash:
        sys.exit("Already running; stop these first:\n" + "\n".join(clash))
    for system in args.systems:
        code = ("import importlib, sys; sys.path.insert(0, 'py'); from common import ts_systems as t; "
                f"t.ensure_data(t.resolve(importlib.import_module('configs.{system}').get_config(0)), 'datasets/ts')")
        if subprocess.run([sys.executable, "-c", code]).returncode:
            sys.exit(f"could not get the {system} data")
        if glob.glob(os.path.join(CKPT, system, "**", "ts_metrics.json"), recursive=True):
            write_results(system)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    prune(jobs)
    eta, disk = Eta(), quota()
    todo = sum(not j.done() for j in jobs if j.kind != "eval")
    say(f"{sum(j.done() for j in jobs)}/{len(jobs)} jobs already done. Disk: "
        + (f"{disk[0]:.1f} GB used of a {disk[1]:.1f} GB soft quota; " if disk else "quota unknown; ")
        + f"this keeps ~{0.08 * todo:.1f} GB of checkpoints, plus up to "
        f"{0.4 * args.slots + args.max_evals:.1f} GB while jobs run.")
    last_launch = last_status = 0.0
    waiting = ""
    try:
        while True:
            events = False
            for job in jobs:
                if job.proc is None:
                    continue
                if (code := job.proc.poll()) is not None:
                    if finish(job, code, eta, args.slots > 1):
                        args.slots = max(1, sum(j.proc is not None for j in jobs))
                        say(f"GPU out of memory: at most {args.slots} jobs at once from now on")
                    events = True
                    continue
                if job.kind != "eval":
                    eta.sample(job)
                stuck = time.time() - (job.started if job.kind == "eval" else job.moved) > STALL[job.kind]
                if stuck and not job.killed:
                    say(f"{job.name} looks stuck (no progress for {fmt(STALL[job.kind])}); restarting it")
                    job.killed = time.time()
                    kill(job, signal.SIGTERM)
                elif job.killed and time.time() - job.killed > 600:
                    kill(job, signal.SIGKILL)
            if events:
                prune(jobs)
            running = [j for j in jobs if j.proc]
            ready = [j for j in jobs if not j.proc and not j.done() and not j.failed and not j.blocked()
                     and (j.train is None or j.train.done()) and time.time() >= j.retry_at]
            if not running and not ready and not any(j.retry_at > time.time() and not j.done() and not j.failed for j in jobs):
                break
            if ready and len(running) < args.slots and time.time() - last_launch >= args.launch_gap:
                evals, waiting = sum(j.kind == "eval" for j in running), ""
                job = next((j for j in ready if j.kind != "eval" or evals < args.max_evals), None)
                gpu = gpu_free_gb(args.gpu)
                disk = quota()
                if job and disk and disk[1] - disk[0] - args.disk_margin_gb < NEED_GB[job.kind]:
                    prune(jobs)
                    disk = quota()
                if job is None:
                    pass
                elif gpu is not None and gpu < args.min_free_gpu_gb:
                    waiting = f"waiting for GPU memory ({gpu:.0f} GB free, need {args.min_free_gpu_gb:.0f})"
                elif disk and disk[1] - disk[0] - args.disk_margin_gb < NEED_GB[job.kind]:
                    waiting = (f"waiting for disk: {disk[1] - disk[0]:.1f} GB left under the soft quota, "
                               f"{job.name} needs {NEED_GB[job.kind] + args.disk_margin_gb:.1f}; free some space")
                else:
                    launch(job, args.gpu)
                    last_launch, events, waiting = time.time(), True, ""
            if events or time.time() - last_status >= args.status_every:
                if time.time() - last_status >= args.status_every:
                    prune(jobs)
                status(jobs, eta, quota(), gpu_free_gb(args.gpu))
                if waiting:
                    say(waiting)
                last_status = time.time()
            time.sleep(TICK)
    except KeyboardInterrupt:
        running = [j for j in jobs if j.proc]
        say(f"stopping {len(running)} jobs (trainings save a checkpoint first)")
        for job in running:
            kill(job, signal.SIGTERM)
        deadline = time.time() + 300
        for job in running:
            try:
                job.proc.wait(max(1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                kill(job, signal.SIGKILL)
        sys.exit("stopped; rerun the same command to resume")
    status(jobs, eta, quota(), gpu_free_gb(args.gpu))
    failed = [j.name for j in jobs if j.failed or j.blocked()]
    say("all done" + (f"; failed or skipped: {', '.join(failed)}" if failed else "")
        + "\nresults: " + ", ".join(os.path.join(CKPT, s, "results.tgz") for s in args.systems))


if __name__ == "__main__":
    main()
