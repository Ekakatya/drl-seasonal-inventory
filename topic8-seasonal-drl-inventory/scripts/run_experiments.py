"""Run every training job listed in a config file, a few at a time.

Example:
    python scripts/run_experiments.py configs/main.json --parallel 2

A config is a JSON list of jobs; each job is a dict of train.py arguments, e.g.
    {"algo": "ppo", "p": 4, "l": 2, "seed": 0, "steps": 2000000, "lr": 0.0003}
Jobs whose result file already exists are skipped, so an interrupted run can be resumed.
"""

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def job_name(job):
    lams = job.get("lams", "7,7,7,7,3,3,3,3").split(",")
    phase = "nophase" if job.get("no_phase") else "phase"
    tag = job.get("tag", "")
    return job.get("name") or (f"{job['algo']}_s{float(lams[0]):g}-{float(lams[-1]):g}_p{float(job['p']):g}_l{job['l']}"
                               f"_{phase}_seed{job.get('seed', 0)}{tag}")


def command(job):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--name", job_name(job)]
    for k, v in job.items():
        if k in ("name", "tag"):
            continue
        if k == "no_phase":
            if v:
                cmd.append("--no-phase")
            continue
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--parallel", type=int, default=2)
    args = ap.parse_args()
    jobs = json.load(open(args.config))
    out = os.path.join(ROOT, "results", "rl")
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(os.path.join(out, job_name(j) + ".json"))]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    running = []
    while todo or running:
        while todo and len(running) < args.parallel:
            job = todo.pop(0)
            log = open(os.path.join(out, "logs", job_name(job) + ".log"), "w")
            running.append((job, subprocess.Popen(command(job), stdout=log, stderr=subprocess.STDOUT), time.time()))
            print(f"started {job_name(job)}", flush=True)
        for item in list(running):
            job, proc, t0 = item
            if proc.poll() is not None:
                running.remove(item)
                status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
                print(f"finished {job_name(job)}: {status}, {(time.time()-t0)/60:.1f} min", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
