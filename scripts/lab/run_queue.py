#!/usr/bin/env python3
"""Run a queue of training jobs with a few concurrent slots on one GPU.

Job file format, one job per line ('#' starts a comment):
    <run_name> | <hydra overrides ...>
Each job writes to logs/<jobfile stem>/<run_name>/ (Hydra run dir, checkpoints,
stdout.log, results.json). Jobs that already have results.json are skipped and
interrupted jobs resume from their last checkpoint, so re-running the same
command continues the queue.

Usage (on the lab machine, from the repo root):
    python scripts/lab/run_queue.py jobs/arch.txt --slots 2
"""
from __future__ import annotations

import argparse
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def parse_jobs(path: Path) -> list[tuple[str, list[str]]]:
    jobs = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name, sep, overrides = line.partition("|")
        assert sep, f"missing '|' in job line: {raw!r}"
        jobs.append((name.strip(), shlex.split(overrides)))
    names = [n for n, _ in jobs]
    assert len(names) == len(set(names)), "duplicate run names in job file"
    return jobs


def gpu_free_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return int(out.split()[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobfile", type=Path)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--python", default=str(Path.home() / "ece147a/env/bin/python"))
    ap.add_argument("--only", default=None, metavar="REGEX",
                    help="run only the jobs whose name matches (re.search)")
    ap.add_argument("--min-free-mib", type=int, default=3000,
                    help="wait until the GPU has this much free memory before a launch")
    args = ap.parse_args()

    queue = args.jobfile.stem
    pending = parse_jobs(args.jobfile)
    if args.only:
        pending = [(n, o) for n, o in pending if re.search(args.only, n)]
    running: list[tuple[str, subprocess.Popen, float]] = []

    def log(msg: str) -> None:
        print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)

    while pending or running:
        for name, proc, t0 in list(running):
            if proc.poll() is not None:
                running.remove((name, proc, t0))
                status = "ok" if proc.returncode == 0 else f"FAILED rc={proc.returncode}"
                log(f"end   {name}  {status}  {(time.time() - t0) / 60:.1f} min")

        while pending and len(running) < args.slots:
            name, overrides = pending[0]
            out = REPO / "logs" / queue / name
            if (out / "results.json").exists():
                pending.pop(0)
                log(f"skip  {name} (done)")
                continue
            if running and gpu_free_mib() < args.min_free_mib:
                break  # let the running jobs settle before stacking another one
            pending.pop(0)
            out.mkdir(parents=True, exist_ok=True)
            if (REPO / "REVISION").exists():
                shutil.copy(REPO / "REVISION", out / "REVISION")
            cmd = [args.python, "-m", "emg2qwerty.train", *overrides,
                   f"hydra.run.dir={out}"]
            (out / "command.txt").write_text(shlex.join(cmd) + "\n")
            with open(out / "stdout.log", "a") as f:
                proc = subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
            running.append((name, proc, time.time()))
            log(f"start {name}  {' '.join(overrides)}")
            time.sleep(60)  # stagger launches so memory use is visible to the next check

        time.sleep(20)
    log("queue finished")


if __name__ == "__main__":
    main()
