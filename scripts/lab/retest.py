#!/usr/bin/env python3
"""Re-run evaluation (val, whole-session val, test) of finished training runs
from their best checkpoint, without retraining, and write the run's results.json.

For runs whose training finished but whose evaluation failed, or must be redone
after an evaluation fix. Each evaluation runs in <run>/retest/ (its own Hydra
configs, logs and stdout); its test_outputs/ and valfull_outputs/ then replace
the run's. The training record (overrides, epochs, approximate training time)
is kept in results.json, plus a "retest" entry saying what was redone.

Usage (lab machine, repo root):
    python scripts/lab/retest.py logs/e3_resolution/tds_fs1000_s1501 [...]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]


def best_checkpoint(run: Path) -> Path:
    ckpts = sorted((run / "checkpoints").glob("epoch=*.ckpt"))
    if len(ckpts) != 1:
        raise SystemExit(f"{run}: expected one epoch=*.ckpt (top-1), found {[c.name for c in ckpts]}")
    return ckpts[0]


def training_seconds(run: Path) -> float | None:
    """Approximate: first line of the run's Hydra log to the last checkpoint write."""
    try:
        first = (run / "emg2qwerty.log").read_text().splitlines()[0]
        start = dt.datetime.strptime(first[1:20], "%Y-%m-%d %H:%M:%S").timestamp()
        return (run / "checkpoints" / "last.ckpt").stat().st_mtime - start
    except (OSError, IndexError, ValueError):
        return None


def retest(run: Path, python: str) -> None:
    run = run.resolve()
    ckpt = best_checkpoint(run)
    overrides = [
        o for o in OmegaConf.to_container(OmegaConf.load(run / "hydra_configs" / "overrides.yaml"))
        if not o.split("=", 1)[0].lstrip("+") in ("train", "checkpoint")
    ]
    out = run / "retest"
    out.mkdir(exist_ok=True)
    cmd = [python, "-m", "emg2qwerty.train", *overrides, "train=False",
           f"checkpoint='{ckpt}'", f"hydra.run.dir={out}"]
    (out / "command.txt").write_text(" ".join(cmd) + "\n")
    t0 = time.time()
    with open(out / "stdout.log", "a") as f:
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not (out / "results.json").exists():
        raise SystemExit(f"{run.name}: evaluation failed (rc={rc}), see {out / 'stdout.log'}")

    results = json.loads((out / "results.json").read_text())
    last = torch.load(run / "checkpoints" / "last.ckpt", map_location="cpu")
    revision = (REPO / "REVISION").read_text().splitlines()[:2] if (REPO / "REVISION").exists() else []
    results.update({
        "best_checkpoint": str(ckpt),
        "train_seconds": training_seconds(run),
        "epochs_trained": int(last["epoch"]) + 1,
        "overrides": overrides,
        "retest": {"date": dt.datetime.now().isoformat(timespec="seconds"),
                   "revision": revision, "eval_seconds": round(time.time() - t0, 1)},
    })
    for name in ("valfull_outputs", "test_outputs"):
        if (out / name).exists():
            shutil.rmtree(run / name, ignore_errors=True)
            shutil.move(str(out / name), str(run / name))
    (run / "results.json").write_text(json.dumps(results, indent=2))
    # Keep the raw eval record out of logs/**/results.json globs.
    (out / "results.json").rename(out / "eval_results.json")
    test_cer = results["test_metrics"][0].get("test/CER")
    print(f"{run.name}: test CER {test_cer:.3f} ({results['retest']['eval_seconds']:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--python", default=str(Path.home() / "ece147a/env/bin/python"))
    args = ap.parse_args()
    for run in args.runs:
        retest(run, args.python)


if __name__ == "__main__":
    main()
