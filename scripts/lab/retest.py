#!/usr/bin/env python3
"""Re-run evaluation (val, whole-session val, test) of finished training runs
from their best checkpoint, without retraining, and write the run's results.json.

For runs whose training finished but whose evaluation failed, or must be redone
after an evaluation fix. Each evaluation runs in <run>/retest/ (its own Hydra
configs, logs and stdout); its test_outputs/ and valfull_outputs/ then replace
the run's. The training record (overrides, epochs, approximate training time)
is kept in results.json, plus a "retest" entry saying what was redone.

With --tag NAME the run's own results and outputs are left alone: the evaluation
stays in <run>/eval_NAME/ and its metrics go to <run>/results_NAME.json. Use it
with --chunk-seconds to evaluate under another inference protocol, e.g. encoding
4 s chunks like the attention models do (frames per chunk follow from the run's
own frame rate).

--window-seconds W gives every output frame a visible window of W seconds:
chunks of W/4 with W*3/8 of context on each side (so each output sees at
least 3/8 W of signal on either side).

--view-seconds PAST FUTURE gives every output frame at least PAST seconds of
signal before it and FUTURE seconds after it (and at most 0.1 s more on each
side): chunks of 0.1 s with that much context on the left and on the right.

Usage (lab machine, repo root):
    python scripts/lab/retest.py logs/e3_resolution/tds_fs1000_s1501 [...]
    python scripts/lab/retest.py --tag chunk4s --chunk-seconds 4 logs/arch/bilstm [...]
    python scripts/lab/retest.py --tag ctx2s --window-seconds 2 logs/e1_final/bilstm_tuned_s2
    python scripts/lab/retest.py --tag view0.9_0.4 --view-seconds 0.9 0.4 logs/arch/bilstm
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


def frame_rate(overrides: list[str]) -> float:
    """Frames per second of a run's front end, from its overrides (defaults:
    2 kHz input, hop 16)."""
    values = dict(o.lstrip("+").split("=", 1) for o in overrides if "=" in o)
    fs = values.get("module.gpu_frontend.resample_freq", "2000")
    if values.get("module.gpu_frontend.lowpass_only", "false").lower() == "true":
        fs = "2000"
    return float(fs) / float(values.get("module.gpu_frontend.hop_length", "16"))


def retest(run: Path, python: str, tag: str | None = None,
           chunk_seconds: float | None = None, window_seconds: float | None = None,
           view_seconds: tuple[float, float] | None = None) -> None:
    run = run.resolve()
    ckpt = best_checkpoint(run)
    overrides = [
        o for o in OmegaConf.to_container(OmegaConf.load(run / "hydra_configs" / "overrides.yaml"))
        if not o.split("=", 1)[0].lstrip("+") in ("train", "checkpoint")
    ]
    eval_overrides = []
    if chunk_seconds is not None:
        eval_overrides.append(
            f"module.test_chunk_frames={round(chunk_seconds * frame_rate(overrides))}")
    if window_seconds is not None:
        frames = window_seconds * frame_rate(overrides)
        ctx = round(frames * 3 / 8)
        eval_overrides += [f"module.test_chunk_frames={max(1, round(frames / 4))}",
                           f"+module.test_chunk_context=[{ctx},{ctx}]"]
    if view_seconds is not None:
        fps = frame_rate(overrides)
        eval_overrides += [f"module.test_chunk_frames={max(1, round(0.1 * fps))}",
                           f"+module.test_chunk_context=[{round(view_seconds[0] * fps)},{round(view_seconds[1] * fps)}]"]
    out = run / (f"eval_{tag}" if tag else "retest")
    out.mkdir(exist_ok=True)
    cmd = [python, "-m", "emg2qwerty.train",
           *(o for o in overrides if not o.startswith("module.test_chunk_frames=") or not eval_overrides),
           *eval_overrides, "train=False", f"checkpoint='{ckpt}'", f"hydra.run.dir={out}"]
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
                   "revision": revision, "eval_seconds": round(time.time() - t0, 1),
                   "eval_overrides": eval_overrides},
    })
    if tag:
        (run / f"results_{tag}.json").write_text(json.dumps(results, indent=2))
    else:
        for name in ("valfull_outputs", "test_outputs"):
            if (out / name).exists():
                shutil.rmtree(run / name, ignore_errors=True)
                shutil.move(str(out / name), str(run / name))
        (run / "results.json").write_text(json.dumps(results, indent=2))
    # Keep the raw eval record out of logs/**/results.json globs.
    (out / "results.json").rename(out / "eval_results.json")
    # Validation only: test numbers stay in the json until the val-based choices are frozen.
    val_cer = results["valfull_metrics"][0].get("valfull/CER")
    print(f"{run.name}{' [' + tag + ']' if tag else ''}: whole-session val CER {val_cer:.3f} "
          f"({results['retest']['eval_seconds']:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--python", default=str(Path.home() / "ece147a/env/bin/python"))
    ap.add_argument("--tag", default=None,
                    help="write results_TAG.json and keep outputs in eval_TAG/ (run's own results untouched)")
    ap.add_argument("--chunk-seconds", type=float, default=None,
                    help="encode the test/val session in chunks of this many seconds (needs --tag)")
    ap.add_argument("--window-seconds", type=float, default=None,
                    help="symmetric visible window per output frame, in seconds (needs --tag)")
    ap.add_argument("--view-seconds", type=float, nargs=2, default=None, metavar=("PAST", "FUTURE"),
                    help="least signal every output frame sees before and after it, in seconds (needs --tag)")
    args = ap.parse_args()
    protocols = [a for a in (args.chunk_seconds, args.window_seconds, args.view_seconds) if a is not None]
    if protocols and not args.tag:
        ap.error("--chunk-seconds / --window-seconds / --view-seconds need --tag, "
                 "so the run's own results are not overwritten")
    if len(protocols) > 1:
        ap.error("give one of --chunk-seconds, --window-seconds, --view-seconds")
    for run in args.runs:
        retest(run, args.python, args.tag, args.chunk_seconds, args.window_seconds,
               tuple(args.view_seconds) if args.view_seconds else None)


if __name__ == "__main__":
    main()
