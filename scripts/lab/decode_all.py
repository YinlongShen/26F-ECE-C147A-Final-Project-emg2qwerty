#!/usr/bin/env python3
"""LM-decode the saved emissions of the main-table runs, one run at a time.

Runs scripts/decode_lm.py (LM weight and insertion bonus tuned on the val
session only) for every main-table run: default recipe (logs/arch, logs/e1_seeds)
and tuned recipe (logs/e1_final), 7 encoders x 3 seeds, and for the recurrent
encoders also their matched 4 s chunk evaluation (<run>/eval_chunk4s). Order:
TDS and BiLSTM first (decoding table), then the other candidates for the final
system, then the rest. Finished decodes (lm_decoding_<tag>.json) are skipped,
so the command can be re-run. Each decode logs to <dir>/lm_decoding_<tag>.log.

Usage (lab machine, repo root):
    setsid nohup python scripts/lab/decode_all.py --workers 12 > logs/decode_all.log 2>&1 &
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SEEDS = (1501, 2, 3)
RECURRENT = ("bilstm", "bigru", "tds_bilstm", "lstm_causal")


def run_dirs(arch: str, recipe: str) -> list[Path]:
    if recipe == "tuned":
        return [REPO / f"logs/e1_final/{arch}_tuned_s{s}" for s in SEEDS]
    return [REPO / f"logs/arch/{arch}"] + [REPO / f"logs/e1_seeds/{arch}_s{s}" for s in SEEDS[1:]]


def targets() -> list[Path]:
    groups = [
        [("tds", "tuned"), ("bilstm", "tuned"), ("tds", "default"), ("bilstm", "default")],
        [("bigru", "tuned"), ("conformer", "tuned"), ("tds_bilstm", "tuned")],
        [("transformer", "tuned"), ("lstm_causal", "tuned"), ("conformer", "default"),
         ("bigru", "default"), ("tds_bilstm", "default"), ("transformer", "default"),
         ("lstm_causal", "default")],
    ]
    out = []
    for group in groups:
        for arch, recipe in group:
            dirs = run_dirs(arch, recipe)
            out += dirs
            if arch in RECURRENT:
                out += [d / "eval_chunk4s" for d in dirs]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    def log(msg: str) -> None:
        print(time.strftime("%m-%d %H:%M:%S"), msg, flush=True)

    todo = targets()
    for k, d in enumerate(todo, 1):
        name = str(d.relative_to(REPO / "logs"))
        if (d / f"lm_decoding_{args.tag}.json").exists():
            log(f"skip  {name} (done)")
            continue
        if not (d / "valfull_outputs/decodings.json").exists() or not (d / "test_outputs/decodings.json").exists():
            log(f"MISSING outputs for {name}")
            continue
        if args.dry_run:
            log(f"would decode {k}/{len(todo)} {name}")
            continue
        t0 = time.time()
        with open(d / f"lm_decoding_{args.tag}.log", "w") as f:
            rc = subprocess.run(
                [sys.executable, "scripts/decode_lm.py", str(d), "--workers", str(args.workers),
                 "--tag", args.tag], cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
        log(f"{'done ' if rc == 0 else 'FAILED'} {k}/{len(todo)} {name}  {(time.time() - t0) / 60:.1f} min")
    log("all decoding finished")


if __name__ == "__main__":
    main()
