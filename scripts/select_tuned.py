#!/usr/bin/env python3
"""Pick each encoder's tuning configuration by greedy whole-session val CER
(never the test set) and write jobs/e1_final.txt: the chosen configuration of
every encoder at 150 epochs x 3 seeds. Also writes jobs/e1_selection.json with
all candidates for the paper's appendix, whether each encoder's grid is complete
(all 8 points present and finite; otherwise a warning is printed), and what the
choice would have been on the originally planned 2 kHz half of the grid.

Usage (lab, repo root, after jobs/e1_tune.txt has run): python scripts/select_tuned.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_jobs import ARCHS, COMMON, JOBS, TUNE_CONFIGS, line, tune_overrides, tune_source  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def valfull_cer(run_dir: Path) -> float | None:
    """Greedy whole-session val CER of a tuning run; None if missing or not finite."""
    path = run_dir / "results.json"
    if not path.exists():
        return None
    metrics = json.loads(path.read_text()).get("valfull_metrics") or [{}]
    cer = metrics[0].get("valfull/CER")
    return cer if cer is not None and math.isfinite(cer) else None


def main() -> None:
    table, final = {}, ["# E1 final: each encoder's val-selected tuning config, 150 epochs x 3 seeds."]
    incomplete = []
    for arch, model in ARCHS.items():
        rows = []
        for cfg, _, _, fs in TUNE_CONFIGS:
            cer = valfull_cer(REPO / tune_source(arch, cfg))
            rows.append({"config": cfg, "valfull_CER": cer, "source": tune_source(arch, cfg),
                         "prespecified": fs == 2000})
        done = [r for r in rows if r["valfull_CER"] is not None]
        missing = [r["config"] for r in rows if r["valfull_CER"] is None]
        best = min(done, key=lambda r: r["valfull_CER"]) if done else {"config": "125hz_specon"}
        # The grid planned before any result was seen (2 kHz only); the 1 kHz half
        # was added after E3 and is reported as an exploratory extension.
        pre = [r for r in done if r["prespecified"]]
        best_pre = min(pre, key=lambda r: r["valfull_CER"]) if pre else {"config": "125hz_specon"}
        table[arch] = {"candidates": rows, "selected": best["config"],
                       "selected_prespecified_grid": best_pre["config"],
                       "complete": not missing, "missing": missing}
        if missing:
            incomplete.append(arch)
        _, *params = next(c for c in TUNE_CONFIGS if c[0] == best["config"])
        for seed in (1501, 2, 3):
            final.append(line(f"{arch}_tuned_s{seed}", f"model={model}", COMMON, f"seed={seed}",
                              *tune_overrides(arch, *params)))
        print(f"{arch:12s} -> {best['config']:18s} (2 kHz grid only: {best_pre['config']})  " + "  ".join(
            f"{r['config']}={r['valfull_CER'] if r['valfull_CER'] is None else round(r['valfull_CER'], 2)}"
            for r in rows))
    (JOBS / "e1_final.txt").write_text("\n".join(final) + "\n")
    (JOBS / "e1_selection.json").write_text(json.dumps(table, indent=1))
    print(f"wrote jobs/e1_final.txt ({len(final) - 1} runs)")
    for arch in incomplete:
        print(f"WARNING: {arch} has {len(table[arch]['missing'])} of {len(TUNE_CONFIGS)} tuning "
              f"points missing or not finite ({', '.join(table[arch]['missing'])}): its selection "
              "is NOT an equal-budget one until they are rerun and this script is run again.")


if __name__ == "__main__":
    main()
