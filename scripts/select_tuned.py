#!/usr/bin/env python3
"""Pick each encoder's tuning configuration by greedy whole-session val CER
(never the test set) and write jobs/e1_final.txt: the chosen configuration of
every encoder at 150 epochs x 3 seeds. Also writes jobs/e1_selection.json with
all candidates for the paper's appendix.

Usage (lab, repo root, after jobs/e1_tune.txt has run): python scripts/select_tuned.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_jobs import ARCHS, COMMON, JOBS, TUNE_CONFIGS, line, tune_overrides, tune_source  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def valfull_cer(run_dir: Path) -> float | None:
    path = run_dir / "results.json"
    if not path.exists():
        return None
    metrics = json.loads(path.read_text()).get("valfull_metrics") or [{}]
    return metrics[0].get("valfull/CER")


def main() -> None:
    table, final = {}, ["# E1 final: each encoder's val-selected tuning config, 150 epochs x 3 seeds."]
    for arch, model in ARCHS.items():
        rows = []
        for cfg, hop, spec_on in TUNE_CONFIGS:
            cer = valfull_cer(REPO / tune_source(arch, cfg))
            rows.append({"config": cfg, "valfull_CER": cer, "source": tune_source(arch, cfg)})
        done = [r for r in rows if r["valfull_CER"] is not None]
        best = min(done, key=lambda r: r["valfull_CER"]) if done else {"config": "125hz_specon"}
        table[arch] = {"candidates": rows, "selected": best["config"]}
        _, hop, spec_on = next(c for c in TUNE_CONFIGS if c[0] == best["config"])
        for seed in (1501, 2, 3):
            final.append(line(f"{arch}_tuned_s{seed}", f"model={model}", COMMON, f"seed={seed}",
                              *tune_overrides(arch, hop, spec_on)))
        print(f"{arch:12s} -> {best['config']:14s} " + "  ".join(
            f"{r['config']}={r['valfull_CER'] if r['valfull_CER'] is None else round(r['valfull_CER'], 2)}"
            for r in rows))
    (JOBS / "e1_final.txt").write_text("\n".join(final) + "\n")
    (JOBS / "e1_selection.json").write_text(json.dumps(table, indent=1))
    print(f"wrote jobs/e1_final.txt ({len(final) - 1} runs)")


if __name__ == "__main__":
    main()
