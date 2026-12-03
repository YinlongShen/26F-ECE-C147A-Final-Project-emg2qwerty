#!/usr/bin/env python3
"""Collect logs/**/results.json into one CSV (and print a table).

Usage: python scripts/collect_results.py [LOG_ROOT] [--out results.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def first(metrics: list[dict], key: str) -> float | None:
    for m in metrics or []:
        if key in m:
            return round(float(m[key]), 3)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="logs", type=Path)
    ap.add_argument("--out", default="results.csv", type=Path)
    args = ap.parse_args()

    rows = []
    for path in sorted(args.root.glob("**/results.json")):
        r = json.loads(path.read_text())
        run_dir = path.parent
        rows.append({
            "queue": run_dir.parent.name,
            "run": run_dir.name,
            "val_CER": first(r["val_metrics"], "val/CER"),
            "valfull_CER": first(r.get("valfull_metrics"), "valfull/CER"),
            "test_CER": first(r["test_metrics"], "test/CER"),
            "test_IER": first(r["test_metrics"], "test/IER"),
            "test_DER": first(r["test_metrics"], "test/DER"),
            "test_SER": first(r["test_metrics"], "test/SER"),
            "params_M": round(r.get("num_params", 0) / 1e6, 2),
            "epochs": r.get("epochs_trained"),
            "hours": round(r.get("train_seconds", 0) / 3600, 2),
            "overrides": " ".join(o for o in r.get("overrides", [])
                                  if not o.startswith("hydra.")),
        })

    if not rows:
        print("no results found under", args.root)
        return
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    cols = ["queue", "run", "val_CER", "valfull_CER", "test_CER", "params_M", "epochs", "hours"]
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))
    print(f"\nwrote {args.out} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
