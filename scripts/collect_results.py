#!/usr/bin/env python3
"""Collect logs/**/results.json into one CSV (and print a table).

Test metrics are left out unless --show-test is given: every run evaluates the
test session when it finishes, but configurations are chosen on validation only,
so the test numbers stay out of sight until those choices are frozen.

I/D/S are named from the model's point of view (D = keys the model missed). The
logged IER/DER use the opposite naming (see emg2qwerty/metrics.py) and are
swapped here.

Usage: python scripts/collect_results.py [LOG_ROOT] [--out results.csv] [--show-test]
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
    ap.add_argument("--show-test", action="store_true",
                    help="include test metrics (only once all val-based choices are frozen)")
    args = ap.parse_args()

    rows = []
    for path in sorted(args.root.glob("**/results.json")):
        r = json.loads(path.read_text())
        run_dir = path.parent
        valfull, test = r.get("valfull_metrics"), r["test_metrics"]
        row = {
            "queue": run_dir.parent.name,
            "run": run_dir.name,
            "val_CER": first(r["val_metrics"], "val/CER"),
            "valfull_CER": first(valfull, "valfull/CER"),
            # model-relative naming: logged DER = model insertions, IER = model deletions
            "valfull_I": first(valfull, "valfull/DER"),
            "valfull_D": first(valfull, "valfull/IER"),
            "valfull_S": first(valfull, "valfull/SER"),
        }
        if args.show_test:
            row.update({
                "test_CER": first(test, "test/CER"),
                "test_I": first(test, "test/DER"),
                "test_D": first(test, "test/IER"),
                "test_S": first(test, "test/SER"),
            })
        row.update({
            "params_M": round(r.get("num_params", 0) / 1e6, 2),
            "epochs": r.get("epochs_trained"),
            "steps": r.get("optimizer_steps"),
            "train_min": r.get("train_minutes"),
            "hours": round((r.get("train_seconds") or 0) / 3600, 2),
            "overrides": " ".join(o for o in r.get("overrides", [])
                                  if not o.startswith("hydra.")),
        })
        rows.append(row)

    if not rows:
        print("no results found under", args.root)
        return
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    cols = ["queue", "run", "val_CER", "valfull_CER", *(["test_CER"] if args.show_test else []),
            "params_M", "epochs", "hours"]
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))
    print(f"\nwrote {args.out} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
