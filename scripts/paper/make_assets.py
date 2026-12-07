#!/usr/bin/env python3
"""Figures and LaTeX tables for the paper, built from logs/ (val and test).

Writes OUT/figures/*.pdf (+ .png previews), OUT/tables/*.tex and
OUT/numbers.json with the numbers quoted in the text. Runs that are still
training are skipped and listed under "missing", so this can be re-run as
results arrive.

Usage (lab machine, repo root):
    python scripts/paper/make_assets.py --out ~/ece147a/paper_assets
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from analyze_errors import BS, ENTER, load_system, per_prompt_errors  # noqa: E402
from make_jobs import TUNE_CONFIGS, tune_source  # noqa: E402

LOGS = REPO / "logs"
SEEDS = (1501, 2, 3)
ENCODERS = ["tds", "bilstm", "bigru", "tds_bilstm", "lstm_causal", "conformer", "transformer"]
NAMES = {"tds": "TDS (baseline)", "bilstm": "BiLSTM", "bigru": "BiGRU", "tds_bilstm": "TDS+BiLSTM",
         "lstm_causal": "Causal LSTM", "conformer": "Conformer", "transformer": "Transformer"}
SHORT = {**NAMES, "tds": "TDS"}
# Reference categorical palette (dataviz skill), slots in their documented order,
# one fixed slot per encoder in every figure; markers are the secondary encoding.
COLORS = {"bilstm": "#257de0", "tds": "#f47230", "bigru": "#00b894", "tds_bilstm": "#f2a600",
          "conformer": "#ee7fac", "transformer": "#008a17", "lstm_causal": "#6a4ce2"}
MARKERS = {"bilstm": "o", "tds": "s", "bigru": "^", "tds_bilstm": "D", "conformer": "v",
           "transformer": "P", "lstm_causal": "X"}
RECURRENT = ("bilstm", "bigru", "tds_bilstm", "lstm_causal")
ATTENTION = ("conformer", "transformer")
INK, INK2, GRID, LIGHT = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
# TDS receptive field 1 / 2 / 4 s at the default 150-epoch budget (seeds 1501, 2, 3;
# 1 s = the default-recipe runs of the main table)
TDS_RF150 = {1: ["arch/tds", "e1_seeds/tds_s2", "e1_seeds/tds_s3"],
             2: [f"supp_rf150/tds_rf2s_s{s}" for s in SEEDS],
             4: [f"supp_rf150/tds_rf4s_s{s}" for s in SEEDS]}
# A6. Views: seconds of signal every output frame sees before and after it. The default-recipe
# BiLSTMs are decoded without retraining under each view (retest.py --view-seconds, results tag
# _view<past>_<future>): the views of TDS at a 1 / 2 / 4 s receptive field (0.9 past : 0.1 future),
# a sweep of the lookahead at 0.9 s of past, and the centred views of the TDS runs below.
VIEW_TDS = {1: "0.9_0.1", 2: "1.8_0.2", 4: "3.6_0.4"}
VIEW_LOOKAHEAD = {0.1: "0.9_0.1", 0.2: "0.9_0.2", 0.4: "0.9_0.4", 0.8: "0.9_0.8", 1.6: "0.9_1.6"}
VIEW_SYM = {1: "0.5_0.5", 2: "1.0_1.0", 4: "2.0_2.0"}
# TDS retrained with its receptive field centred on the output frame (1 s: 0.5 + 0.5 s, 2 s: 1 + 1 s,
# 4 s: 2 + 2 s)
TDS_SYM = {w: [f"supp_sym/tds_sym{w}s_s{s}" for s in SEEDS] for w in (1, 2, 4)}
# BiLSTM with 1 kHz input at the default 150-epoch budget (A5); 2 kHz = the default recipe
FS1K150 = [f"supp_fs150/bilstm_fs1000_s{s}" for s in SEEDS]
MISSING: list[str] = []

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5,
    "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.3, "lines.markersize": 4, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


# ----------------------------------------------------------------------------- loading
def load(path: Path) -> dict | None:
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    MISSING.append(str(path.relative_to(REPO)))
    return None


def cer(run: str, split: str = "test", tag: str = "") -> float | None:
    r = load(LOGS / run / f"results{tag}.json")
    if r is None:
        return None
    return r["valfull_metrics"][0]["valfull/CER"] if split == "val" else r["test_metrics"][0]["test/CER"]


def runs(arch: str, recipe: str) -> list[str]:
    if recipe == "tuned":
        return [f"e1_final/{arch}_tuned_s{s}" for s in SEEDS]
    return [f"arch/{arch}"] + [f"e1_seeds/{arch}_s{s}" for s in SEEDS[1:]]


def tag_of(arch: str, protocol: str) -> str:
    """results file tag: "4s" = matched 4 s chunks, "full" = whole-session context."""
    return "_chunk4s" if (arch in RECURRENT and protocol == "4s") else ""


def mtag(model: str) -> str:
    """Matched 4 s protocol: recurrent encoders use their 4 s chunk re-evaluation;
    TDS (fixed receptive field) and the attention models need none."""
    return "_chunk4s" if model in RECURRENT else ""


def values(run_list: list[str], split: str = "test", tag: str = "") -> list[float]:
    return [x for x in (cer(r, split, tag) for r in run_list) if x is not None]


def lm_dir(run: str, arch: str, protocol: str) -> Path:
    return LOGS / run / ("eval_chunk4s" if (arch in RECURRENT and protocol == "4s") else "")


def lm_values(arch: str, recipe: str, protocol: str, key: str, split: str = "test") -> list[float]:
    out = []
    for r in runs(arch, recipe):
        d = load(lm_dir(r, arch, protocol) / "lm_decoding_main.json")
        if d:
            out.append(d[key][f"{split}_CER"])
    return out


def mean(xs: list[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


def pm(xs: list[float], digits: int = 1) -> str:
    if not xs:
        return "--"
    if len(xs) == 1:
        return f"{xs[0]:.{digits}f}"
    return f"{st.mean(xs):.{digits}f}$\\pm${st.stdev(xs):.{digits}f}"


# ----------------------------------------------------------------------------- statistics
def prompt_errors(spec: str) -> list[dict]:
    _, preds, targets = load_system(spec, "test")
    prompts: list[dict] = []
    for p, t in zip(preds, targets):
        prompts += per_prompt_errors(p, t)[0]
    return prompts


def pooled(specs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-prompt error and key counts, summed over the given runs (seeds)."""
    per = [prompt_errors(s) for s in specs]
    err = np.array([[p.get("S", 0) + p.get("D", 0) + p.get("I", 0) for p in run] for run in per]).sum(0)
    keys = np.array([[p["N"] for p in run] for run in per]).sum(0)
    return err, keys


def paired_ci(a: list[str], b: list[str], n: int = 4000) -> dict:
    """CER(a) - CER(b) with seeds pooled, 95% interval from a paired bootstrap over prompts."""
    ea, na = pooled(a)
    eb, nb = pooled(b)
    idx = np.random.default_rng(0).integers(0, len(ea), size=(n, len(ea)))
    diff = 100 * ea[idx].sum(1) / na[idx].sum(1) - 100 * eb[idx].sum(1) / nb[idx].sum(1)
    return {"a": round(100 * ea.sum() / na.sum(), 2), "b": round(100 * eb.sum() / nb.sum(), 2),
            "diff": round(100 * ea.sum() / na.sum() - 100 * eb.sum() / nb.sum(), 3),
            "ci95": [round(float(np.percentile(diff, 2.5)), 3), round(float(np.percentile(diff, 97.5)), 3)]}


def prompt_types(target: str) -> list[str]:
    """Type of every prompt of a session target: each session opens, is halved and (train, test)
    closes with the pangram; the prompts between the first two pangrams are random dictionary
    words, those after the second are consecutive sentences cut into four-word prompts."""
    def typed(p: str) -> str:
        out: list[str] = []
        for ch in p:
            if ch == BS:
                out[-1:] = []
            else:
                out.append(ch)
        return "".join(out)

    prompts = target.split(ENTER)
    if prompts and prompts[-1] == "":
        prompts = prompts[:-1]
    pang = [i for i, q in enumerate(prompts) if "quick brown fox" in typed(q)]
    assert len(pang) == 3, pang
    return ["pangram" if i in pang else "words" if pang[0] < i < pang[1] else "sentences" if pang[1] < i < pang[2]
            else "other" for i in range(len(prompts))]


def masked_ci(a: list[str], b: list[str], mask: np.ndarray, n: int = 4000) -> dict:
    """paired_ci restricted to the prompts in mask (resampling those prompts only)."""
    ea, na = pooled(a)
    eb, nb = pooled(b)
    sel = np.flatnonzero(mask)
    idx = sel[np.random.default_rng(0).integers(0, len(sel), size=(n, len(sel)))]
    diff = 100 * ea[idx].sum(1) / na[idx].sum(1) - 100 * eb[idx].sum(1) / nb[idx].sum(1)
    ca, cb = 100 * ea[sel].sum() / na[sel].sum(), 100 * eb[sel].sum() / nb[sel].sum()
    return {"a": round(ca, 2), "b": round(cb, 2), "diff": round(ca - cb, 3),
            "ci95": [round(float(np.percentile(diff, 2.5)), 3), round(float(np.percentile(diff, 97.5)), 3)]}


def specs(arch: str, recipe: str, protocol: str, lm: bool) -> list[str]:
    out = []
    for r in runs(arch, recipe):
        d = lm_dir(r, arch, protocol)
        if (d / "test_outputs/decodings.json").exists():
            out.append(str(d) + (":main" if lm else ""))
    return out


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / "figures" / f"{name}.pdf")
    fig.savefig(out / "figures" / f"{name}.png", dpi=220)
    plt.close(fig)


def style_log2(ax, ticks, labels) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.minorticks_off()


# ----------------------------------------------------------------------------- figure 1
def figure_frame_context(out: Path, numbers: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.0), gridspec_kw={"width_ratios": [1, 1.12, 1.12]})
    ax = axes[0]
    rates = {64: 31.25, 32: 62.5, 16: 125, 8: 250}
    fr = numbers.setdefault("frame_rate", {})
    for m in ("tds", "bilstm"):
        xs, ys = [], []
        for hop, hz in sorted(rates.items(), key=lambda kv: kv[1]):
            v = values([f"e3_resolution/{m}_hop{hop}_s{s}" for s in (1501, 2)], "test", mtag(m))
            ax.scatter([hz] * len(v), v, s=7, color=COLORS[m], alpha=0.45, lw=0, zorder=2)
            xs.append(hz)
            ys.append(mean(v))
            fr[f"{m}_75ep_{hz}"] = v
        ax.plot(xs, ys, color=COLORS[m], marker=MARKERS[m], ms=3.6, zorder=3)
        full = {125: values(runs(m, "default"), "test", mtag(m)),
                62.5: values([f"supp_frame/{m}_hop32_s{s}" for s in SEEDS], "test", mtag(m))}
        if m == "bilstm":
            full[250] = values([f"supp_frame/bilstm_hop8_s{s}" for s in (1501, 2)], "test", mtag(m))
        pts = sorted((hz, v) for hz, v in full.items() if v)
        for hz, v in pts:
            fr[f"{m}_150ep_{hz}"] = v
        if pts:
            ax.plot([p[0] for p in pts], [mean(p[1]) for p in pts], color=COLORS[m], ls="--", lw=1.0,
                    marker=MARKERS[m], ms=3.6, mfc="white", mec=COLORS[m], mew=0.9, zorder=3)
    style_log2(ax, [31.25, 62.5, 125, 250], ["31", "62.5", "125", "250"])
    ax.set_yticks([15, 20, 25])
    ax.set_xlabel("Frame rate (Hz)")
    ax.set_ylabel("Test CER (%)")
    ax.set_title("(a) Frame rate", loc="left")
    ax.legend([Line2D([], [], color=COLORS["tds"], marker="s", ms=3.6), Line2D([], [], color=COLORS["bilstm"], marker="o", ms=3.4),
               Line2D([], [], color=INK2, marker="o", ms=3), Line2D([], [], color=INK2, ls="--", marker="o", ms=3, mfc="white")],
              ["TDS", "BiLSTM", "75 epochs", "150 epochs"], loc="upper left", handlelength=2.0, labelspacing=0.25,
              borderaxespad=0.1)

    # (b) paired 62.5 vs 125 Hz effect per encoder in the tuning grid (test)
    ax = axes[1]
    grid = numbers.setdefault("grid", {})
    effects = {}
    for arch in ENCODERS:
        d = {}
        for cfg, *_ in TUNE_CONFIGS:
            r = load(REPO / tune_source(arch, cfg) / "results.json")
            if r:
                d[cfg] = (r["valfull_metrics"][0]["valfull/CER"], r["test_metrics"][0]["test/CER"])
        diffs = [d[f"62hz_spec{sp}{fs}"][1] - d[f"125hz_spec{sp}{fs}"][1]
                 for sp in ("on", "off") for fs in ("", "_fs1k") if f"62hz_spec{sp}{fs}" in d and f"125hz_spec{sp}{fs}" in d]
        vdiffs = [d[f"62hz_spec{sp}{fs}"][0] - d[f"125hz_spec{sp}{fs}"][0]
                  for sp in ("on", "off") for fs in ("", "_fs1k") if f"62hz_spec{sp}{fs}" in d and f"125hz_spec{sp}{fs}" in d]
        effects[arch] = diffs
        grid[arch] = {"test_diffs": [round(x, 2) for x in diffs], "val_diffs": [round(x, 2) for x in vdiffs]}
    order = sorted(ENCODERS, key=lambda a: mean(effects[a]), reverse=True)
    for y, arch in enumerate(order):
        ax.barh(y, mean(effects[arch]), height=0.5, color=COLORS[arch], alpha=0.85, zorder=2)
        ax.scatter(effects[arch], [y] * len(effects[arch]), s=6, color=INK, zorder=3, lw=0)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([SHORT[a] for a in order])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Test CER change, 62.5 vs 125 Hz")
    ax.set_title("(b) Lower frame rate, 7 encoders", loc="left")
    all_t = [x for a in ENCODERS for x in grid[a]["test_diffs"]]
    all_v = [x for a in ENCODERS for x in grid[a]["val_diffs"]]
    grid["summary"] = {"pairs": len(all_t), "test_better": sum(x < 0 for x in all_t),
                       "val_better": sum(x < 0 for x in all_v), "test_mean": round(mean(all_t), 2),
                       "val_mean": round(mean(all_v), 2)}

    # (c) lookahead: default recipe throughout. TDS is retrained for every view; the three
    # BiLSTMs are the same models decoded under each view (no retraining).
    ax = axes[2]
    ctx = numbers.setdefault("context", {})
    views = numbers.setdefault("views", {})
    bil = runs("bilstm", "default")

    def view_values(tag: str) -> list[float]:
        v = values(bil, "test", f"_view{tag}")
        if len(v) == len(bil):
            views[f"bilstm_{tag}"] = {"test": [round(x, 2) for x in v],
                                      "val": [round(x, 2) for x in values(bil, "val", f"_view{tag}")]}
            return v
        return []

    tds150 = {}
    for w, run_list in TDS_RF150.items():
        v = values(run_list)
        if len(v) == len(run_list):
            tds150[w] = v
            ctx[f"tds_rf150_{w}s"] = [round(x, 2) for x in v]
    tds_sym = {}
    for w, run_list in TDS_SYM.items():
        v = values(run_list)
        if len(v) == len(run_list):
            tds_sym[w] = v
            views[f"tds_sym_{w}s"] = {"test": [round(x, 2) for x in v],
                                      "val": [round(x, 2) for x in values(run_list, "val")]}
    look = {f: view_values(tag) for f, tag in VIEW_LOOKAHEAD.items()}
    look = {f: v for f, v in look.items() if v}
    same = {0.1 * w: view_values(tag) for w, tag in VIEW_TDS.items()}
    centred = {0.5 * w: view_values(tag) for w, tag in VIEW_SYM.items()}
    B, T = COLORS["bilstm"], COLORS["tds"]
    if look:
        ax.plot(list(look), [mean(v) for v in look.values()], color=B, marker="o", ms=3.4, zorder=3)
    pts = {f: v for f, v in {**same, **centred}.items() if v and f != 0.1}
    ax.plot(list(pts), [mean(v) for v in pts.values()], ls="none", marker="o", ms=3.6, mfc="white", mec=B,
            mew=0.9, zorder=4)
    if tds150:
        ax.plot([0.1 * w for w in tds150], [mean(v) for v in tds150.values()], color=T, marker="s", ms=3.6, zorder=3)
        for w, v in tds150.items():
            ax.annotate(f"{w} s", (0.1 * w, mean(v) + 0.7), ha="center", va="bottom", fontsize=6.0, color=INK2)
    if tds_sym:
        ax.plot([0.5 * w for w in tds_sym], [mean(v) for v in tds_sym.values()], color=T, ls="--", lw=1.0,
                marker="s", ms=3.6, mfc="white", mec=T, mew=0.9, zorder=3)
    style_log2(ax, [0.1, 0.2, 0.4, 0.8, 1.6], ["0.1", "0.2", "0.4", "0.8", "1.6"])
    ax.set_ylim(13, 32)
    ax.set_xlim(0.085, 2.45)
    ax.set_yticks([15, 20, 25, 30])
    ax.set_xlabel("Lookahead (s)")
    ax.set_title("(c) Lookahead", loc="left")
    handles = [Line2D([], [], color=T, marker="s", ms=3.6, lw=1.1),
               Line2D([], [], color=T, ls="--", marker="s", ms=3.6, mfc="white", lw=1.0),
               Line2D([], [], color=B, marker="o", ms=3.4, lw=1.1),
               Line2D([], [], color=B, ls="none", marker="o", ms=3.6, mfc="white", mew=0.9)]
    labels = ["TDS, 9:1 field", "TDS, centred", "BiLSTM, 0.9 s past", "BiLSTM, TDS view"]
    if not tds_sym:
        handles.pop(1), labels.pop(1)
    ax.legend(handles, labels, loc="upper right", handlelength=1.7, handletextpad=0.4, borderaxespad=0.0,
              labelspacing=0.22, fontsize=6.2)

    # the two encoders of (a) are labelled directly; (b) names its encoders on the axis
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "frame_context")


def figure_app_context(out: Path, numbers: dict) -> None:
    """Appendix: test CER against a symmetric visible window, tuned encoders, and the default-recipe
    BiLSTM with TDS retrained at a 1 / 2 / 4 s receptive field."""
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    windows = [1, 2, 4, 8]
    ctx = numbers.setdefault("context", {})
    for arch in ("bilstm", "bigru", "tds_bilstm", "lstm_causal", "conformer", "transformer"):
        means, stds = [], []
        for w in windows:
            v = values(runs(arch, "tuned"), "test", f"_ctx{w}s")
            means.append(mean(v))
            stds.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
            ctx[f"{arch}_{w}s"] = [round(x, 2) for x in v]
        shown = [m if m is not None and m < 32 else np.nan for m in means]
        ax.errorbar(windows, shown, yerr=stds, color=COLORS[arch], marker=MARKERS[arch], ms=3.4,
                    lw=1.1, elinewidth=0.6, capsize=1.2, zorder=3, label=SHORT[arch])
        for w, m in zip(windows, means):
            if m is not None and m >= 32:  # off the scale: an arrowhead at the top edge
                ax.scatter([w * 1.12], [31.4], marker="^", s=14, color=COLORS[arch], zorder=4, clip_on=False)
                ax.annotate(f"{m:.0f}%", (w * 1.24, 31.4), color=INK2, fontsize=6.2, ha="left", va="center")
    # The same comparison without tuning, at the default 150-epoch budget (dashed,
    # three seeds): TDS retrained with a 1 / 2 / 4 s receptive field (A2b, A4) and
    # the default-recipe BiLSTM decoded with windows of the same widths. The 75-epoch
    # versions (A2 and the E3 BiLSTM, seeds 1501 and 2): numbers.json only.
    tds150, bil150 = {}, {}
    for w, run_list in TDS_RF150.items():
        v = values(run_list)
        if len(v) == len(run_list):
            tds150[w] = v
        v = values(runs("bilstm", "default"), "test", f"_ctx{w}s")
        if len(v) == len(SEEDS):
            bil150[w] = v
            ctx[f"bilstm_150ep_{w}s"] = [round(x, 2) for x in v]
    for w, name in ((1, "e3_resolution/tds_hop16"), (2, "supp_rf/tds_rf2s"), (4, "supp_rf/tds_rf4s")):
        v = values([f"{name}_s{s}" for s in (1501, 2)])
        if v:
            ctx[f"tds_rf_{w}s"] = [round(x, 2) for x in v]
        v = values([f"e3_resolution/bilstm_hop16_s{s}" for s in (1501, 2)], "test", f"_ctx{w}s")
        if v:
            ctx[f"bilstm_75ep_{w}s"] = [round(x, 2) for x in v]
    for d, arch, marker, ms, name in ((tds150, "tds", "s", 3.6, "TDS, receptive field 1/2/4 s"),
                                      (bil150, "bilstm", "o", 3.4, "BiLSTM, default recipe")):
        if d:
            ax.plot(list(d), [mean(v) for v in d.values()], color=COLORS[arch], ls="--", lw=1.1,
                    marker=marker, ms=ms, mfc="white", mec=COLORS[arch], mew=0.9, zorder=3, label=name)
    style_log2(ax, windows, ["1", "2", "4", "8"])
    ax.set_ylim(10, 32)
    ax.set_xlim(0.85, 11)
    ax.set_xlabel("Visible window per output frame (s)")
    ax.set_ylabel("Test CER (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, out, "app_context")


# ----------------------------------------------------------------------------- figure 2
def figure_decoding(out: Path, numbers: dict) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 1.95), gridspec_kw={"width_ratios": [1.5, 1]})
    dec = numbers.setdefault("decoding", {})
    rows = []
    for arch in ENCODERS:
        g = mean(lm_values(arch, "tuned", "4s", "greedy"))
        b = mean(lm_values(arch, "tuned", "4s", "beam_no_lm"))
        lm = mean(lm_values(arch, "tuned", "4s", "beam_lm"))
        if None in (g, b, lm):
            continue
        rows.append((arch, g, b, lm))
        dec[arch] = {"greedy": round(g, 2), "beam": round(b, 2), "lm": round(lm, 2),
                     "rel_reduction": round(100 * (g - lm) / g, 1)}
    rows.sort(key=lambda r: r[3], reverse=True)
    for y, (arch, g, b, lm) in enumerate(rows):
        c = COLORS[arch]
        ax.plot([lm, g], [y, y], color=c, lw=1.0, alpha=0.6, zorder=2)
        ax.scatter([g], [y], s=16, facecolors="white", edgecolors=c, linewidths=0.9, zorder=3)
        ax.scatter([b], [y], s=26, marker="|", color=c, linewidths=0.9, zorder=3)
        ax.scatter([lm], [y], s=16, color=c, zorder=4, lw=0)
        ax.annotate(f"$-${100 * (g - lm) / g:.0f}%", (g + 0.5, y), va="center", fontsize=6.3, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([SHORT[r[0]] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(5, 25)
    ax.set_xticks([5, 10, 15, 20, 25])
    ax.set_xlabel("Test CER (%), matched 4 s context")
    ax.set_title("(a) Greedy, beam, beam + LM (tuned encoders)", loc="left")
    ax.legend([Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, ms=3.5),
               Line2D([], [], ls="", marker="|", color=INK2, ms=5),
               Line2D([], [], ls="", marker="o", color=INK2, ms=3.5)],
              ["greedy", "beam, no LM", "beam + LM"], loc="upper right", handletextpad=0.3)

    # (b) ordinary typing vs correction episodes in the final system
    final = str(LOGS / "ensemble/conformer3_logprob")
    regions = {}
    for label, spec in (("greedy", final), ("beam + LM", final + ":main")):
        _, preds, targets = load_system(spec, "test")
        det = {}
        for p, t in zip(preds, targets):
            for k, v in per_prompt_errors(p, t)[1].items():
                det[k] = det.get(k, 0) + v
        regions[label] = det
    numbers["correction_final"] = regions
    cats = [("normal", "Ordinary typing"), ("corr", "Correction episodes")]
    width = 0.34
    for i, (label, colour) in enumerate((("greedy", LIGHT), ("beam + LM", INK2))):
        det = regions[label]
        rates = [100 * det.get(f"{k}_errors", 0) / det[f"{k}_keys"] for k, _ in cats]
        xs = [j + (i - 0.5) * width for j in range(len(cats))]
        bx.bar(xs, rates, width=width * 0.92, color=colour, label=label, zorder=2)
        for x, r, (k, _) in zip(xs, rates, cats):
            bx.annotate(f"{det.get(f'{k}_errors', 0)}", (x, r + 0.6), ha="center", fontsize=6.3, color=INK)
    det = regions["greedy"]
    bx.set_xticks(range(len(cats)))
    bx.set_xticklabels([f"{name}\n({det[f'{k}_keys']} keys)" for k, name in cats])
    bx.set_ylabel("Error rate (%)")
    bx.set_ylim(0, 36)
    bx.set_title("(b) Final system: where errors remain", loc="left")
    bx.legend(loc="upper left")
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "decoding")


# ----------------------------------------------------------------------------- figure 3
def figure_secondary(out: Path, numbers: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.45))
    sec = numbers.setdefault("secondary", {})

    ax = axes[0, 0]
    fs_tags = {250: "fs250", 500: "fs500", 1000: "fs1000", 2000: "hop16"}
    for m in ("tds", "bilstm"):
        xs, ys = [], []
        for fs, tag in fs_tags.items():
            v = values([f"e3_resolution/{m}_{tag}_s{s}" for s in (1501, 2)], "test", mtag(m))
            ax.scatter([fs] * len(v), v, s=7, color=COLORS[m], alpha=0.45, lw=0)
            xs.append(fs)
            ys.append(mean(v))
            sec[f"{m}_fs{fs}"] = [round(x, 2) for x in v]
        ax.plot(xs, ys, color=COLORS[m], marker=MARKERS[m], ms=3.6, label=SHORT[m])
        v = values([f"e3_resolution/{m}_bins17_s{s}" for s in (1501, 2)], "test", mtag(m))
        sec[f"{m}_bandcut"] = [round(x, 2) for x in v]
        ax.scatter([1000 * 1.12], [mean(v)], marker="D", s=16, facecolors="white", edgecolors=COLORS[m],
                   linewidths=0.9, zorder=3)
    ax.scatter([], [], marker="D", s=16, facecolors="white", edgecolors=INK2, linewidths=0.9,
               label="2 kHz, bins $\\leq$500 Hz")
    # the BiLSTM at the full 150-epoch budget (A5; 2 kHz = the default recipe), dashed as in Fig. 2a
    full = {1000: values(FS1K150, "test", "_chunk4s"), 2000: values(runs("bilstm", "default"), "test", "_chunk4s")}
    for fs, v in full.items():
        sec[f"bilstm_150ep_fs{fs}"] = [round(x, 2) for x in v]
    if all(len(v) == len(SEEDS) for v in full.values()):
        ax.plot(list(full), [mean(v) for v in full.values()], color=COLORS["bilstm"], ls="--", lw=1.0,
                marker="o", ms=3.6, mfc="white", mec=COLORS["bilstm"], mew=0.9, zorder=3)
        # labelled directly: a fourth legend row would sit on the TDS line
        ax.annotate("150 epochs", (1600, 13.75), ha="center", va="top", fontsize=6.3, color=INK2)
    style_log2(ax, [250, 500, 1000, 2000], ["250", "500", "1000", "2000"])
    ax.set_xlabel("Sampling rate (Hz), 125 Hz frames")
    ax.set_ylabel("Test CER (%)")
    ax.set_title("(a) Sampling rate", loc="left")
    ax.set_ylim(12.5, 28)
    ax.set_yticks([15, 20, 25])
    ax.legend(loc="upper right", ncol=1, borderaxespad=0.2)

    # (b) session spectra: mean log-power in 250-750 Hz relative to the training mean
    ax = axes[0, 1]
    spectra = load(LOGS / "analysis/session_spectra.json")
    if spectra:
        sessions = spectra["sessions"]
        val_day = next(s["date"] for s in sessions if s["split"] == "val")
        test_day = next(s["date"] for s in sessions if s["split"] == "test")
        groups = {"Train, other days": [], "Train, val day": [], "Train, test day": [], "Val session": [],
                  "Test session": []}
        for s in sessions:
            d = 10 * 0.5 * (s["diff_from_train_mean"]["250-500"] + s["diff_from_train_mean"]["500-750"])  # dB
            if s["split"] == "val":
                groups["Val session"].append(d)
            elif s["split"] == "test":
                groups["Test session"].append(d)
            elif s["date"] == val_day:
                groups["Train, val day"].append(d)
            elif s["date"] == test_day:
                groups["Train, test day"].append(d)
            else:
                groups["Train, other days"].append(d)
        style = {"Train, other days": ("o", LIGHT), "Train, val day": ("s", INK2), "Train, test day": ("o", INK),
                 "Val session": ("s", INK2), "Test session": ("*", INK)}
        for y, (name, v) in enumerate(groups.items()):
            mk, colour = style[name]
            filled = name.endswith("session")
            ax.scatter(v, [y] * len(v), marker=mk, s=40 if mk == "*" else 16, zorder=3,
                       facecolors=colour if (filled or name == "Train, other days") else "white",
                       edgecolors=colour, linewidths=0.9)
        sec["spectra_db_250_750"] = {k: [round(x, 2) for x in v] for k, v in groups.items()}
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels(list(groups))
        ax.axvline(0, color=INK2, lw=0.6)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlabel("250-750 Hz power vs training mean (dB)")
        ax.set_title("(b) Session spectra", loc="left")

    # (c) leave-two-out by recording day (BiLSTM, ~9000 steps)
    ax = axes[1, 0]
    base = {1501: "e4_data/bilstm_n16", 2: "supp_days/bilstm_all16_s2"}
    conds = [("no_testday", "w/o test day"), ("no_valday", "w/o val day"), ("no_0603", "w/o 06-03"),
             ("no_0721", "w/o 07-21")]
    day = {}
    for split, colour, off in (("test", INK2, -0.18), ("val", LIGHT, 0.18)):
        ys, xs = [], []
        for j, (key, _) in enumerate(conds):
            deltas = []
            for s in (1501, 2):
                a = cer(f"supp_days/bilstm_{key}_s{s}", split, "_chunk4s")
                b = cer(base[s], split, "_chunk4s")
                if a is not None and b is not None:
                    deltas.append(a - b)
            day[f"{key}_{split}"] = [round(x, 2) for x in deltas]
            if deltas:
                ax.bar(j + off, mean(deltas), width=0.34, color=colour, zorder=2,
                       label=f"{split} session" if j == 0 or not xs else None)
                ax.scatter([j + off] * len(deltas), deltas, s=6, color=INK, lw=0, zorder=3)
                xs.append(j)
    sec["leave_two_out"] = day
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c[1] for c in conds])
    ax.set_ylabel("CER change vs all 16 (pts)")
    ax.set_title("(c) Leaving out two sessions by day", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right")

    # (d) data efficiency at ~9000 optimizer steps
    ax = axes[1, 1]
    rows = {}
    # E4 (TDS, BiLSTM, default-recipe Transformer) and A3 (Transformer at 62.5 Hz,
    # SpecAugment kept: run names transformer62_*), same subsets and steps
    for queue in ("e4_data", "supp_data_tf"):
        for p in sorted((LOGS / queue).glob("*/results.json")):
            r = json.loads(p.read_text())
            name = p.parent.name
            test = cer(f"{queue}/{name}", "test", mtag(name.split("_")[0]))
            if test is not None:
                rows[name] = (r["train_minutes"], test)
    curves, points = {}, {}
    for m in ("tds", "bilstm", "transformer", "transformer62"):
        xs, ys, pts = [], [], []
        for n in (1, 2, 4, 8, 16):
            names = [k for k in rows if k.startswith(f"{m}_n{n}_") or k == f"{m}_n{n}"]
            if not names:
                continue
            pts.append(([rows[k][0] for k in names], [rows[k][1] for k in names]))
            xs.append(mean(pts[-1][0]))
            ys.append(mean(pts[-1][1]))
        if len(xs) < 2:
            continue
        slope = float(np.polyfit(np.log(xs), np.log(ys), 1)[0])
        curves[m] = {"minutes": [round(x, 1) for x in xs], "test": [round(y, 2) for y in ys],
                     "exponent": round(-slope, 2), "runs": sum(len(v) for _, v in pts)}
        points[m] = (xs, ys, pts)
    sec["data_curves"] = curves
    # the 62.5 Hz Transformer curve replaces the unstable default-recipe one once complete
    tf = "transformer62" if len(points.get("transformer62", ((),))[0]) == 5 else "transformer"
    for m in ("tds", "bilstm", tf):
        if m not in points:
            continue
        xs, ys, pts = points[m]
        c = "transformer" if m == "transformer62" else m
        for mins, v in pts:
            ax.scatter(mins, v, s=7, color=COLORS[c], alpha=0.45, lw=0)
        label = {"transformer": "Transformer (default recipe)", "transformer62": "Transformer, 62.5 Hz"}.get(m) or SHORT[m]
        ax.plot(xs, ys, color=COLORS[c], marker=MARKERS[c], ms=3.6, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([15, 30, 60, 120, 240])
    ax.set_xticklabels(["15", "30", "60", "120", "240"])
    ax.set_yticks([15, 20, 30, 40, 60])
    ax.set_yticklabels(["15", "20", "30", "40", "60"])
    ax.minorticks_off()
    ax.set_xlabel("Training data (minutes)")
    ax.set_ylabel("Test CER (%)")
    ax.set_title("(d) Training data, equal steps", loc="left")
    ax.legend(loc="lower left")
    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    save(fig, out, "secondary")


# ----------------------------------------------------------------------------- tables
def table_encoders(out: Path, numbers: dict) -> None:
    cols = []  # per encoder: list of (values) for each column
    params = {}
    for arch in ENCODERS:
        r = load(LOGS / runs(arch, "default")[0] / "results.json")
        params[arch] = r["num_params"] / 1e6 if r else float("nan")
        row = [
            values(runs(arch, "default"), "val", tag_of(arch, "4s")),
            values(runs(arch, "default"), "test", tag_of(arch, "4s")),
            values(runs(arch, "tuned"), "val", tag_of(arch, "4s")),
            values(runs(arch, "tuned"), "test", tag_of(arch, "4s")),
            values(runs(arch, "tuned"), "test", "") if arch not in ATTENTION else [],
            lm_values(arch, "tuned", "4s", "beam_lm"),
        ]
        cols.append(row)
    best = [min(range(len(ENCODERS)), key=lambda i: mean(cols[i][j]) if cols[i][j] else 1e9) for j in range(6)]
    lines = []
    for i, arch in enumerate(ENCODERS):
        cells = []
        for j, v in enumerate(cols[i]):
            text = pm(v) if v else "--"
            cells.append(f"\\textbf{{{text}}}" if i == best[j] and v else text)
        lines.append(f"{NAMES[arch]} & {params[arch]:.1f} & " + " & ".join(cells) + r" \\")
    numbers["table1"] = {arch: [[round(x, 2) for x in v] for v in cols[i]] for i, arch in enumerate(ENCODERS)}
    tex = "\n".join([
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Default recipe, greedy} & \multicolumn{3}{c}{Tuned recipe, greedy} & Tuned \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}",
        r"Encoder & Params (M) & Val & Test & Val & Test & Test, full ctx. & + LM, test \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}",
    ])
    (out / "tables" / "encoders.tex").write_text(tex + "\n")


def table_final(out: Path, numbers: dict) -> None:
    tds_g = values(runs("tds", "default"))
    tds_lm = lm_values("tds", "default", "4s", "beam_lm")
    bigru_g = values(runs("bigru", "tuned"), "test", "")
    bigru_lm = lm_values("bigru", "tuned", "full", "beam_lm")
    ens = load(LOGS / "ensemble/conformer3_logprob/lm_decoding_main.json")
    ens_ci = None
    if ens:
        e, n = pooled([str(LOGS / "ensemble/conformer3_logprob") + ":main"])
        idx = np.random.default_rng(0).integers(0, len(e), size=(4000, len(e)))
        boot = 100 * e[idx].sum(1) / n[idx].sum(1)
        ens_ci = [round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)]
    numbers["final"] = {"tds_default_greedy": tds_g, "tds_default_lm": tds_lm, "bigru_full_greedy": bigru_g,
                        "bigru_full_lm": bigru_lm, "ensemble": ens and {"greedy": ens["greedy"]["test_CER"],
                                                                         "beam": ens["beam_no_lm"]["test_CER"],
                                                                         "lm": ens["beam_lm"]["test_CER"],
                                                                         "val_lm": ens["beam_lm"]["valfull_CER"],
                                                                         "lm_ci95": ens_ci}}
    ens_lm = f"\\textbf{{{ens['beam_lm']['test_CER']:.1f}}} [{ens_ci[0]:.1f}, {ens_ci[1]:.1f}]" if ens else "--"
    ens_g = f"{ens['greedy']['test_CER']:.1f}" if ens else "--"
    tex = "\n".join([
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"System & Evaluation & Greedy & + LM \\",
        r"\midrule",
        f"TDS baseline, default recipe & this work, 3 seeds & {pm(tds_g)} & {pm(tds_lm)} \\\\",
        f"BiGRU, tuned, full context & this work, 3 seeds & {pm(bigru_g)} & {pm(bigru_lm)} \\\\",
        f"Conformer, tuned, 3-seed ensemble & this work & {ens_g} & {ens_lm} \\\\",
        r"\midrule",
        r"Best prior course project (BiGRU)~\cite{mingwen2026project} & same split, 1 seed & -- & 6.81 \\",
        r"Personalized TDS, random init.~\cite{sivakumar2024emg2qwerty} & 8 other users & 15.4$\pm$5.9 & 9.6$\pm$5.2 \\",
        r"\bottomrule",
        r"\end{tabular}",
    ])
    (out / "tables" / "final.tex").write_text(tex + "\n")


def statistics(numbers: dict) -> None:
    ci = numbers.setdefault("paired_ci", {})
    pairs = {
        "bilstm_vs_tds_tuned_greedy_4s": (specs("bilstm", "tuned", "4s", False), specs("tds", "tuned", "4s", False)),
        "bilstm_vs_tds_tuned_lm_4s": (specs("bilstm", "tuned", "4s", True), specs("tds", "tuned", "4s", True)),
        "bilstm_vs_tds_default_greedy_4s": (specs("bilstm", "default", "4s", False), specs("tds", "default", "4s", False)),
        "conformer_tuned_vs_default_greedy": (specs("conformer", "tuned", "4s", False), specs("conformer", "default", "4s", False)),
        "lstm_causal_vs_tds_tuned_greedy": (specs("lstm_causal", "tuned", "4s", False), specs("tds", "tuned", "4s", False)),
        "transformer_vs_bilstm_tuned_lm_4s": (specs("transformer", "tuned", "4s", True), specs("bilstm", "tuned", "4s", True)),
        "bigru_full_vs_4s_tuned_greedy": (specs("bigru", "tuned", "full", False), specs("bigru", "tuned", "4s", False)),
    }
    for m in ("tds", "bilstm"):
        sub_dir = "/eval_chunk4s" if m in RECURRENT else ""
        a = [str(LOGS / f"supp_frame/{m}_hop32_s{s}") + sub_dir for s in SEEDS]
        b = [str(LOGS / r) + sub_dir for r in runs(m, "default")]
        if all(Path(x.split(":")[0], "test_outputs/decodings.json").exists() for x in a + b):
            pairs[f"{m}_62_vs_125_150ep_4s"] = (a, b)
    # equal context, same 75-epoch recipe and seeds: BiLSTM visible window vs TDS receptive field
    for w, name in ((1, "e3_resolution/tds_hop16"), (2, "supp_rf/tds_rf2s"), (4, "supp_rf/tds_rf4s")):
        a = [str(LOGS / f"e3_resolution/bilstm_hop16_s{s}/eval_ctx{w}s") for s in (1501, 2)]
        b = [str(LOGS / f"{name}_s{s}") for s in (1501, 2)]
        if all(Path(x, "test_outputs/decodings.json").exists() for x in a + b):
            pairs[f"bilstm_ctx{w}s_vs_tds_rf{w}s_75ep"] = (a, b)
    # the same at the default 150-epoch budget: default-recipe BiLSTM vs A2b / A4 (three seeds)
    for w, tds in TDS_RF150.items():
        a = [str(LOGS / r / f"eval_ctx{w}s") for r in runs("bilstm", "default")]
        b = [str(LOGS / r) for r in tds]
        if all(Path(x, "test_outputs/decodings.json").exists() for x in a + b):
            pairs[f"bilstm_ctx{w}s_vs_tds_rf{w}s_150ep"] = (a, b)
    # sampling rate at the default 150-epoch budget (A5): 1 kHz vs 2 kHz input, BiLSTM, 4 s chunks
    a = [str(LOGS / r / "eval_chunk4s") for r in FS1K150]
    b = [str(LOGS / r / "eval_chunk4s") for r in runs("bilstm", "default")]
    if all(Path(x, "test_outputs/decodings.json").exists() for x in a + b):
        pairs["bilstm_fs1000_vs_2000_150ep_4s"] = (a, b)
    b250 = [str(LOGS / f"supp_frame/bilstm_hop8_s{s}/eval_chunk4s") for s in (1501, 2)]
    if all(Path(x, "test_outputs/decodings.json").exists() for x in b250):
        numbers["bilstm_250_150ep_4s"] = values([f"supp_frame/bilstm_hop8_s{s}" for s in (1501, 2)], "test", "_chunk4s")
    # leave-two-out: pooled-seed paired intervals against all 16 sessions
    base = [str(LOGS / "e4_data/bilstm_n16/eval_chunk4s"), str(LOGS / "supp_days/bilstm_all16_s2/eval_chunk4s")]
    for key in ("no_testday", "no_valday", "no_0603", "no_0721"):
        a = [str(LOGS / f"supp_days/bilstm_{key}_s{s}/eval_chunk4s") for s in (1501, 2)]
        if all(Path(x, "test_outputs/decodings.json").exists() for x in a + base):
            pairs[f"days_{key}_vs_all16_4s"] = (a, base)
    # A6: the default BiLSTMs under a limited view against TDS trained for that view, the steps
    # of the lookahead and past sweeps, and TDS with a centred receptive field
    def view(tag: str) -> list[str]:
        return [str(LOGS / r / f"eval_view{tag}") for r in runs("bilstm", "default")]

    rf = {w: [str(LOGS / r) for r in v] for w, v in TDS_RF150.items()}
    sym = {w: [str(LOGS / r) for r in v] for w, v in TDS_SYM.items()}
    chunk4 = [str(LOGS / r / "eval_chunk4s") for r in runs("bilstm", "default")]
    view_pairs = {f"bilstm_view{VIEW_TDS[w]}_vs_tds_rf{w}s": (view(VIEW_TDS[w]), rf[w]) for w in rf}
    view_pairs.update({
        "bilstm_view0.9_0.4_vs_tds_rf4s": (view("0.9_0.4"), rf[4]),
        "bilstm_view0.9_0.2_vs_tds_rf2s": (view("0.9_0.2"), rf[2]),
        "bilstm_view0.9_0.2_vs_view0.9_0.1": (view("0.9_0.2"), view("0.9_0.1")),
        "bilstm_view0.9_0.4_vs_view0.9_0.2": (view("0.9_0.4"), view("0.9_0.2")),
        "bilstm_view0.9_0.4_vs_view0.9_0.1": (view("0.9_0.4"), view("0.9_0.1")),
        "bilstm_view0.9_0.8_vs_view0.9_0.4": (view("0.9_0.8"), view("0.9_0.4")),
        "bilstm_view0.9_1.6_vs_view0.9_0.8": (view("0.9_1.6"), view("0.9_0.8")),
        "bilstm_view0.9_1.6_vs_view0.9_0.4": (view("0.9_1.6"), view("0.9_0.4")),
        "bilstm_view1.8_0.2_vs_view0.9_0.2": (view("1.8_0.2"), view("0.9_0.2")),
        "bilstm_view3.6_0.4_vs_view0.9_0.4": (view("3.6_0.4"), view("0.9_0.4")),
        "bilstm_view0.9_1.6_vs_chunk4s": (view("0.9_1.6"), chunk4),
        "tds_rf2s_vs_rf1s": (rf[2], rf[1]), "tds_rf4s_vs_rf1s": (rf[4], rf[1]),
    })
    for w in sym:
        view_pairs[f"tds_sym{w}s_vs_tds_rf{w}s"] = (sym[w], rf[w])
        view_pairs[f"bilstm_view{VIEW_SYM[w]}_vs_tds_sym{w}s"] = (view(VIEW_SYM[w]), sym[w])
    view_pairs["tds_sym2s_vs_tds_sym1s"] = (sym[2], sym[1])
    view_pairs["tds_sym4s_vs_tds_sym2s"] = (sym[4], sym[2])
    view_pairs["tds_sym4s_vs_tds_sym1s"] = (sym[4], sym[1])
    view_pairs["tds_sym4s_vs_tds_rf1s"] = (sym[4], rf[1])
    view_pairs["bilstm_view2.0_2.0_vs_view1.0_1.0"] = (view("2.0_2.0"), view("1.0_1.0"))
    view_pairs["bilstm_chunk4s_vs_tds_sym4s"] = (chunk4, sym[4])
    view_pairs["bilstm_view1.0_1.0_vs_view0.5_0.5"] = (view("1.0_1.0"), view("0.5_0.5"))
    view_pairs["tds_sym2s_vs_tds_rf1s"] = (sym[2], rf[1])
    view_pairs["bilstm_chunk4s_vs_tds_sym2s"] = (chunk4, sym[2])
    view_pairs["tds_sym1s_vs_tds_rf4s"] = (sym[1], rf[4])
    for name, (a, b) in view_pairs.items():
        if all(Path(x, "test_outputs/decodings.json").exists() for x in a + b):
            pairs[name] = (a, b)
        else:
            MISSING.append(f"paired_ci {name}")
    for name, (a, b) in pairs.items():
        if a and b and len(a) == len(b):
            ci[name] = paired_ci(a, b)

    # Prompt types on the test session: random words vs sentence fragments (the pangram, three
    # prompts, is left out of the split). The encoder comparison, the LM and the context effects
    # by type.
    _, _, targets = load_system(specs("tds", "default", "4s", False)[0], "test")
    types = np.array(prompt_types(targets[0]))
    bounds = [i for i, c in enumerate(targets[0]) if c == ENTER]
    starts = ([0] + [b + 1 for b in bounds])[:len(types)]
    lengths = np.diff(starts + [len(targets[0])])
    masks = {"all": np.ones(len(types), bool), "words": types == "words", "sentences": types == "sentences"}
    pt: dict = {"keys": {t: {"prompts": int((types == t).sum()), "keys": int(lengths[types == t].sum())}
                         for t in ("words", "sentences", "pangram")}, "cer": {}, "diff": {}, "lm_reduction_pct": {}}
    systems = {f"{arch}_{recipe}_{'lm' if lm else 'greedy'}": specs(arch, recipe, "4s", lm)
               for arch in ("tds", "bilstm") for recipe in ("default", "tuned") for lm in (False, True)}
    for name, sp in systems.items():
        if len(sp) == len(SEEDS):
            e, k = pooled(sp)
            pt["cer"][name] = {t: round(100 * e[m].sum() / k[m].sum(), 2) for t, m in masks.items()}
    comparisons = {f"bilstm_vs_tds_{c}": (systems[f"bilstm_{c}"], systems[f"tds_{c}"])
                   for c in ("default_greedy", "default_lm", "tuned_greedy", "tuned_lm")}
    comparisons["bilstm_window4s_vs_1s"] = tuple([str(LOGS / r / f"eval_ctx{w}s") for r in runs("bilstm", "default")]
                                                 for w in (4, 1))
    comparisons["bilstm_view3.6_0.4_vs_tds_rf4s"] = (view("3.6_0.4"), rf[4])
    comparisons["bilstm_view0.9_0.4_vs_view0.9_0.1"] = (view("0.9_0.4"), view("0.9_0.1"))
    comparisons["bilstm_view1.0_1.0_vs_tds_sym2s"] = (view("1.0_1.0"), sym[2])
    comparisons["tds_sym1s_vs_tds_rf1s"] = (sym[1], rf[1])
    for name, (a, b) in comparisons.items():
        if len(a) == len(b) == len(SEEDS) and all(Path(x.split(":")[0], "test_outputs/decodings.json").exists()
                                                  for x in a + b):
            pt["diff"][name] = {t: masked_ci(a, b, m) for t, m in masks.items()}
    for c in ("bilstm_default", "bilstm_tuned", "tds_default", "tds_tuned"):
        g, l = pt["cer"].get(f"{c}_greedy"), pt["cer"].get(f"{c}_lm")
        if g and l:
            pt["lm_reduction_pct"][c] = {t: round(100 * (1 - l[t] / g[t]), 1) for t in masks}
    numbers["prompt_types"] = pt
    # LM and correction episodes across all tuned models (matched 4 s context)
    corr = []
    for arch in ENCODERS:
        for g, l in zip(specs(arch, "tuned", "4s", False), specs(arch, "tuned", "4s", True)):
            out = {}
            for label, spec in (("greedy", g), ("lm", l)):
                _, preds, targets = load_system(spec, "test")
                det: dict = {}
                for p, t in zip(preds, targets):
                    for k, v in per_prompt_errors(p, t)[1].items():
                        det[k] = det.get(k, 0) + v
                out[label] = det
            corr.append({"arch": arch, "corr": [out["greedy"].get("corr_errors", 0), out["lm"].get("corr_errors", 0)],
                         "normal": [out["greedy"].get("normal_errors", 0), out["lm"].get("normal_errors", 0)]})
    numbers["correction_all_tuned"] = {
        "models": len(corr),
        "lm_raises_corr_errors": sum(c["corr"][1] > c["corr"][0] for c in corr),
        "normal_reduction_mean_pct": round(mean([100 * (c["normal"][0] - c["normal"][1]) / c["normal"][0] for c in corr]), 1),
        "corr_change_mean_pct": round(mean([100 * (c["corr"][1] - c["corr"][0]) / c["corr"][0] for c in corr]), 1),
        "per_model": corr,
    }


def table_study_map(out: Path, numbers: dict) -> None:
    """One row per explanation of the gap: the test that decides it, the result and the verdict."""
    ci = numbers["paired_ci"]

    def d(key: str, interval: bool = True) -> str:
        c = ci[key]
        s = f"${c['diff']:.1f}$"
        return s + (f" $[{c['ci95'][0]:.1f}, {c['ci95'][1]:.1f}]$" if interval else "")

    grid = numbers["grid"]
    eff = {a: -mean(grid[a]["test_diffs"]) for a in ENCODERS}
    pure = mean([eff["lstm_causal"], eff["transformer"]])
    birnn = mean([eff["bilstm"], eff["bigru"]])
    conv = max(eff["conformer"], eff["tds_bilstm"], eff["tds"])
    ctx = numbers["context"]
    tds_gain = mean(ctx["tds_rf150_1s"]) - min(mean(ctx["tds_rf150_2s"]), mean(ctx["tds_rf150_4s"]))
    bil_gain = mean(ctx["bilstm_150ep_1s"]) - mean(ctx["bilstm_150ep_4s"])
    tds_g = mean(values(runs("tds", "tuned"), "test", ""))
    bil_g = mean(values(runs("bilstm", "tuned"), "test", "_chunk4s"))
    cau_g = mean(values(runs("lstm_causal", "tuned"), "test", "_chunk4s"))
    tds_lm = mean(lm_values("tds", "tuned", "4s", "beam_lm"))
    bil_lm = mean(lm_values("bilstm", "tuned", "4s", "beam_lm"))
    kept = (tds_g - cau_g) / (tds_g - bil_g)
    rows = [
        ("Is the gap an artefact of recipe, protocol or seed?",
         r"Three seeds, matched 4\,s context, equal-budget tuning (Tab.~\ref{tab:encoders})",
         rf"{d('bilstm_vs_tds_default_greedy_4s')} with the default recipe, {d('bilstm_vs_tds_tuned_greedy_4s')} tuned",
         "No"),
        ("Does the frame rate favour some encoders?",
         r"Halve or double the frame rate (Fig.~\ref{fig:frame}a,b)",
         rf"62.5\,Hz better in {grid['summary']['test_better']} of {grid['summary']['pairs']} pairs; causal LSTM "
         rf"and Transformer gain {pure:.1f}, BiRNNs {birnn:.1f}, encoders with convolutions at most {conv:.1f}",
         "Partly: the gap remains at an equal frame rate"),
        ("Do sequence encoders win by seeing more context?",
         r"Widen the context from 1 to 4\,s (Fig.~\ref{fig:frame}c)",
         rf"TDS gains at most {tds_gain:.1f}, the BiLSTM {bil_gain:.1f}; gap "
         rf"{d('bilstm_ctx1s_vs_tds_rf1s_150ep', False)} at 1\,s, {d('bilstm_ctx2s_vs_tds_rf2s_150ep')} at 2\,s, "
         rf"{d('bilstm_ctx4s_vs_tds_rf4s_150ep', False)} at 4\,s",
         "No: they use context better"),
        ("Do they win by learning a language prior?",
         r"Decode with a character LM (Fig.~\ref{fig:decoding}a)",
         rf"{d('bilstm_vs_tds_tuned_lm_4s')}; BiLSTM error falls from "
         rf"{100 * bil_g / tds_g:.0f}\% to {100 * bil_lm / tds_lm:.0f}\% of the TDS error",
         "No: the LM does not replace the encoder"),
        ("Does future context matter?",
         r"Causal LSTM, past only (Fig.~\ref{fig:frame}c)",
         rf"Keeps {100 * kept:.0f}\% of the BiLSTM's advantage: {d('lstm_causal_vs_tds_tuned_greedy')} against TDS",
         "Yes"),
    ]
    rr = r">{\raggedright\arraybackslash}"  # needs \usepackage{array}
    lines = [rf"\begin{{tabular}}{{@{{}}{rr}p{{2.75cm}}{rr}p{{2.85cm}}{rr}p{{5.05cm}}{rr}p{{2.3cm}}@{{}}}}",
             r"\toprule",
             r"Question & Test & Result (test CER, points) & Answer \\", r"\midrule"]
    for i, (e, t, r, v) in enumerate(rows):
        if i:
            lines.append(r"\addlinespace[3pt]")
        lines.append(f"{e} & {t} & {r} & {v} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tables" / "study_map.tex").write_text("\n".join(lines) + "\n")
    numbers["study_map"] = {"frame_gain": {"pure": round(pure, 2), "birnn": round(birnn, 2), "conv_max": round(conv, 2)},
                            "context_gain": {"tds_max": round(tds_gain, 2), "bilstm": round(bil_gain, 2)},
                            "lm_ratio": [round(bil_g / tds_g, 3), round(bil_lm / tds_lm, 3)],
                            "causal_kept": round(kept, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path.home() / "ece147a/paper_assets")
    ap.add_argument("--skip-stats", action="store_true", help="skip the bootstrap / per-model error analyses")
    args = ap.parse_args()
    for sub in ("figures", "tables"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    numbers: dict = {}
    figure_frame_context(args.out, numbers)
    figure_app_context(args.out, numbers)
    figure_decoding(args.out, numbers)
    figure_secondary(args.out, numbers)
    table_encoders(args.out, numbers)
    table_final(args.out, numbers)
    if not args.skip_stats:
        statistics(numbers)
        try:
            table_study_map(args.out, numbers)
        except KeyError as e:  # runs still training
            print(f"study map skipped: {e} not available yet")
    numbers["missing"] = sorted(set(MISSING))
    (args.out / "numbers.json").write_text(json.dumps(numbers, indent=1))
    print(f"wrote {args.out}; {len(numbers['missing'])} missing result files")
    for m in numbers["missing"]:
        print("  missing:", m)


if __name__ == "__main__":
    main()
