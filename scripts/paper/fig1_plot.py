# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) sEMG power strip + context lanes -> cross-type inherit from heatmap/ (sequential single-hue raster,
#     no annotations, no colorbar) -> param inherit
# (b) aligned keystroke rows (target / greedy / + LM) -> no asset (assets/figures/other/ is empty) -> param inherit
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
#       "param inherit" = drawing function below that copies Class A/B/C values.
#       If a panel says "native run" and you write a drawing function, you broke the contract.
"""Figure 1 of the paper in two variants (A: panels a + b; B: panel a only).

Data: logs/analysis/fig1_segment.json (scripts/paper/fig1_data.py), a real 4 s
window of the test session; CER values are the paper's test results.

Usage (lab machine, repo root): python scripts/paper/fig1_plot.py --out ~/ece147a/paper_assets/figures
"""
# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING   = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"

# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,         # TrueType font embedding
    "svg.fonttype": "none",     # editable text in SVG
    "savefig.bbox": "tight",    # trim whitespace
    "savefig.dpi": 300,
})

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

# ----------------------------------------------------------------------------- figure-specific
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# Encoder colours by family, all from the palette above: convolutional = orange,
# bidirectional recurrent = blue, causal recurrent = purple; red only marks errors.
TDS_C, BILSTM_C, CAUSAL_C = CATEGORICAL[3], CATEGORICAL[0], CATEGORICAL[4]
MONO = "DejaVu Sans Mono"
SYMBOL = "DejaVu Sans"  # check and ballot marks (not in Liberation Sans)
NEUTRAL = CATEGORICAL[5]
SHADE = "#EDEDED"
# Test CER (%) shown in panel a (paper Sec. 3.3): TDS with a 1 / 2 / 4 s receptive field,
# default recipe at 150 epochs, three seeds (filled in main() from make_assets.py's
# numbers.json, context.tds_rf150_*), tuned causal LSTM (three seeds), tuned BiLSTM decoded
# with a symmetric 2 s window (three seeds).
CER = {"tds": None, "causal": 18.9, "bilstm": 13.2}
SHOW = {" ": "␣", "⌫": "⌫", "⏎": "⏎"}


def display(ch: str) -> str:
    return SHOW.get(ch, ch)


def panel_a(fig, spec, seg: dict, label: str = "a") -> None:
    sub = spec.subgridspec(3, 1, height_ratios=[1.0, 0.56, 1.05], hspace=0.04)
    ax_s, ax_k, ax_l = (fig.add_subplot(sub[i]) for i in range(3))
    ax_l.patch.set_visible(False)  # keep the key row's labels visible where they reach into the lanes
    ax_k.set_zorder(3)
    power = np.asarray(seg["power_z"])
    w = seg["window_s"]
    # strip: 32 electrodes x time, z-scored log power (31-500 Hz)
    ax_s.imshow(power, aspect="auto", cmap="Greys", vmin=-1.0, vmax=2.5, extent=[0, w, 32, 0],
                interpolation="nearest", rasterized=True)
    ax_s.axhline(16, color="white", lw=0.8)
    ax_s.set_yticks([8, 24])
    ax_s.set_yticklabels(["left", "right"])
    ax_s.tick_params(axis="y", length=0, pad=2)
    ax_s.set_ylabel("electrodes", labelpad=2)
    ax_s.set_xticks([])
    for side in ("left", "bottom"):
        ax_s.spines[side].set_visible(False)
    # keystrokes under the strip
    s, e = seg["segment_index"]
    corr = {s + i for i, c in enumerate(seg["rows"]["corr"]) if c}
    ax_k.set_xlim(0, w)
    ax_k.set_ylim(0, 1)
    ax_k.axis("off")
    gap = 0.11  # seconds between keys below which their labels go on a second row
    last = [-1.0, -1.0]  # last label position in each of two label rows
    for k in sorted(seg["keys"], key=lambda k: k["t"]):
        inside = s <= k["index"] < e
        colour = BLACK if inside else GREY
        row = 0 if k["t"] - last[0] >= gap else (1 if k["t"] - last[1] >= gap else 0)
        last[row] = k["t"]
        ax_k.plot([k["t"], k["t"]], [0.87, 1.0], color=colour, lw=0.6)
        ax_k.text(k["t"], 0.80 - 0.33 * row, display(k["char"]), ha="center", va="top", fontsize=6.5,
                  family=MONO, color=colour)
    cks = [k["t"] for k in seg["keys"] if k["index"] in corr]
    if cks:
        ax_k.plot([min(cks) - 0.04, max(cks) + 0.04], [0.0, 0.0], color=NEUTRAL, lw=0.8)
        ax_k.text(min(cks) - 0.08, 0.0, "correction", ha="right", va="center", fontsize=6, color=NEUTRAL)
    # context lanes around one output frame near the middle of the window
    tc = min((k["t"] for k in seg["keys"]), key=lambda t: abs(t - w / 2))
    ax_l.set_xlim(0, w)
    ax_l.set_ylim(-0.6, 2.6)
    lanes = {2: ("TDS, 1/2/4 s", TDS_C), 1: ("TDS, centred 1/2/4 s", TDS_C), 0: ("BiLSTM, 1+1 s", BILSTM_C)}
    h = 0.42
    # TDS as released: every output sees 0.9 of the receptive field before it and 0.1 after it. The
    # 1 s field (filled) and the widened 2 s / 4 s versions (dashed, dotted; clipped at the window edge)
    ax_l.add_patch(Rectangle((tc - 0.9, 2 - h / 2), 1.0, h, color=TDS_C, lw=0))
    for rf, ls in ((2.0, (0, (3, 2))), (4.0, (0, (1, 1.5)))):
        x0, x1 = max(0.0, tc - 0.9 * rf), min(w, tc + 0.1 * rf)
        ax_l.add_patch(Rectangle((x0, 2 - h / 2 - 0.08), x1 - x0, h + 0.16, fill=False,
                                 edgecolor=TDS_C, lw=0.8, ls=ls))
    # TDS retrained with the field centred on the output: 1 s (filled), 2 s (dashed), 4 s (dotted, clipped)
    ax_l.add_patch(Rectangle((tc - 0.5, 1 - h / 2), 1.0, h, color=TDS_C, lw=0))
    for half, ls in ((1.0, (0, (3, 2))), (2.0, (0, (1, 1.5)))):
        x0, x1 = max(0.0, tc - half), min(w, tc + half)
        ax_l.add_patch(Rectangle((x0, 1 - h / 2 - 0.08), x1 - x0, h + 0.16, fill=False, edgecolor=TDS_C, lw=0.8,
                                 ls=ls))
    # BiLSTM limited at inference to the view of the centred 2 s TDS: 1 s before and 1 s after the output
    ax_l.add_patch(FancyArrowPatch((tc - 1.0, 0), (tc + 1.0, 0), arrowstyle="<|-|>", mutation_scale=6,
                                   color=BILSTM_C, lw=2.4, shrinkA=0, shrinkB=0))
    for y, (name, colour) in lanes.items():
        ax_l.text(-0.06, y, name, ha="right", va="center", fontsize=7, color=colour, transform=ax_l.transData)
    ax_l.text(w + 0.10, 2, " / ".join(f"{v:.1f}" for v in CER["tds"]), ha="left", va="center", fontsize=7, color=BLACK)
    ax_l.text(w + 0.10, 1, " / ".join(f"{v:.1f}" for v in CER["tds_sym"]), ha="left", va="center", fontsize=7,
              color=BLACK)
    ax_l.text(w + 0.10, 0, f"{CER['bilstm']:.1f}", ha="left", va="center", fontsize=7, color=BLACK,
              fontweight="bold")
    ax_l.text(w + 0.10, 2.75, "test CER (%)", ha="left", va="bottom", fontsize=6, color=NEUTRAL)
    ax_s.axvline(tc, color=NEUTRAL, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    ax_l.axvline(tc, ymax=0.90, color=NEUTRAL, lw=0.6, ls=(0, (1, 1.5)), zorder=0)  # stops below the key row
    ax_l.set_yticks([])
    ax_l.spines["left"].set_visible(False)
    ax_l.set_xticks(np.arange(0, w + 0.01, 1.0))
    ax_l.set_xlabel("time (s)", labelpad=1)
    if label:
        fig.text(0.0, 0.99, label, fontsize=9, fontweight="bold", va="top", ha="left")


def panel_b(fig, spec, seg: dict, label: str = "b") -> None:
    ax = fig.add_subplot(spec)
    ax.axis("off")
    rows = seg["rows"]
    target = rows["target"]
    n = len(target)
    cw = 1.0  # one column per target key
    ax.set_xlim(-4.6, n * cw + 0.3)
    ax.set_ylim(-2.2, 3.2)
    ys = {"Target": 2.0, "Greedy": 1.0, "+ LM": 0.0}
    for name, y in ys.items():
        ax.text(-1.0, y, name, ha="right", va="center", fontsize=7, color=BLACK)
    corr = [i for i, c in enumerate(rows["corr"]) if c]
    if corr:
        ax.add_patch(Rectangle((min(corr) * cw - 0.5, -0.5), (max(corr) - min(corr) + 1) * cw, 3.0,
                               color=SHADE, lw=0, zorder=0))
        ax.text((min(corr) + max(corr)) / 2 * cw, 2.75, "correction", ha="center", va="bottom",
                fontsize=6, color=NEUTRAL)
    for i, ch in enumerate(target):
        ax.text(i * cw, ys["Target"], display(ch), ha="center", va="center", fontsize=7, family=MONO,
                color=GREY if ch == " " else BLACK)
    for name, key in (("Greedy", "greedy"), ("+ LM", "lm")):
        out = rows[key]
        for i, ch in enumerate(target):
            stt = out["status"][i]
            if stt == "ok":
                txt, colour = display(ch), (GREY if ch == " " else BLACK)
            elif stt == "sub":
                txt, colour = display(out["subs"][str(i)]), ACCENT_RED
            else:
                txt, colour = "·", ACCENT_RED  # a missing key
            ax.text(i * cw, ys[name], txt, ha="center", va="center", fontsize=7, family=MONO, color=colour,
                    fontweight="bold" if colour == ACCENT_RED else "normal")
        for pos, extra in out["ins"].items():  # extra keys typed by the model, drawn above the gap
            ax.text((int(pos) - 0.5) * cw, ys[name] + 0.32, display(extra), ha="center", va="center",
                    fontsize=5.5, family=MONO, color=ACCENT_RED)
    for i in rows["fixed"]:
        ax.text(i * cw, -0.62, "✓ fixed", ha="center", va="top", fontsize=6, color=BLACK, family=SYMBOL)
    if rows["broken"]:
        i = sum(rows["broken"]) / len(rows["broken"])
        ax.text(i * cw, -0.62, "✗ erased", ha="center", va="top", fontsize=6, color=ACCENT_RED, family=SYMBOL)
    ax.text(-4.6, -1.75, "red: errors against the target", ha="left", va="center", fontsize=6, color=NEUTRAL)
    if label:
        pos = ax.get_position()
        fig.text(pos.x0 - 0.01, 0.99, label, fontsize=9, fontweight="bold", va="top", ha="left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=REPO / "logs/analysis/fig1_segment.json")
    ap.add_argument("--out", type=Path, default=Path.home() / "ece147a/paper_assets/figures")
    ap.add_argument("--numbers", type=Path, default=Path.home() / "ece147a/paper_assets/numbers.json")
    args = ap.parse_args()
    numbers = json.loads(args.numbers.read_text())
    ctx = numbers["context"]
    tds = [ctx.get(f"tds_rf150_{w}s", []) for w in (1, 2, 4)]
    assert all(len(v) == 3 for v in tds), f"TDS receptive-field runs incomplete: {tds}"
    CER["tds"] = tuple(round(float(np.mean(v)), 1) for v in tds)
    # all lanes: default recipe, three seeds, greedy decoding
    views = numbers["views"]
    CER["tds_sym"] = tuple(round(float(np.mean(views[f"tds_sym_{w}s"]["test"])), 1) for w in (1, 2, 4))
    CER["bilstm"] = round(float(np.mean(views["bilstm_1.0_1.0"]["test"])), 1)
    seg = json.loads(args.data.read_text())
    args.out.mkdir(parents=True, exist_ok=True)

    # Variant A: panels a + b across the NeurIPS text width (5.5 in = 139.7 mm)
    fig = plt.figure(figsize=(5.5, 2.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.50)
    panel_a(fig, gs[0], seg)
    panel_b(fig, gs[1], seg)
    save_cns_figure(fig, str(args.out / "fig1_variant_A"))
    plt.close(fig)

    # Variant B: panel a only, same width
    fig = plt.figure(figsize=(5.5, 1.85))
    gs = fig.add_gridspec(1, 1)
    panel_a(fig, gs[0], seg, label="")
    save_cns_figure(fig, str(args.out / "fig1_variant_B"))
    plt.close(fig)
    print("wrote", args.out / "fig1_variant_A.pdf", args.out / "fig1_variant_B.pdf")


if __name__ == "__main__":
    main()
