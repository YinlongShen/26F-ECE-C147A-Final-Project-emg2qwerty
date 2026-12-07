#!/usr/bin/env python3
"""Appendix tables and figure for the paper, built from logs/ like make_assets.py.

Writes OUT/tables/app_*.tex (bare tabulars; captions live in the paper's
appendix.tex), OUT/figures/app_curves.pdf (+ .png) and OUT/appendix_numbers.json
with every number the appendix text quotes. Run make_assets.py first: the
paired intervals, data-curve exponents and error analyses come from its
numbers.json.

Usage (lab machine, repo root):
    python scripts/paper/make_appendix.py --out ~/ece147a/paper_assets
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_assets as A  # noqa: E402  palette, run lists, readers
from analyze_errors import correction_mask  # noqa: E402  (scripts/ is on sys.path via make_assets)
from make_jobs import TRAIN_WINDOWS, TUNE_CONFIGS, e4_subsets, tune_source  # noqa: E402

REPO, LOGS = A.REPO, A.LOGS
ENC, SHORT, SEEDS = A.ENCODERS, A.SHORT, A.SEEDS
MISSING: list[str] = []


# ----------------------------------------------------------------------------- helpers
def res(run: str, tag: str = "") -> dict | None:
    p = LOGS / run / f"results{tag}.json"
    if p.exists():
        return json.loads(p.read_text())
    MISSING.append(f"{run}/results{tag}.json")
    return None


def cer(run: str, split: str = "test", tag: str = "") -> float | None:
    r = res(run, tag)
    if r is None:
        return None
    return r["valfull_metrics"][0]["valfull/CER"] if split == "val" else r["test_metrics"][0]["test/CER"]


def vals(run_list: list[str], split: str = "test", tag: str = "") -> list[float]:
    return [x for x in (cer(r, split, tag) for r in run_list) if x is not None]


def mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def f1(x: float | None, d: int = 1) -> str:
    return "--" if x is None else f"{x:.{d}f}"


def msd(xs: list[float], d: int = 1) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "--"
    if len(xs) == 1:
        return f"{xs[0]:.{d}f}"
    return f"{np.mean(xs):.{d}f}$\\pm${np.std(xs, ddof=1):.{d}f}"


def num(x: float, d: int = 1) -> str:
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s


def signed(x: float | None, d: int = 1) -> str:
    if x is None:
        return "--"
    s = num(x, d)
    return s if (s.startswith("-") or float(s) == 0) else "{+}" + s


def ci(c: dict | None) -> str:
    if not c:
        return "--"
    return f"${signed(c['diff'])}$ $[{num(c['ci95'][0])}, {num(c['ci95'][1])}]$"


def lm_json(d: Path) -> dict | None:
    p = d / "lm_decoding_main.json"
    if p.exists():
        return json.loads(p.read_text())
    MISSING.append(str(p.relative_to(REPO)))
    return None


def write(out: Path, name: str, lines: list[str]) -> None:
    (out / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n")


def edit_cer(pred_target: list[tuple[str, str]]) -> float:
    import Levenshtein
    err = sum(Levenshtein.distance(p, t) for p, t in pred_target)
    return 100 * err / sum(len(t) for _, t in pred_target)


# ----------------------------------------------------------------------------- A. data
def t_sessions(out: Path, nums: dict) -> None:
    from omegaconf import OmegaConf
    from emg2qwerty.data import EMGSessionData

    cfg = OmegaConf.load(REPO / "config/user/single_user.yaml")
    spectra = {s["session"]: s for s in json.loads((LOGS / "analysis/session_spectra.json").read_text())["sessions"]}
    entries = [("train", i, e.session) for i, e in enumerate(cfg.dataset.train)]
    entries += [("val", None, cfg.dataset.val[0].session), ("test", None, cfg.dataset.test[0].session)]
    rows = []
    for split, idx, name in entries:
        with EMGSessionData(REPO / "data" / f"{name}.hdf5") as sd:
            minutes, keys = float(sd.duration_mins), len(sd.ground_truth().text)
            # prompts with text: the Enter-terminated segments of the keystroke stream (len(sd.prompts)
            # also counts one prompt without text)
            prompts = sum(1 for q in sd.ground_truth().text.split(A.ENTER) if q)
        short = "-".join(name.split("-")[:4])
        s = spectra.get(short)
        db = 10 * 0.5 * (s["diff_from_train_mean"]["250-500"] + s["diff_from_train_mean"]["500-750"]) if s else None
        rows.append({"split": split, "idx": idx, "date": name[:10], "time": short.split("-")[3],
                     "minutes": minutes, "keys": keys, "prompts": prompts,
                     "windows": TRAIN_WINDOWS[idx] if idx is not None else None, "db": db})
    train = sorted((r for r in rows if r["split"] == "train"), key=lambda r: (r["date"], r["time"]))
    held = [r for r in rows if r["split"] != "train"]
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r"Split & Date & Index & Duration (min) & Windows & Keystrokes & Prompts & 250--750\,Hz (dB) \\",
             r"\midrule"]
    for r in train + held:
        lines.append(f"{r['split']} & {r['date']} & {r['idx'] if r['idx'] is not None else '--'} & "
                     f"{r['minutes']:.1f} & {r['windows'] if r['windows'] else '--'} & {r['keys']} & "
                     f"{r['prompts']} & {f1(r['db'], 2)} \\\\")
        if r is train[-1]:
            tot = {k: sum(x[k] for x in train) for k in ("minutes", "windows", "keys", "prompts")}
            days = len({x["date"] for x in train})
            lines += [r"\midrule",
                      f"train total & {days} days & 16 & {tot['minutes']:.1f} & {tot['windows']} & {tot['keys']} & "
                      f"{tot['prompts']} & -- \\\\", r"\midrule"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_sessions", lines)
    nums["sessions"] = {"train_minutes": round(sum(r["minutes"] for r in train), 1),
                        "train_keys": sum(r["keys"] for r in train),
                        "train_windows": sum(r["windows"] for r in train),
                        "val": {k: held[0][k] for k in ("date", "minutes", "keys", "prompts")},
                        "test": {k: held[1][k] for k in ("date", "minutes", "keys", "prompts")},
                        "days": sorted({r["date"] for r in rows}),
                        # typing speed against the 250-750 Hz power of the last column, 18 sessions
                        "keys_per_min": {f"{r['split']}{'' if r['idx'] is None else r['idx']}": round(r["keys"] / r["minutes"], 1)
                                         for r in rows},
                        "speed_power_r": round(float(np.corrcoef([r["keys"] / r["minutes"] for r in rows],
                                                                 [r["db"] for r in rows])[0, 1]), 3)}


def test_key_split(nums: dict) -> None:
    """Keys inside error-correction episodes vs ordinary typing on the test session."""
    out = json.loads((LOGS / "arch/tds/test_outputs/decodings.json").read_text())
    corr = norm = 0
    for o in out:
        m = correction_mask(o["target"])
        corr += sum(m)
        norm += len(m) - sum(m)
    nums["test_keys_split"] = {"correction": corr, "ordinary": norm}


# ----------------------------------------------------------------------------- B. models
ARCH_TEXT = {
    "tds": ("4 TDS blocks, 24 channels, kernel 32, valid convolutions", "1\\,s receptive field"),
    "bilstm": ("3 bidirectional LSTM layers, 256 units per direction", "input, both directions"),
    "bigru": ("3 bidirectional GRU layers, 288 units per direction", "input, both directions"),
    "tds_bilstm": ("2 length-preserving TDS blocks (kernel 31), then 2 BiLSTM layers of 256", "input, both directions"),
    "lstm_causal": ("3 unidirectional LSTM layers, 384 units", "input, past only"),
    "transformer": ("6 pre-LN layers, width 256, 4 heads, FFN 1024, sinusoidal positions", "input (self-attention)"),
    "conformer": ("4 layers, width 256, 4 heads, FFN 1024, depthwise conv kernel 31", "input (self-attention)"),
}
NARROW = {"tds": "TDS", "bilstm": "BiLSTM", "bigru": "BiGRU", "tds_bilstm": "TDS+BiL.", "lstm_causal": "Causal",
          "conformer": "Conf.", "transformer": "Transf."}


def t_encoders(out: Path, nums: dict) -> None:
    lines = [r"\begin{tabular}{@{}lp{6.4cm}rl@{}}", r"\toprule",
             r"Encoder & Layers & Params (M) & Each output sees \\", r"\midrule"]
    params = {}
    for a in ENC:
        r = res(A.runs(a, "default")[0])
        params[a] = r["num_params"] / 1e6 if r else None
        desc, ctx = ARCH_TEXT[a]
        lines.append(f"{SHORT[a]} & {desc} & {f1(params[a])} & {ctx} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_encoders", lines)
    nums["params_M"] = {a: round(v, 2) for a, v in params.items() if v}


def compute_budget(nums: dict) -> None:
    secs, n, by_queue = 0.0, 0, {}
    for p in LOGS.glob("*/*/results.json"):
        q = p.parent.parent.name
        if q.startswith(("smoke", "bench")) or q in ("core", "ensemble", "analysis"):
            continue
        by_queue[q] = by_queue.get(q, 0) + 1
        if q == "frontend_swap":  # re-evaluations of trained checkpoints, no training
            continue
        r = json.loads(p.read_text())
        secs += r.get("train_seconds") or 0.0
        n += 1
    nums["compute"] = {"training_runs": n, "train_gpu_hours": round(secs / 3600, 1), "runs_by_queue": by_queue}


# ----------------------------------------------------------------------------- C. grid and seeds
def cfg_label(hz: float, spec: bool, fs: int) -> str:
    return f"{'125' if hz == 125 else '62.5'} & {'on' if spec else 'off'} & {fs // 1000}"


def t_grid(out: Path, nums: dict) -> None:
    sel = json.loads((REPO / "jobs/e1_selection.json").read_text())
    grid = {}
    for a in ENC:
        for name, hz, spec, fs in TUNE_CONFIGS:
            src = REPO / tune_source(a, name) / "results.json"
            r = json.loads(src.read_text()) if src.exists() else None
            grid[(a, name)] = (r["valfull_metrics"][0]["valfull/CER"], r["test_metrics"][0]["test/CER"]) if r else (None, None)
    cols = "".join("r" for _ in ENC)
    lines = [rf"\begin{{tabular}}{{@{{}}lll{cols}@{{}}}}", r"\toprule",
             r"Hz & SA & kHz & " + " & ".join(NARROW[a] for a in ENC) + r" \\"]
    for k, title in ((0, "Whole-session validation CER (\\%); bold: selected"), (1, "Test CER (\\%)")):
        lines += [r"\midrule", rf"\multicolumn{{{3 + len(ENC)}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        for name, hz, spec, fs in TUNE_CONFIGS:
            cells = []
            for a in ENC:
                v = f1(grid[(a, name)][k])
                cells.append(rf"\textbf{{{v}}}" if (k == 0 and sel[a]["selected"] == name) else v)
            lines.append(cfg_label(hz, spec, fs) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_grid", lines)
    nums["selected"] = {a: sel[a]["selected"] for a in ENC}
    nums["selected_prespecified"] = {a: sel[a].get("selected_prespecified_grid") for a in ENC}


def t_seeds(out: Path, nums: dict) -> None:
    lines = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Default, greedy} & \multicolumn{3}{c}{Tuned, greedy} & \multicolumn{3}{c}{Tuned, beam + LM} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
             r"Encoder & 1501 & 2 & 3 & 1501 & 2 & 3 & 1501 & 2 & 3 \\", r"\midrule"]
    for a in ENC:
        tag = A.tag_of(a, "4s")
        d = [cer(r, "test", tag) for r in A.runs(a, "default")]
        t = [cer(r, "test", tag) for r in A.runs(a, "tuned")]
        lm = []
        for r in A.runs(a, "tuned"):
            j = lm_json(A.lm_dir(r, a, "4s"))
            lm.append(j["beam_lm"]["test_CER"] if j else None)
        lines.append(f"{SHORT[a]} & " + " & ".join(f1(x) for x in d + t + lm) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_seeds", lines)


# ----------------------------------------------------------------------------- D. context and sweeps
def t_context(out: Path, nums: dict) -> None:
    ci_all = nums["paired_ci"]
    W = (1, 2, 4, 8)
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Symmetric window per output frame & 1\,s & 2\,s & 4\,s & 8\,s \\", r"\midrule",
             r"\multicolumn{5}{@{}l}{\emph{Tuned recipe, three seeds (mean $\pm$ s.d.)}} \\"]
    for a in ("bilstm", "bigru", "tds_bilstm", "lstm_causal", "conformer", "transformer"):
        lines.append(f"{SHORT[a]} & " + " & ".join(msd(vals(A.runs(a, 'tuned'), 'test', f'_ctx{w}s')) for w in W) + r" \\")
    tds75 = {1: "e3_resolution/tds_hop16", 2: "supp_rf/tds_rf2s", 4: "supp_rf/tds_rf4s"}
    for title, bil, tds, key in (
            ("150 epochs, three seeds", lambda w: vals(A.runs("bilstm", "default"), "test", f"_ctx{w}s"),
             lambda w: vals(A.TDS_RF150[w]), "150ep"),
            ("75 epochs, seeds 1501 and 2",
             lambda w: vals([f"e3_resolution/bilstm_hop16_s{s}" for s in (1501, 2)], "test", f"_ctx{w}s"),
             lambda w: vals([f"{tds75[w]}_s{s}" for s in (1501, 2)]), "75ep")):
        lines += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{Default recipe, {title}}}}} \\",
                  r"BiLSTM, symmetric window & " + " & ".join(msd(bil(w)) for w in (1, 2, 4)) + r" & -- \\",
                  r"TDS, receptive field (0.9\,:\,0.1) & " + " & ".join(msd(tds(w)) for w in (1, 2, 4)) + r" & -- \\",
                  r"BiLSTM $-$ TDS [95\% CI] & " + " & ".join(
                      ci(ci_all.get(f"bilstm_ctx{w}s_vs_tds_rf{w}s_{key}")) for w in (1, 2, 4)) + r" & -- \\"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_context", lines)


def t_views(out: Path, nums: dict) -> None:
    """Default-recipe BiLSTMs decoded under a limited view (no retraining) against TDS trained for it."""
    ci_all, views = nums["paired_ci"], nums.get("views", {})

    def b(tag: str, split: str = "test") -> str:
        return msd(views.get(f"bilstm_{tag}", {}).get(split, []))

    def d(key: str) -> str:
        return ci(ci_all.get(key))

    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Past & Future & BiLSTM, val & BiLSTM, test & TDS, test & BiLSTM $-$ TDS [95\% CI] \\", r"\midrule",
             r"\multicolumn{6}{@{}l}{\emph{View of TDS with a 1, 2 and 4\,s receptive field (0.9 past : 0.1 future)}} \\"]
    for w, tag in A.VIEW_TDS.items():
        past, fut = tag.split("_")
        lines.append(f"{past}\\,s & {fut}\\,s & {b(tag, 'val')} & {b(tag)} & {msd(vals(A.TDS_RF150[w]))} & "
                     f"{d(f'bilstm_view{tag}_vs_tds_rf{w}s')} \\\\")
    if all(len(vals(v)) == len(v) for v in A.TDS_SYM.values()):
        lines += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{View of TDS with a centred 1 and 2\,s receptive field}} \\"]
        for w, tag in A.VIEW_SYM.items():
            past, fut = tag.split("_")
            lines.append(f"{float(past):g}\\,s & {float(fut):g}\\,s & {b(tag, 'val')} & {b(tag)} & {msd(vals(A.TDS_SYM[w]))} & "
                         f"{d(f'bilstm_view{tag}_vs_tds_sym{w}s')} \\\\")
    lines += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Lookahead sweep at 0.9\,s of past (last column: change from the row above)}} \\"]
    prev = None
    for fut, tag in A.VIEW_LOOKAHEAD.items():
        step = d(f"bilstm_view{tag}_vs_view{prev}") if prev else "--"
        lines.append(f"0.9\\,s & {fut:g}\\,s & {b(tag, 'val')} & {b(tag)} & -- & {step} \\\\")
        prev = tag
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_views", lines)


def t_prompts(out: Path, nums: dict) -> None:
    """Test CER by prompt type: random words vs sentence fragments."""
    pt = nums.get("prompt_types")
    if not pt:
        MISSING.append("prompt_types")
        return
    T = ("all", "words", "sentences")

    def row(label: str, key: str) -> str:
        c = pt["cer"].get(key)
        return f"{label} & " + " & ".join(f1(c[t]) if c else "--" for t in T) + r" \\"

    def drow(label: str, key: str) -> str:
        dd = pt["diff"].get(key)
        return f"{label} & " + " & ".join(ci(dd[t]) if dd else "--" for t in T) + r" \\"

    k = pt["keys"]
    total_p = sum(v["prompts"] for v in k.values())
    total_k = sum(v["keys"] for v in k.values())
    lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r" & All prompts & Random words & Sentences \\", r"\midrule",
             f"Prompts (keys) & {total_p} ({total_k}) & {k['words']['prompts']} ({k['words']['keys']}) & "
             f"{k['sentences']['prompts']} ({k['sentences']['keys']}) \\\\"]
    for title, c in (("Default recipe, greedy", "default_greedy"), ("Tuned recipe, greedy", "tuned_greedy"),
                     ("Tuned recipe, beam search with LM", "tuned_lm")):
        lines += [r"\midrule", rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{title}}}}} \\",
                  row("TDS", f"tds_{c}"), row("BiLSTM", f"bilstm_{c}"),
                  drow(r"BiLSTM $-$ TDS [95\% CI]", f"bilstm_vs_tds_{c}")]
    red = pt["lm_reduction_pct"]
    lines += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Errors removed by the LM (\%, tuned recipe)}} \\"]
    for a in ("tds", "bilstm"):
        r_ = red.get(f"{a}_tuned")
        lines.append(f"{SHORT[a]} & " + " & ".join(f"{r_[t]:.0f}" if r_ else "--" for t in T) + r" \\")
    lines += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Context, default recipe (change in CER, points)}} \\",
              drow(r"BiLSTM: lookahead 0.1 $\to$ 0.4\,s", "bilstm_view0.9_0.4_vs_view0.9_0.1"),
              drow(r"TDS: centred $-$ 0.9\,:\,0.1 field (1\,s)", "tds_sym1s_vs_tds_rf1s"),
              drow(r"BiLSTM $-$ TDS at 1 + 1\,s", "bilstm_view1.0_1.0_vs_tds_sym2s"),
              drow(r"BiLSTM $-$ TDS at 3.6 + 0.4\,s", "bilstm_view3.6_0.4_vs_tds_rf4s"),
              drow(r"BiLSTM: window 1 $\to$ 4\,s", "bilstm_window4s_vs_1s")]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_prompts", lines)


def sweep_cells(runs_fn, model: str) -> list[str]:
    tag = A.mtag(model)
    runs = runs_fn(model)
    if not runs:
        return ["--", "--"]
    return [msd(vals(runs, "val", tag)), msd(vals(runs, "test", tag))]


def t_sweeps(out: Path, nums: dict) -> None:
    e3 = lambda name: (lambda m: [f"e3_resolution/{m}_{name}_s{s}" for s in (1501, 2)])  # noqa: E731
    only_bilstm = lambda name: (lambda m: [f"e3_resolution/{m}_{name}_s1501"] if m == "bilstm" else [])  # noqa: E731
    rows = [("Frame rate, 2\\,kHz input, 75 epochs", None),
            ("31.25\\,Hz", e3("hop64")), ("62.5\\,Hz", e3("hop32")), ("125\\,Hz", e3("hop16")), ("250\\,Hz", e3("hop8")),
            ("Sampling rate, 125\\,Hz frames, 75 epochs", None),
            ("250\\,Hz", e3("fs250")), ("500\\,Hz", e3("fs500")), ("1\\,kHz", e3("fs1000")), ("2\\,kHz", e3("hop16")),
            ("Controls at 2\\,kHz, 75 epochs", None),
            ("bins up to 500\\,Hz only", e3("bins17")),
            ("low-pass 500\\,Hz$^\\dagger$", only_bilstm("lowpass1000")),
            ("low-pass 250\\,Hz$^\\dagger$", only_bilstm("lowpass500")),
            ("low-pass 125\\,Hz$^\\dagger$", only_bilstm("lowpass250")),
            ("Default recipe at 150 epochs, one change per row (three seeds)", None),
            ("default (125\\,Hz, 2\\,kHz)", lambda m: A.runs(m, "default")),
            ("62.5\\,Hz frames", lambda m: [f"supp_frame/{m}_hop32_s{s}" for s in SEEDS]),
            ("250\\,Hz frames$^\\ddagger$", lambda m: [f"supp_frame/bilstm_hop8_s{s}" for s in (1501, 2)] if m == "bilstm" else []),
            ("1\\,kHz input", lambda m: A.FS1K150 if m == "bilstm" else [])]
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{TDS} & \multicolumn{2}{c}{BiLSTM (4\,s chunks)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r"Condition & Val & Test & Val & Test \\"]
    for label, fn in rows:
        if fn is None:
            lines += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{label}}}}} \\"]
            continue
        lines.append(f"{label} & " + " & ".join(sweep_cells(fn, "tds") + sweep_cells(fn, "bilstm")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_sweeps", lines)


def t_ctc(out: Path, nums: dict) -> None:
    d = json.loads((LOGS / "analysis/ctc_feasibility.json").read_text())
    lines = [r"\begin{tabular}{@{}rrrrr@{}}", r"\toprule",
             r"Frame rate (Hz) & Output frames per window & Infeasible windows & Max.\ fill & 99th pct.\ fill \\",
             r"\midrule"]
    for hop in ("64", "32", "16", "8"):
        h = d["by_hop"].get(hop)
        if not h:
            continue
        t = h["trim"]
        lines.append(f"{h['frame_rate_hz']:g} & {t['typical_frames']} & {t['infeasible_windows']} & "
                     f"{100 * t['max_fill']:.1f}\\% & {100 * t['p99_fill']:.1f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_ctc", lines)
    nums["ctc"] = {"windows": d["windows"], "keys": d["keys"], "keys_per_window": d["keys_per_window"],
                   "adjacent_repeats": d["adjacent_repeats"]}


# ----------------------------------------------------------------------------- E. decoding
def t_decoding(out: Path, nums: dict) -> None:
    per_model = nums["correction_all_tuned"]["per_model"]
    lines = [r"\begin{tabular}{@{}lrrrlrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Test CER (\%)} & & \multicolumn{2}{c}{Ordinary} & \multicolumn{2}{c}{Correction} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
             r"Encoder & Greedy & Beam & + LM & $\alpha/\beta$ per seed & Greedy & + LM & Greedy & + LM \\", r"\midrule"]
    dec = {}
    for a in ENC:
        js = [lm_json(A.lm_dir(r, a, "4s")) for r in A.runs(a, "tuned")]
        js = [j for j in js if j]
        g = [j["greedy"]["test_CER"] for j in js]
        b = [j["beam_no_lm"]["test_CER"] for j in js]
        lm = [j["beam_lm"]["test_CER"] for j in js]
        wb = ", ".join(f"{j['beam_lm']['lm_weight']:g}/{j['beam_lm']['insertion_bonus']:g}" for j in js)
        pm = [m for m in per_model if m["arch"] == a]
        nrm = [mean([m["normal"][0] for m in pm]), mean([m["normal"][1] for m in pm])]
        cor = [mean([m["corr"][0] for m in pm]), mean([m["corr"][1] for m in pm])]
        dec[a] = {"greedy": g, "beam": b, "lm": lm, "ordinary": nrm, "correction": cor}
        lines.append(f"{SHORT[a]} & {msd(g)} & {msd(b)} & {msd(lm)} & {wb} & {f1(nrm[0], 0)} & {f1(nrm[1], 0)} & "
                     f"{f1(cor[0], 0)} & {f1(cor[1], 0)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_decoding", lines)
    # LM decoding of the default-recipe models (4 s chunks), quoted in the appendix text
    nums["default_lm_4s"] = {a: round(float(np.mean(v)), 2) for a in ENC
                             if (v := A.lm_values(a, "default", "4s", "beam_lm"))}
    nums["decoding_tuned_4s"] = {a: {k: ([round(x, 2) for x in v] if isinstance(v, list) else v) for k, v in d.items()}
                                 for a, d in dec.items()}


def t_ensembles(out: Path, nums: dict) -> None:
    frozen = json.loads((LOGS / "ensemble/FROZEN.json").read_text())
    names = {"conformer3": "Conformer, 3 seeds", "transformer3": "Transformer, 3 seeds",
             "transconf6": "Transformer + Conformer, 6 models"}
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Validation} & \multicolumn{2}{c}{Test} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Members & Averaging & Greedy & Beam + LM & Greedy & Beam + LM \\", r"\midrule"]
    ens = {}
    order = ["conformer3_logprob", "conformer3_prob", "transformer3_logprob", "transformer3_prob",
             "transconf6_logprob", "transconf6_prob"]
    found = {p.parent.name: p.parent for p in (LOGS / "ensemble").glob("*/ensemble.json")}
    for v in [found[n] for n in order if n in found] + [found[n] for n in sorted(found) if n not in order]:
        group, mode = v.name.rsplit("_", 1)
        j = lm_json(v) if (v / "lm_decoding_main.json").exists() else None
        if j:
            gv, gt = j["greedy"]["valfull_CER"], j["greedy"]["test_CER"]
            lv, lt = j["beam_lm"]["valfull_CER"], j["beam_lm"]["test_CER"]
        else:
            pv = json.loads((v / "valfull_outputs/decodings.json").read_text())
            pt = json.loads((v / "test_outputs/decodings.json").read_text())
            gv = edit_cer([(o["prediction"], o["target"]) for o in pv])
            gt = edit_cer([(o["prediction"], o["target"]) for o in pt])
            lv = lt = None
        ens[v.name] = [gv, lv, gt, lt]
        mark = r"$^\star$" if frozen["final_system"].endswith(v.name) else ""
        avg = "log-posteriors" if mode == "logprob" else "posteriors"
        lines.append(f"{names.get(group, group)}{mark} & {avg} & {f1(gv)} & {f1(lv)} & {f1(gt)} & {f1(lt)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_ensembles", lines)
    nums["ensembles"] = {k: [None if x is None else round(x, 2) for x in v] for k, v in ens.items()}
    nums["frozen"] = frozen


# ----------------------------------------------------------------------------- F. days, data, front end
def t_days(out: Path, nums: dict) -> None:
    ci_all = nums["paired_ci"]
    base = ["e4_data/bilstm_n16", "supp_days/bilstm_all16_s2"]
    bv, bt = mean(vals(base, "val", "_chunk4s")), mean(vals(base, "test", "_chunk4s"))
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Training sessions (BiLSTM, $\approx$9000 steps, two seeds) & Val & Test & $\Delta$ val & $\Delta$ test [95\% CI] \\",
             r"\midrule", f"all 16 & {f1(bv)} & {f1(bt)} & -- & -- \\\\"]
    labels = {"no_testday": "without the 2 from the test day (06-02)", "no_valday": "without the 2 from the val day (06-04)",
              "no_0603": "without 2 from 06-03", "no_0721": "without 2 from 07-21"}
    for key, lab in labels.items():
        runs = [f"supp_days/bilstm_{key}_s{s}" for s in (1501, 2)]
        v, t = mean(vals(runs, "val", "_chunk4s")), mean(vals(runs, "test", "_chunk4s"))
        dv = None if None in (v, bv) else v - bv
        lines.append(f"{lab} & {f1(v)} & {f1(t)} & ${signed(dv)}$ & {ci(ci_all.get(f'days_{key}_vs_all16_4s'))} \\\\")
    groups = {"july6": "6 from July (all July sessions)", "june6_notestday": "6 from June, with both val-day sessions",
              "june6_testday": "6 from June, with both test-day sessions", "mixed6": "6 mixed (June and July, one val-day)"}
    lines += [r"\midrule"]
    for g, lab in groups.items():
        runs = [f"e4_data/bilstm_{g}_s{s}" for s in (1501, 2)]
        lines.append(f"{lab} & {msd(vals(runs, 'val', '_chunk4s'))} & {msd(vals(runs, 'test', '_chunk4s'))} & -- & -- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_days", lines)


def t_data(out: Path, nums: dict) -> None:
    models = (("tds", "e4_data/tds"), ("bilstm", "e4_data/bilstm"), ("transformer62", "supp_data_tf/transformer62"),
              ("transformer", "e4_data/transformer"))
    lines = [r"\begin{tabular}{@{}rlrrrrr@{}}", r"\toprule",
             r"$n$ & Sessions & Minutes & TDS & BiLSTM & Transformer, 62.5\,Hz & Transformer, default \\", r"\midrule"]
    subsets = e4_subsets() + [(16, None, list(range(16)))]
    for k, r, subset in subsets:
        suffix = f"_n{k}_r{r}" if r is not None else f"_n{k}"
        cells = []
        minutes = None
        for m, prefix in models:
            run = prefix + suffix
            rr = res(run)
            if rr and minutes is None:
                minutes = rr.get("train_minutes")
            cells.append(f1(cer(run, "test", "_chunk4s" if m == "bilstm" else "")))
        sess = "all" if r is None else ",".join(map(str, subset))
        lines.append(f"{k} & {sess} & {f1(minutes)} & " + " & ".join(cells) + r" \\")
        if r == 2:
            lines.append(r"\addlinespace[2pt]")
    ex = nums["secondary"]["data_curves"]
    lines += [r"\midrule", "\\multicolumn{3}{@{}l}{Power-law exponent} & " +
              " & ".join(f1(ex.get(m, {}).get("exponent"), 2) for m, _ in models) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    write(out, "app_data", lines)


def t_frontend(out: Path, nums: dict) -> None:
    rows = [("TDS", "fixed STFT", [f"e3_resolution/tds_hop16_s{s}" for s in (1501, 2)], "tds"),
            ("TDS", "learned, STFT init.", [f"frontend/tds_learnfb_stft_s{s}" for s in (1501, 2)], "tds"),
            ("BiLSTM", "fixed STFT", [f"e3_resolution/bilstm_hop16_s{s}" for s in (1501, 2)], "bilstm"),
            ("BiLSTM", "learned, STFT init.", [f"frontend/bilstm_learnfb_stft_s{s}" for s in (1501, 2)], "bilstm"),
            ("BiLSTM", "learned, random init.", [f"frontend/bilstm_learnfb_random_s{s}" for s in (1501, 2)], "bilstm")]
    lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Encoder & Filterbank & Val & Test & Val, filters reset at test \\", r"\midrule"]
    for enc, fb, runs, m in rows:
        tag = A.mtag(m)
        swap = ""
        if "stft" in runs[0] and runs[0].startswith("frontend/"):
            sw = [x for x in (cer(r.replace("frontend/", "frontend_swap/"), "val") for r in runs) if x is not None]
            swap = msd(sw)
        lines.append(f"{enc} & {fb} & {msd(vals(runs, 'val', tag))} & {msd(vals(runs, 'test', tag))} & {swap or '--'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "app_frontend", lines)
    fr = json.loads((LOGS / "analysis/filter_responses.json").read_text())
    nums["filter_responses_keys"] = list(fr.keys())


# ----------------------------------------------------------------------------- G. training curves
def val_curve(run: str) -> list[tuple[int, float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    best: list[tuple[int, float]] = []
    for f in sorted(glob.glob(str(LOGS / run / "lightning_logs/version_*/events*"))):
        e = EventAccumulator(f, size_guidance={"scalars": 0})
        e.Reload()
        if "val/CER" in e.Tags()["scalars"]:
            s = [(x.step, x.value) for x in e.Scalars("val/CER")]
            if len(s) > len(best):
                best = s
    return best


def epochs_of(curve: list[tuple[int, float]]) -> np.ndarray:
    return np.arange(1, len(curve) + 1)


def f_curves(out: Path, nums: dict) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 2.1), gridspec_kw={"width_ratios": [1.25, 1]})
    final = {}
    for a in ENC:
        c = val_curve(A.runs(a, "default")[0])
        if not c:
            continue
        ax.plot(epochs_of(c), [v for _, v in c], color=A.COLORS[a], lw=1.0, label=SHORT[a])
        final[a] = round(min(v for _, v in c), 2)
    ax.set_ylim(5, 60)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation CER (%)")
    ax.set_title("(a) Default recipe, seed 1501", loc="left")
    ax.legend(ncol=2, loc="upper right", handlelength=1.4, columnspacing=0.8, frameon=True, framealpha=0.92,
              edgecolor="none")
    for recipe, ls in (("default", "-"), ("tuned", "--")):
        for r in A.runs("transformer", recipe):
            c = val_curve(r)
            if c:
                bx.plot(epochs_of(c), [v for _, v in c], color=A.COLORS["transformer"], lw=0.9, ls=ls,
                        alpha=0.9 if recipe == "tuned" else 0.6)
    bx.set_ylim(5, 60)
    bx.set_xlabel("Epoch")
    bx.set_title("(b) Transformer, three seeds", loc="left")
    bx.legend([Line2D([], [], color=A.COLORS["transformer"], ls="-"), Line2D([], [], color=A.COLORS["transformer"], ls="--")],
              ["default recipe", "tuned (62.5 Hz, no SpecAugment)"], loc="upper right")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "figures" / "app_curves.pdf")
    fig.savefig(out / "figures" / "app_curves.png", dpi=220)
    plt.close(fig)
    nums["best_windowed_val_cer_default_s1501"] = final


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path.home() / "ece147a/paper_assets")
    args = ap.parse_args()
    for sub in ("figures", "tables"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    nums: dict = json.loads((args.out / "numbers.json").read_text())  # from make_assets.py
    app: dict = {}
    nums_in = {"paired_ci": nums["paired_ci"], "secondary": nums["secondary"],
               "correction_all_tuned": nums["correction_all_tuned"], "views": nums.get("views", {}),
               "prompt_types": nums.get("prompt_types")}
    for fn in (t_sessions, test_key_split, compute_budget, t_encoders, t_grid, t_seeds, t_context, t_views, t_prompts,
               t_sweeps, t_ctc,
               t_decoding, t_ensembles, t_days, t_data, t_frontend, f_curves):
        ctx = {**nums_in, **app}
        if fn is test_key_split or fn is compute_budget:
            fn(ctx)
        else:
            fn(args.out, ctx)
        app.update({k: v for k, v in ctx.items() if k not in nums_in})
    app["missing"] = sorted(set(MISSING))
    (args.out / "appendix_numbers.json").write_text(json.dumps(app, indent=1, default=str))
    print(f"wrote appendix assets to {args.out}; {len(app['missing'])} missing files")
    for m in app["missing"]:
        print("  missing:", m)


if __name__ == "__main__":
    main()
