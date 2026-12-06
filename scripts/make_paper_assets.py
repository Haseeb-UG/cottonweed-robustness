"""
Build every table and figure of the Phase 2 paper from the evaluation results.

Inputs (paths given on the command line):
  --raw     robustness_raw.csv from evaluate_robustness.py (one row per run x test set)
  --phase1  test_metrics_per_run.csv from summarize_phase1.py (precision/recall/mAP@0.5 per run)
Outputs, in this folder:
  tables/*.tex   LaTeX table bodies included by paper.tex
  figs/*.pdf     vector figures
  numbers.tex    \newcommand macros for every number quoted in the text
Rerun after new runs are evaluated (e.g. robust YOLO11s) and recompile the paper.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TRAINED = ["motion_blur", "overexposure", "low_resolution"]
UNSEEN = "sensor_noise"
CORR_LABEL = {"motion_blur": "Motion blur", "overexposure": "Overexposure",
              "low_resolution": "Low resolution", "sensor_noise": "Sensor noise (unseen)"}
NAME = {"n": "YOLOv5n", "s": "YOLOv5s", "m": "YOLOv5m", "l": "YOLOv5l", "yolo11s": "YOLO11s"}
PARAMS_M = {"n": 1.78, "s": 7.05, "m": 20.92, "l": 46.20, "yolo11s": 9.43}
ORDER = ["n", "s", "m", "l", "yolo11s"]
# Reference categorical palette (light mode), fixed order: one hue per model
HUE = {"n": "#257de0", "s": "#f47230", "m": "#00b894", "l": "#f2a600", "yolo11s": "#ee7fac"}
GREY, BLUE, INK, INK2, GRID = "#9a9a9a", "#257de0", "#191919", "#666666", "#e5e5e5"
PAPER = {  # Dang et al. (2023), Table 2: test mAP (%) over 5 Monte Carlo splits
    "n": (93.14, 0.56, 83.64, 0.72), "s": (94.02, 0.48, 86.60, 0.93),
    "m": (93.68, 0.51, 87.10, 0.73), "l": (93.80, 0.67, 87.70, 0.56)}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 3.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def pm(mean, std, nd=2):
    return f"{mean:.{nd}f}" if np.isnan(std) else f"{mean:.{nd}f} $\\pm$ {std:.{nd}f}"


def load(raw_path):
    df = pd.read_csv(raw_path)
    df["map50_95"] = df["map50_95"].astype(float)
    df["map50"] = df["map50"].astype(float)
    df["severity"] = df["severity"].astype(int)
    df["seed"] = df["seed"].astype(int)
    return df


def per_run(df):
    """One row per training run: clean mAP, mPC/rPC over trained types, unseen noise, per corruption."""
    rows = []
    for run, g in df.groupby("run"):
        clean = g[g.corruption == "none"]
        if clean.empty:
            continue
        c = float(clean.map50_95.iloc[0])
        tr = g[g.corruption.isin(TRAINED)].map50_95
        no = g[g.corruption == UNSEEN].map50_95
        r = {"run": run, "model": g.model.iloc[0], "tag": g.tag.iloc[0], "seed": g.seed.iloc[0],
             "clean": c, "clean50": float(clean.map50.iloc[0]), "mpc": tr.mean(), "rpc": 100 * tr.mean() / c,
             "noise": no.mean(), "rpc_noise": 100 * no.mean() / c}
        for k in TRAINED + [UNSEEN]:
            r[k] = g[g.corruption == k].map50_95.mean()
            r[k + "_s3"] = g[(g.corruption == k) & (g.severity == 3)].map50_95.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def agg(pr):
    cols = [c for c in pr.columns if c not in ("run", "model", "tag", "seed")]
    a = pr.groupby(["model", "tag"])[cols].agg(["mean", "std"])
    a.columns = [f"{x}_{y}" for x, y in a.columns]
    a["seeds"] = pr.groupby(["model", "tag"]).size()
    return a


def table_phase1(df, phase1, out):
    """Phase 1 reproduction summary: ours vs. the base paper (clean test set)."""
    p1 = pd.read_csv(phase1)
    key = {"YOLOv5n": "n", "YOLOv5s": "s", "YOLOv5m": "m", "YOLOv5l": "l"}
    p1["model"] = p1["Model"].map(key)
    lines = []
    for m in ["n", "s", "m", "l"]:
        g = p1[p1.model == m]
        n = len(g)
        a50, s50 = g["mAP@0.5"].mean(), g["mAP@0.5"].std() if n > 1 else np.nan
        a, s = g["mAP@[0.5:0.95]"].mean(), g["mAP@[0.5:0.95]"].std() if n > 1 else np.nan
        P = PAPER[m]
        lines.append(f"{NAME[m]} & {n} & {pm(a50, s50)} & {P[0]:.2f} $\\pm$ {P[1]:.2f} & "
                     f"{pm(a, s)} & {P[2]:.2f} $\\pm$ {P[3]:.2f} \\\\")
    y = df[(df.model == "yolo11s") & (df.tag == "clean") & (df.corruption == "none")]
    lines.append(f"YOLO11s & {len(y)} & {pm(y.map50.mean(), y.map50.std())} & -- & "
                 f"{pm(y.map50_95.mean(), y.map50_95.std())} & -- \\\\")
    (out / "phase1.tex").write_text("\n".join(lines) + "\n")


def table_main(a, out):
    """Main result: standard vs. robustness training."""
    lines = []
    for m in ORDER:
        for tag, label in (("clean", "standard"), ("rob_all", "robust (ours)")):
            if (m, tag) not in a.index:
                continue
            r = a.loc[(m, tag)]
            bold = tag == "rob_all"
            f = (lambda s: f"\\textbf{{{s}}}") if bold else (lambda s: s)
            lines.append(
                f"{NAME[m] if tag == 'clean' or (m, 'clean') not in a.index else ''} & {label} & {int(r.seeds)} & "
                f"{pm(r.clean_mean, r.clean_std)} & {f(pm(r.mpc_mean, r.mpc_std))} & {f(f'{r.rpc_mean:.1f}')} & "
                f"{pm(r.noise_mean, r.noise_std)} & {r.rpc_noise_mean:.1f} \\\\")
        lines.append("\\addlinespace[2pt]")
    (out / "main.tex").write_text("\n".join(lines[:-1]) + "\n")


def table_sev3(a, out):
    """Per-corruption mAP at the hardest severity."""
    lines = []
    for m in ORDER:
        for tag, label in (("clean", "std."), ("rob_all", "robust")):
            if (m, tag) not in a.index:
                continue
            r = a.loc[(m, tag)]
            cells = [f"{r[k + '_s3_mean']:.1f}" for k in TRAINED + [UNSEEN]]
            if tag == "rob_all":
                cells = [f"\\textbf{{{c}}}" for c in cells]
            lines.append(f"{NAME[m]} & {label} & " + " & ".join(cells) + " \\\\")
    (out / "sev3.tex").write_text("\n".join(lines) + "\n")


def table_holdout(df, out):
    """Hold-one-out ablation, YOLOv5s seed 0, severity 3 (and clean)."""
    g = df[(df.model == "s") & (df.seed == 0)]
    tags = [("clean", "Standard training"), ("rob_all", "All three"), ("rob_hold_blur", "Without blur"),
            ("rob_hold_light", "Without overexposure"), ("rob_hold_lowres", "Without low resolution")]
    held = {"rob_hold_blur": "motion_blur", "rob_hold_light": "overexposure", "rob_hold_lowres": "low_resolution"}
    lines = []
    for tag, label in tags:
        h = g[g.tag == tag]
        if h.empty:
            continue
        clean = h[h.corruption == "none"].map50_95.iloc[0]
        cells = [f"{clean:.1f}"]
        for k in TRAINED + [UNSEEN]:
            v = h[(h.corruption == k) & (h.severity == 3)].map50_95.iloc[0]
            cells.append(f"\\underline{{{v:.1f}}}" if held.get(tag) == k else f"{v:.1f}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    (out / "holdout.tex").write_text("\n".join(lines) + "\n")


def table_pr(df, out):
    """Precision and recall on clean images, averaged over the training corruptions, and at blur severity 3."""
    lines = []
    for m in ORDER:
        for tag, label in (("clean", "std."), ("rob_all", "robust")):
            g = df[(df.model == m) & (df.tag == tag)]
            if g.empty:
                continue
            c = g[g.corruption == "none"]
            t = g[g.corruption.isin(TRAINED)]
            b = g[(g.corruption == "motion_blur") & (g.severity == 3)]
            cells = [c.precision.astype(float).mean(), c.recall.astype(float).mean(),
                     t.precision.astype(float).mean(), t.recall.astype(float).mean(),
                     b.precision.astype(float).mean(), b.recall.astype(float).mean()]
            cells = [f"{v:.1f}" for v in cells]
            if tag == "rob_all":
                cells = [f"\\textbf{{{v}}}" if i in (3, 5) else v for i, v in enumerate(cells)]
            lines.append(f"{NAME[m]} & {label} & " + " & ".join(cells) + " \\\\")
    (out / "pr.tex").write_text("\n".join(lines) + "\n")


def fig_standard(df, out):
    """Fig. 2: mAP vs severity for standard-trained models, one panel per corruption."""
    std = df[df.tag == "clean"]
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.95), sharey=True)
    for ax, k in zip(axes, TRAINED + [UNSEEN]):
        for m in ORDER:
            g = std[std.model == m]
            if g.empty:
                continue
            clean = g[g.corruption == "none"].map50_95.mean()
            ys = [clean] + [g[(g.corruption == k) & (g.severity == s)].map50_95.mean() for s in (1, 2, 3)]
            ax.plot([0, 1, 2, 3], ys, color=HUE[m], marker="o", label=NAME[m])
        ax.set_title(CORR_LABEL[k], color=INK)
        ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
        ax.set_xlabel("Severity")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Test mAP@[.5:.95] (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.10))
    fig.savefig(out / "standard_curves.pdf")
    plt.close(fig)


def fig_robust(df, out):
    """Fig. 3: standard (dashed, open) vs. robust (solid, filled) for YOLOv5n/s/m (+YOLO11s if present)."""
    models = [m for m in ["n", "s", "m", "yolo11s"] if not df[(df.model == m) & (df.tag == "rob_all")].empty]
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.0), sharey=True)
    for ax, k in zip(axes, TRAINED + [UNSEEN]):
        for m in models:
            for tag, ls, mfc in (("clean", "--", "white"), ("rob_all", "-", HUE[m])):
                g = df[(df.model == m) & (df.tag == tag)]
                clean = g[g.corruption == "none"].map50_95.mean()
                ys = [clean] + [g[(g.corruption == k) & (g.severity == s)].map50_95.mean() for s in (1, 2, 3)]
                ax.plot([0, 1, 2, 3], ys, color=HUE[m], ls=ls, marker="o", mfc=mfc, mew=1.0,
                        label=f"{NAME[m]} {'robust' if tag == 'rob_all' else 'standard'}")
        ax.set_title(CORR_LABEL[k], color=INK)
        ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
        ax.set_xlabel("Severity")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Test mAP@[.5:.95] (%)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=HUE[m], marker="o", label=NAME[m]) for m in models]
    handles += [Line2D([], [], color=INK2, ls="--", marker="o", mfc="white", label="standard training"),
                Line2D([], [], color=INK2, ls="-", marker="o", label="robustness training (ours)")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.10))
    fig.savefig(out / "robust_curves.pdf")
    plt.close(fig)


def fig_size(a, out):
    """Fig. 4: mPC against model size; standard (grey) and robust (blue), arrows join each pair."""
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    off_std = {"n": (6, -3), "s": (6, -3), "m": (6, -3), "l": (-2, 6), "yolo11s": (6, 2)}
    for m in ORDER:
        if (m, "clean") not in a.index:
            continue
        x = PARAMS_M[m]
        y0 = a.loc[(m, "clean")].mpc_mean
        ax.scatter([x], [y0], s=28, facecolor="white", edgecolor=GREY, linewidth=1.2, zorder=3)
        dx, dy = off_std[m]
        ax.annotate(NAME[m], (x, y0), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK2,
                    ha="right" if dx < 0 else "left")
        if (m, "rob_all") in a.index:
            y1 = a.loc[(m, "rob_all")].mpc_mean
            ax.annotate("", xy=(x, y1 - 0.9), xytext=(x, y0 + 0.9),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.8, shrinkA=0, shrinkB=0))
            ax.scatter([x], [y1], s=30, facecolor=BLUE, edgecolor="white", linewidth=1.0, zorder=4)
            rdx, rdy = {"s": (-6, -3), "yolo11s": (0, 5)}.get(m, (6, -3))
            ax.annotate(NAME[m], (x, y1), xytext=(rdx, rdy), textcoords="offset points", fontsize=7, color=INK,
                        ha="right" if rdx < 0 else ("center" if rdx == 0 else "left"))
    ax.scatter([], [], s=28, facecolor="white", edgecolor=GREY, linewidth=1.2, label="standard training")
    ax.scatter([], [], s=30, facecolor=BLUE, edgecolor="white", label="robustness training (ours)")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    ax.set_xlim(1.4, 80)
    ax.set_ylim(58, 89)
    ax.set_xlabel("Parameters (millions, log scale)")
    ax.set_ylabel("mPC: mean mAP@[.5:.95] under\ncorruption (%)")
    fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.07))
    fig.savefig(out / "size_vs_mpc.pdf")
    plt.close(fig)


def numbers(df, pr, a, out):
    """LaTeX macros for every number quoted in the text, so text and tables cannot disagree."""
    N = {}
    def put(name, v, nd=1):
        N[name] = f"{v:.{nd}f}"
    for m, tag in a.index:
        key = {"n": "N", "s": "S", "m": "M", "l": "L", "yolo11s": "Y"}[m] + ("Rob" if tag == "rob_all" else "Std" if tag == "clean" else None or "")
        if tag not in ("clean", "rob_all"):
            continue
        r = a.loc[(m, tag)]
        put(f"clean{key}", r.clean_mean, 2); put(f"mpc{key}", r.mpc_mean, 1); put(f"rpc{key}", r.rpc_mean, 1)
        put(f"noise{key}", r.noise_mean, 1)
        for k, abbr in zip(TRAINED + [UNSEEN], ["Blur", "Light", "Res", "Noise"]):
            put(f"sthree{abbr}{key}", r[k + "_s3_mean"], 1)
    # paired per-seed gains for models trained both ways
    for m in ["n", "s", "m", "yolo11s"]:
        s = pr[(pr.model == m) & (pr.tag == "clean")].set_index("seed")
        r = pr[(pr.model == m) & (pr.tag == "rob_all")].set_index("seed")
        both = s.index.intersection(r.index)
        if len(both) == 0:
            continue
        key = {"n": "N", "s": "S", "m": "M", "yolo11s": "Y"}[m]
        d = r.loc[both] [["clean", "mpc", "noise"]] - s.loc[both][["clean", "mpc", "noise"]]
        put(f"gainMpc{key}", d.mpc.mean()); put(f"gainMpcSd{key}", d.mpc.std() if len(d) > 1 else 0, 2)
        put(f"dClean{key}", d.clean.mean(), 2); put(f"dCleanSd{key}", d.clean.std() if len(d) > 1 else 0, 2)
        put(f"gainNoise{key}", d.noise.mean())
    std_rpc = [a.loc[(m, "clean")].rpc_mean for m in ORDER if (m, "clean") in a.index]
    rob_rpc = [a.loc[(m, "rob_all")].rpc_mean for m in ORDER if (m, "rob_all") in a.index]
    put("rpcStdMin", min(std_rpc)); put("rpcStdMax", max(std_rpc))
    put("rpcRobMin", min(rob_rpc)); put("rpcRobMax", max(rob_rpc))
    put("dropStdMin", 100 - max(std_rpc), 0); put("dropStdMax", 100 - min(std_rpc), 0)
    gains = [float(N[f"gainMpc{k}"]) for k in ["N", "S", "M", "Y"] if f"gainMpc{k}" in N]
    put("gainMin", min(gains)); put("gainMax", max(gains))
    nrob = sorted({k for k in ["N", "S", "M", "Y"] if f"gainMpc{k}" in N})
    N["robModels"] = "YOLOv5n, YOLOv5s, YOLOv5m" + (" and YOLO11s" if "Y" in nrob else "")
    N["nRobRuns"] = str(len(pr[pr.tag == "rob_all"]))
    N["nEval"] = f"{len(df):,}"
    N["nRuns"] = str(df.run.nunique())
    body = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(N.items()))
    (out / "numbers.tex").write_text(body)
    return N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--phase1", required=True)
    args = ap.parse_args()
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "figs").mkdir(exist_ok=True)
    df = load(args.raw)
    pr = per_run(df)
    a = agg(pr)
    table_phase1(df, args.phase1, HERE / "tables")
    table_main(a, HERE / "tables")
    table_sev3(a, HERE / "tables")
    table_holdout(df, HERE / "tables")
    table_pr(df, HERE / "tables")
    fig_standard(df, HERE / "figs")
    fig_robust(df, HERE / "figs")
    fig_size(a, HERE / "figs")
    N = numbers(df, pr, a, HERE)
    pd.set_option("display.width", 220)
    print(a[["seeds", "clean_mean", "mpc_mean", "rpc_mean", "noise_mean"]].round(2).to_string())
    print({k: v for k, v in N.items() if k.startswith(("gain", "dClean"))})


if __name__ == "__main__":
    main()
