"""
Phase 1 summary for the YOLOWeeds reproduction.

For every trained run (runs/train/<model>_seed<k>/weights/best.pt) it:
  1. evaluates the model on that seed's held-out test set (848 images),
  2. saves per-run metrics, mean ± std across seeds, and a comparison with
     Dang et al. (2023), Table 2,
  3. saves per-class mAP@[0.5:0.95] (compare with the paper's Table 3),
  4. plots training curves of mAP@0.5 and mAP@[0.5:0.95] (compare with the paper's Fig. 5).

Run from the yolov5 folder with the venv active:
    python summarize_phase1.py
Outputs go to results/phase1
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml

# YOLOv5l was trained on Kaggle with Python 3.13, which stores paths in the checkpoint as
# "pathlib._local.PosixPath". Python 3.12 on Windows has no such module and cannot create
# PosixPath objects, so map those names to equivalents that load on any system.
import pathlib
import sys
import types

if "pathlib._local" not in sys.modules:
    _local = types.ModuleType("pathlib._local")
    _local.__dict__.update(vars(pathlib))
    _local.PosixPath, _local.WindowsPath = pathlib.PurePosixPath, pathlib.PureWindowsPath
    sys.modules["pathlib._local"] = _local

DATA = Path("../data")
OUT = Path("../results/phase1")
MODELS = {"n": "YOLOv5n", "s": "YOLOv5s", "m": "YOLOv5m", "l": "YOLOv5l"}
METRICS = ["Precision", "Recall", "mAP@0.5", "mAP@[0.5:0.95]"]

# Dang et al. (2023), Table 2: mean and std over 5 Monte Carlo replications, in %
PAPER = {
    "YOLOv5n": {"Precision": (91.98, 0.66), "Recall": (88.02, 1.06), "mAP@0.5": (93.14, 0.56), "mAP@[0.5:0.95]": (83.64, 0.72)},
    "YOLOv5s": {"Precision": (93.86, 0.59), "Recall": (89.22, 1.27), "mAP@0.5": (94.02, 0.48), "mAP@[0.5:0.95]": (86.60, 0.93)},
    "YOLOv5m": {"Precision": (94.78, 0.73), "Recall": (89.42, 0.93), "mAP@0.5": (93.68, 0.51), "mAP@[0.5:0.95]": (87.10, 0.73)},
    "YOLOv5l": {"Precision": (94.72, 1.53), "Recall": (89.50, 0.76), "mAP@0.5": (93.80, 0.67), "mAP@[0.5:0.95]": (87.70, 0.56)},
}


def find_runs():
    """Return [(model_key, seed, run_dir)] for every finished training run."""
    runs = []
    for key in MODELS:
        for run in sorted(Path("runs/train").glob(f"{key}_seed*")):
            if (run / "weights" / "best.pt").exists():
                runs.append((key, int(run.name.split("seed")[1]), run))
    return runs


def count_params(weights):
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    return sum(p.numel() for p in ckpt["model"].parameters())


def evaluate(runs):
    """Evaluate each run on its test split; return per-run and per-class tables."""
    import val  # YOLOv5's evaluation script (imported here so plotting works without it)

    rows, class_rows = [], []
    for key, seed, run in runs:
        data_yaml = DATA / f"cw12_seed{seed}.yaml"
        names = yaml.safe_load(data_yaml.read_text())["names"]
        print(f"\nEvaluating {MODELS[key]} seed {seed} on the test set...")
        try:
            results, maps, times = val.run(
                data=str(data_yaml), weights=str(run / "weights" / "best.pt"), batch_size=16, imgsz=640,
                task="test", workers=2, project="runs/val", name=f"{key}_seed{seed}_test", exist_ok=True,
            )
        except Exception as e:  # keep going so the other runs still produce tables
            print(f"WARNING: could not evaluate {run}: {e!r}")
            continue
        p, r, map50, map5095 = results[:4]
        rows.append({
            "Model": MODELS[key], "Seed": seed,
            "Precision": 100 * p, "Recall": 100 * r, "mAP@0.5": 100 * map50, "mAP@[0.5:0.95]": 100 * map5095,
            "Inference (ms/img)": times[1], "Params (M)": count_params(run / "weights" / "best.pt") / 1e6,
        })
        for cid, name in names.items():
            class_rows.append({"Model": MODELS[key], "Seed": seed, "Class": name, "mAP@[0.5:0.95]": 100 * maps[cid]})
    return pd.DataFrame(rows), pd.DataFrame(class_rows)


def summarize(per_run):
    """Mean ± std across seeds, side by side with the paper."""
    rows = []
    for model, g in per_run.groupby("Model", sort=False):
        row = {"Model": model, "Runs": len(g)}
        for m in METRICS:
            mean, std = g[m].mean(), g[m].std()  # std is NaN with a single run
            pm, ps = PAPER[model][m]
            row[f"{m} ours"] = f"{mean:.2f}" + (f" ± {std:.2f}" if len(g) > 1 else "")
            row[f"{m} paper"] = f"{pm:.2f} ± {ps:.2f}"
            row[f"{m} diff"] = round(mean - pm, 2)
        row["Inference (ms/img)"] = round(g["Inference (ms/img)"].mean(), 2)
        row["Params (M)"] = round(g["Params (M)"].mean(), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_curves(runs, out_file):
    """Training curves on the validation set, like Fig. 5 of the paper."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {"n": "tab:blue", "s": "tab:orange", "m": "tab:green", "l": "tab:red"}
    labelled = set()
    for key, seed, run in runs:
        df = pd.read_csv(run / "results.csv")
        df.columns = [c.strip() for c in df.columns]
        label = MODELS[key] if key not in labelled else None
        labelled.add(key)
        for ax, col in zip(axes, ["metrics/mAP50", "metrics/mAP50-95"]):
            ax.plot(df["epoch"] + 1, 100 * df[col], color=colors[key], lw=1.4, alpha=0.85, label=label)
    for ax, title in zip(axes, ["mAP@0.5 (%)", "mAP@[0.5:0.95] (%)"]):
        ax.set_xlabel("Training epoch")
        ax.set_ylabel(title)
        ax.set_xlim(0, 300)
        ax.set_ylim(60, 100)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle("Validation accuracy during training (CottonWeedDet12)")
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = find_runs()
    if not runs:
        raise SystemExit("No finished runs found in runs/train (expected e.g. n_seed0).")
    print("Runs found:", ", ".join(f"{MODELS[k]} seed {s}" for k, s, _ in runs))

    per_run, per_class = evaluate(runs)
    summary = summarize(per_run)
    class_table = per_class.groupby(["Class", "Model"], sort=False)["mAP@[0.5:0.95]"].mean().unstack().round(2)

    per_run.round(2).to_csv(OUT / "test_metrics_per_run.csv", index=False)
    summary.to_csv(OUT / "summary_vs_paper.csv", index=False)
    class_table.to_csv(OUT / "per_class_map50-95.csv")
    plot_curves(runs, OUT / "training_curves.png")

    pd.set_option("display.width", 200)
    print("\n=== Test-set results per run (%) ===")
    print(per_run.round(2).to_string(index=False))
    print("\n=== Ours vs paper (mean ± std over seeds) ===")
    print(summary[["Model", "Runs"] + [f"{m} {s}" for m in ["mAP@0.5", "mAP@[0.5:0.95]"] for s in ("ours", "paper", "diff")]].to_string(index=False))
    print(f"\nSaved tables and training_curves.png to {OUT.resolve()}")


if __name__ == "__main__":  # required on Windows (the evaluation uses worker processes)
    main()
