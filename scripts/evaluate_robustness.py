"""
Phase 2: test every trained model on the clean test set and on all 12 corrupted test sets.

Finds runs in runs/train named <model>_seed<k>, optionally with a tag, for example:
  n_seed0, s_seed1, l_seed0                  YOLOv5 (original code), clean training
  yolo11s_seed2, yolov8s_seed0               Ultralytics models, clean training
  s_seed0_rob_all, yolo11s_seed1_rob_hold_blur   robustness-trained versions (later)

Writes to ../results/phase2/:
  robustness_raw.csv       one row per run x test set (resumable: finished rows are skipped)
  robustness_summary.csv   clean mAP, mPC (mean under corruption), rPC (mPC / clean), per corruption
  robustness_curves.png    mAP@[0.5:0.95] against severity, one panel per corruption

Metrics follow Michaelis et al. (2019): mPC averages mAP over corruptions and severities;
rPC = mPC / clean mAP. Sensor noise is reported separately because no model is trained on it.

Evaluations run in the main process (workers=0) and free memory after each one, so long sessions
do not run Windows out of memory. If it stops, run it again: finished evaluations are skipped.

Run from the yolov5 folder with the venv active, and no training running:
    python evaluate_robustness.py
"""

import csv
import pathlib
import re
import sys
import types
from pathlib import Path

# Checkpoints trained on Kaggle (Python 3.13) reference pathlib._local; make them loadable here.
if "pathlib._local" not in sys.modules:
    _local = types.ModuleType("pathlib._local")
    _local.__dict__.update(vars(pathlib))
    _local.PosixPath, _local.WindowsPath = pathlib.PurePosixPath, pathlib.PureWindowsPath
    sys.modules["pathlib._local"] = _local

DATA = Path("../data")
OUT = Path("../results/phase2")
TRAINED = ["motion_blur", "overexposure", "low_resolution"]
UNSEEN = ["sensor_noise"]
CORRUPTIONS = TRAINED + UNSEEN
YOLOV5_SIZES = {"n", "s", "m", "l", "x"}
RUN_RE = re.compile(r"^(?P<model>[a-z0-9]+)_seed(?P<seed>\d)(?:_(?P<tag>.+))?$")
FIELDS = ["run", "model", "tag", "seed", "test_set", "corruption", "severity",
          "precision", "recall", "map50", "map50_95"]


def find_runs(root=Path("runs/train")):
    runs = []
    for d in sorted(root.iterdir()):
        m = RUN_RE.match(d.name)
        if m and (d / "weights" / "best.pt").exists():
            runs.append({"run": d.name, "dir": d, "model": m["model"], "seed": int(m["seed"]),
                         "tag": m["tag"] or "clean"})
    return runs


def test_sets(seed):
    yield "clean", "none", 0, DATA / f"cw12_seed{seed}.yaml"
    for c in CORRUPTIONS:
        for s in (1, 2, 3):
            yield f"{c}_s{s}", c, s, DATA / "robust" / f"cw12_seed{seed}_{c}_s{s}.yaml"


def evaluate(run, yaml):
    """Return precision, recall, mAP@0.5, mAP@[0.5:0.95] in %, using each model's own code base."""
    weights = run["dir"] / "weights" / "best.pt"
    if run["model"] in YOLOV5_SIZES:
        import val  # YOLOv5's val.py (this script lives in the yolov5 folder)
        r, _, _ = val.run(data=str(yaml), weights=str(weights), batch_size=16, imgsz=640, conf_thres=0.001,
                          iou_thres=0.6, task="test", workers=0, plots=False, project="runs/val_robust",
                          name="tmp", exist_ok=True, verbose=False)
        p, rc, m50, m = r[:4]
    else:
        from ultralytics import YOLO
        res = YOLO(str(weights)).val(data=str(yaml), split="test", imgsz=640, batch=16, conf=0.001, iou=0.6,
                                     device=0, workers=0, plots=False, verbose=False,
                                     project="runs/val_robust", name="tmp", exist_ok=True)
        p, rc, m50, m = res.box.mp, res.box.mr, res.box.map50, res.box.map
    return [round(100 * float(v), 2) for v in (p, rc, m50, m)]


def summarize(rows):
    """Per run: clean, mPC over trained and unseen corruptions, rPC; then mean +- std over seeds."""
    import pandas as pd
    df = pd.DataFrame(rows)
    df["map50_95"] = df["map50_95"].astype(float)
    df["seed"] = df["seed"].astype(int)
    df["severity"] = df["severity"].astype(int)  # rows read back from the CSV are text
    per_run = []
    for run, g in df.groupby("run"):
        clean = g[g.corruption == "none"]["map50_95"]
        if clean.empty:
            continue
        clean = float(clean.iloc[0])
        row = {"model": g.model.iloc[0], "tag": g.tag.iloc[0], "seed": g.seed.iloc[0], "clean": clean}
        trained = g[g.corruption.isin(TRAINED)]["map50_95"]
        unseen = g[g.corruption.isin(UNSEEN)]["map50_95"]
        row["mPC_trained_types"] = trained.mean()
        row["rPC_trained_types"] = 100 * trained.mean() / clean
        row["mPC_unseen_noise"] = unseen.mean()
        row["rPC_unseen_noise"] = 100 * unseen.mean() / clean
        for c in CORRUPTIONS:
            row[c] = g[g.corruption == c]["map50_95"].mean()
        per_run.append(row)
    pr = pd.DataFrame(per_run)
    cols = [c for c in pr.columns if c not in ("model", "tag", "seed")]
    agg = pr.groupby(["model", "tag"])[cols].agg(["mean", "std"]).round(2)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.insert(0, "seeds", pr.groupby(["model", "tag"]).size())
    return agg.reset_index()


def plot(rows, out_file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.DataFrame(rows)
    df["map50_95"] = df["map50_95"].astype(float)
    df["severity"] = df["severity"].astype(int)  # rows read back from the CSV are text
    df["label"] = df.apply(lambda r: f"{('YOLOv5' + r.model) if r.model in YOLOV5_SIZES else r.model.upper()}"
                           + ("" if r.tag == "clean" else f" ({r.tag})"), axis=1)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    clean = df[df.corruption == "none"].groupby("label")["map50_95"].mean()
    for ax, c in zip(axes, CORRUPTIONS):
        sub = df[df.corruption == c].groupby(["label", "severity"])["map50_95"].mean().unstack()
        for label in sub.index:
            ys = [clean.get(label, float("nan"))] + [sub.loc[label].get(sv, float("nan")) for sv in (1, 2, 3)]
            ax.plot([0, 1, 2, 3], ys, marker="o", lw=1.6, label=label)
        ax.set_title(c.replace("_", " ") + (" (never trained on)" if c in UNSEEN else ""))
        ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
        ax.set_xlabel("severity")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test mAP@[0.5:0.95] (%)")
    axes[-1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "robustness_raw.csv"
    done = set()
    rows = []
    if raw.exists():
        with open(raw, newline="") as f:
            rows = list(csv.DictReader(f))
        done = {(r["run"], r["test_set"]) for r in rows}
    runs = find_runs()
    print("Runs found:", ", ".join(r["run"] for r in runs))
    todo = [(r, t) for r in runs for t in test_sets(r["seed"]) if (r["run"], t[0]) not in done]
    print(f"{len(todo)} evaluations to run ({len(done)} already done)")

    new_file = not raw.exists()
    with open(raw, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        failures = 0
        for i, (run, (name, corruption, severity, yaml)) in enumerate(todo, 1):
            if not yaml.exists():
                print(f"  missing {yaml} - run make_corruptions.py first"); continue
            try:
                p, r, m50, m = evaluate(run, yaml)
            except Exception as e:  # keep going so one bad run cannot stop the rest
                import traceback
                traceback.print_exc()
                print(f"  WARNING: {run['run']} on {name} failed: {e!r}")
                failures += 1
                if failures >= 3:
                    print("\nStopping after 3 failures in a row - restart the laptop and run this script again;"
                          " finished evaluations are kept.")
                    break
                continue
            finally:
                import gc
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            failures = 0
            row = {"run": run["run"], "model": run["model"], "tag": run["tag"], "seed": run["seed"],
                   "test_set": name, "corruption": corruption, "severity": severity,
                   "precision": p, "recall": r, "map50": m50, "map50_95": m}
            w.writerow(row); f.flush(); rows.append(row)
            print(f"[{i}/{len(todo)}] {run['run']:<22} {name:<18} mAP@[.5:.95] {m:6.2f}")

    summary = summarize(rows)
    summary.to_csv(OUT / "robustness_summary.csv", index=False)
    plot(rows, OUT / "robustness_curves.png")
    show = ["model", "tag", "seeds", "clean_mean", "mPC_trained_types_mean", "rPC_trained_types_mean",
            "mPC_unseen_noise_mean", "rPC_unseen_noise_mean"]
    import pandas as pd
    pd.set_option("display.width", 200)
    print("\n" + summary[show].to_string(index=False))
    print(f"\nSaved robustness_raw.csv, robustness_summary.csv and robustness_curves.png to {OUT.resolve()}")


if __name__ == "__main__":  # required on Windows (evaluation uses worker processes)
    main()
