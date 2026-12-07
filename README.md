# CottonWeed-Robustness

**How robust are YOLO weed detectors to robot-camera conditions?**
A corruption benchmark and targeted augmentation for [CottonWeedDet12](https://zenodo.org/records/7535814).

Haseeb Ullah and Ahmed Fawzan. Machine Learning (AI-3002) semester project, FAST-NUCES Islamabad, 2026.
Paper: [`paper/YOLOWeeds_Phase2_Paper.pdf`](paper/YOLOWeeds_Phase2_Paper.pdf)

This repository contains:
- a reproduction of the YOLOv5 results of the YOLOWeeds benchmark (Dang et al., 2023)
- a benchmark of four corruptions that a camera on a field robot is likely to face
- a training scheme that makes the detectors robust to those corruptions

## Main result

Mean of three random 65/20/15 splits. Values are test mAP@[.5:.95] (%). mPC is the mean over the three training corruptions at severities 1–3, and rPC = mPC / clean.

| Model | Training | Clean | mPC | rPC |
|---|---|---|---|---|
| YOLOv5n | standard | 83.58 | 62.08 | 74.3 |
| YOLOv5n | robust | 82.29 | 77.73 | 94.5 |
| YOLOv5s | standard | 86.17 | 62.56 | 72.6 |
| YOLOv5s | robust | 85.76 | 82.27 | 95.9 |
| YOLOv5m | standard | 87.85 | 65.16 | 74.2 |
| YOLOv5m | robust | 86.63 | 83.21 | 96.0 |
| YOLOv5l | standard (1 split) | 89.40 | 71.70 | 80.2 |
| YOLO11s | standard | 87.79 | 71.04 | 80.9 |
| YOLO11s | robust | 87.98 | 84.13 | 95.6 |

Every number in the paper can be traced back to [`results/phase2/robustness_raw.csv`](results/phase2/robustness_raw.csv), which has one row for each model, split and test set.

## The benchmark

| Corruption | Parameter | Sev. 1 | Sev. 2 | Sev. 3 | Used in training |
|---|---|---|---|---|---|
| Motion blur | horizontal kernel length (px) | 7 | 15 | 25 | yes |
| Overexposure | brightness gain, then clipped | 1.25 | 1.5 | 1.8 | yes |
| Low resolution | downscale factor (area), bilinear upscale | 0.5 | 0.33 | 0.2 | yes |
| Sensor noise | Gaussian std (0–255) | 8 | 16 | 28 | **no, test only** |

![Corruption examples](results/phase2/corruption_examples.jpg)

The corruptions use fixed random seeds, so running `make_corruptions.py` rebuilds exactly the same test sets. The corrupted images are not stored here.

**Robust training:** each training image is replaced, with probability 0.5, by a corrupted copy. The corruption is drawn at random from the three training corruptions, and its strength is drawn uniformly between severity 1 and severity 3. The training set keeps the same size.

## Repository layout

```
scripts/
  prepare_data.py          resize to 640 px, YOLO labels, 65/20/15 splits (seeds 0-2)
  make_corruptions.py      builds the corrupted test sets and the robust-training sets
  evaluate_robustness.py   tests every run on the clean and 12 corrupted test sets
  summarize_phase1.py      Phase 1 reproduction tables and curves
  plots.py                 training-curve plots
  make_paper_assets.py     builds the paper's tables and figures from the results CSVs
training/
  laptop/*.bat             Windows training scripts (single GPU)
  kaggle/*.ipynb           Kaggle notebooks (2x T4) for YOLOv5l and YOLO11s
results/
  data_splits/             exact image lists of every split
  phase1/                  reproduction results
  phase2/                  robustness results (raw and summary)
paper/                     paper PDF, LaTeX tables and figures
```

## Reproducing

Tested with Python 3.12, PyTorch 2.x with CUDA, YOLOv5 v7.0 (commit `cb2f17fd`) and Ultralytics (YOLO11).

**1. Set up the project folder**
```
mkdir weeds && cd weeds
git clone https://github.com/ultralytics/yolov5
cd yolov5 && git checkout cb2f17fd && cd ..
python -m venv venv            # then activate it
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # choose your CUDA build
pip install -r requirements.txt
```
Copy `scripts/prepare_data.py` and `scripts/make_corruptions.py` into `weeds/`. Copy `evaluate_robustness.py` and `summarize_phase1.py` into `weeds/yolov5/`.

**2. Get the dataset.** Download CottonWeedDet12 from [Zenodo](https://zenodo.org/records/7535814) and extract it to `weeds/data/CottonWeedDet12`.

**3. Prepare the splits and corruptions**
```
python prepare_data.py
python make_corruptions.py
```

**4. Train.** The standard models use the original YOLOv5 settings: 640 px, batch 16, up to 300 epochs, SGD with lr 0.01 and a cosine schedule. For example, from `weeds/yolov5`:
```
python train.py --data ../data/cw12_seed0.yaml --weights yolov5s.pt --img 640 --batch 16 --epochs 300 --cos-lr --seed 0 --name s_seed0
python train.py --data ../data/robust/cw12_seed0_train_all.yaml --weights yolov5s.pt --img 640 --batch 16 --epochs 300 --cos-lr --seed 0 --name s_seed0_rob_all
```
The `.bat` files in `training/laptop` run every model and split. They resume automatically after out-of-memory crashes on Windows. Place them in `weeds/` before running.

**5. Evaluate**, from `weeds/yolov5`:
```
python evaluate_robustness.py
```
This writes `results/phase2/robustness_raw.csv`, the summary CSV and the curves. It can be resumed: evaluations that already finished are skipped.

## Citation

If you use this benchmark, please also cite the dataset and the original benchmark:

> F. Dang, D. Chen, Y. Lu, and Z. Li, "YOLOWeeds: A novel benchmark of YOLO object detectors for multi-class weed detection in cotton production systems," *Computers and Electronics in Agriculture*, vol. 205, 107655, 2023.

CottonWeedDet12 is distributed by its authors on Zenodo under its own license. This repository does not redistribute the images.

## License

The code is released under the MIT License (see `LICENSE`).
