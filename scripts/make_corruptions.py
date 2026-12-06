"""
Phase 2: build the corruption benchmark and the robustness-training data.

Corruptions model what a camera on a moving weeding robot sees:
  motion_blur     horizontal smear from forward motion        (trained on)
  overexposure    harsh midday sun, highlights clipped        (trained on)
  low_resolution  camera mounted higher / cheaper sensor      (trained on)
  sensor_noise    grainy images in poor light                 (TEST ONLY - never trained on)

Outputs (all under data/):
  corrupt/test/<corruption>_s<1-3>/{images,labels}   corrupted copies of every test image (seeds 0-2)
  robust/cw12_seed<k>_<corruption>_s<n>.yaml          one test set per seed x corruption x severity
  corrupt/train_<variant>/{images,labels}            corrupted training copies (50% of images)
  robust/cw12_seed<k>_train_<variant>.yaml            robustness-training data sets
  corrupt/preview.jpg                                 one image under every corruption, for a visual check

Variants: all (blur + light + low-res), hold_blur, hold_light, hold_lowres (one corruption held out).
Boxes are unchanged by these corruptions, so label files are copied as they are.

Run from the project root with the venv active:
    python make_corruptions.py
"""

import argparse
import hashlib
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

SEEDS = [0, 1, 2]
SEVERITY = {  # value per severity level 1, 2, 3 (images are 640 px on the long side)
    "motion_blur": {1: 7, 2: 15, 3: 25},        # blur length in pixels
    "overexposure": {1: 1.25, 2: 1.5, 3: 1.8},  # brightness gain before clipping
    "low_resolution": {1: 0.5, 2: 0.33, 3: 0.2},  # downscale factor
    "sensor_noise": {1: 8, 2: 16, 3: 28},       # Gaussian noise std on the 0-255 scale
}
TRAINED = ["motion_blur", "overexposure", "low_resolution"]
VARIANTS = {
    "all": TRAINED,
    "hold_blur": ["overexposure", "low_resolution"],
    "hold_light": ["motion_blur", "low_resolution"],
    "hold_lowres": ["motion_blur", "overexposure"],
}
REPLACE_FRACTION = 0.5  # share of training images swapped for a corrupted copy


def rng_for(*parts):
    """Deterministic random generator from strings, so every run makes identical data."""
    h = int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)
    return np.random.default_rng(h)


def corrupt(img, kind, value, rng):
    """Apply one corruption with a given strength to a BGR uint8 image."""
    if kind == "motion_blur":
        k = max(3, int(round(value)) | 1)  # odd kernel length
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k  # horizontal: the robot drives forward
        return cv2.filter2D(img, -1, kernel)
    if kind == "overexposure":
        return np.clip(img.astype(np.float32) * value, 0, 255).astype(np.uint8)
    if kind == "low_resolution":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, int(w * value)), max(1, int(h * value))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "sensor_noise":
        noise = rng.normal(0, value, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    raise ValueError(kind)


def read_split(split_dir, seed, part):
    return [l.strip().replace("\\", "/").split("/")[-1]
            for l in (split_dir / f"seed{seed}_{part}.txt").read_text().splitlines() if l.strip()]


def write_pair(img, name, src_labels, dst):
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    shutil.copyfile(src_labels / f"{Path(name).stem}.txt", dst / "labels" / f"{Path(name).stem}.txt")


def write_yaml(path, train, val, test, names):
    path.write_text(
        f"train: {train.as_posix()}\nval: {val.as_posix()}\ntest: {test.as_posix()}\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    data = Path(args.data).resolve()
    imgs, lbls, splits = data / "cw12_640" / "images", data / "cw12_640" / "labels", data / "splits"
    out, robust = data / "corrupt", data / "robust"
    robust.mkdir(parents=True, exist_ok=True)
    names = [l.split(":", 1)[1].strip() for l in (data / "cw12_seed0.yaml").read_text().splitlines()
             if l.startswith("  ") and ":" in l]
    assert len(names) == 12, "Could not read the 12 class names from data/cw12_seed0.yaml"

    # 1. Corrupted test sets: every test image of seeds 0-2, every corruption, 3 severities
    test_union = sorted({n for s in SEEDS for n in read_split(splits, s, "test")})
    print(f"Test benchmark: {len(test_union)} unique test images x {len(SEVERITY)} corruptions x 3 severities")
    for kind, levels in SEVERITY.items():
        for sev, value in levels.items():
            dst = out / "test" / f"{kind}_s{sev}"
            for name in test_union:
                if (dst / "images" / name).exists():
                    continue
                img = cv2.imread(str(imgs / name))
                write_pair(corrupt(img, kind, value, rng_for("test", kind, sev, name)), name, lbls, dst)
            for s in SEEDS:
                lst = data / "splits_robust" / f"seed{s}_test_{kind}_s{sev}.txt"
                lst.parent.mkdir(exist_ok=True)
                lst.write_text("\n".join(str(dst / "images" / n) for n in read_split(splits, s, "test")) + "\n")
                write_yaml(robust / f"cw12_seed{s}_{kind}_s{sev}.yaml", splits / f"seed{s}_train.txt",
                           splits / f"seed{s}_val.txt", lst, names)
            print(f"  {kind} severity {sev}: done")

    # 2. Robustness-training data: half of the training images replaced by a corrupted copy
    train_union = sorted({n for s in SEEDS for n in read_split(splits, s, "train")})
    for variant, kinds in VARIANTS.items():
        dst = out / f"train_{variant}"
        chosen = {}
        for name in train_union:
            r = rng_for("train", variant, name)
            if r.random() < REPLACE_FRACTION:
                kind = kinds[int(r.integers(len(kinds)))]
                lo, hi = SEVERITY[kind][1], SEVERITY[kind][3]
                value = r.uniform(min(lo, hi), max(lo, hi))  # any strength between levels 1 and 3
                chosen[name] = True
                if not (dst / "images" / name).exists():
                    img = cv2.imread(str(imgs / name))
                    write_pair(corrupt(img, kind, value, r), name, lbls, dst)
        for s in SEEDS:
            train = [str((dst if n in chosen else imgs.parent) / "images" / n) for n in read_split(splits, s, "train")]
            lst = data / "splits_robust" / f"seed{s}_train_{variant}.txt"
            lst.write_text("\n".join(train) + "\n")
            write_yaml(robust / f"cw12_seed{s}_train_{variant}.yaml", lst,
                       splits / f"seed{s}_val.txt", splits / f"seed{s}_test.txt", names)
        print(f"Training variant '{variant}' ({' + '.join(kinds)}): {len(chosen)} corrupted copies")

    # 3. Preview: a 1:1 crop around a weed, so blur, noise and resolution loss are visible
    sample_name = test_union[0]
    box = (lbls / f"{Path(sample_name).stem}.txt").read_text().split()
    sample = cv2.imread(str(imgs / sample_name))
    H, W = sample.shape[:2]
    cx, cy, size = int(float(box[1]) * W), int(float(box[2]) * H), 220
    x0, y0 = min(max(0, cx - size // 2), W - size), min(max(0, cy - size // 2), H - size)
    crop = lambda im: im[y0:y0 + size, x0:x0 + size].copy()
    short = {"motion_blur": "blur", "overexposure": "light", "low_resolution": "low-res", "sensor_noise": "noise"}
    rows = []
    for kind in SEVERITY:
        tiles = [crop(sample)] + [crop(cv2.imread(str(out / "test" / f"{kind}_s{s}" / "images" / sample_name)))
                                  for s in (1, 2, 3)]
        for i, t in enumerate(tiles):
            label = "clean" if i == 0 else f"{short[kind]} s{i}"
            cv2.rectangle(t, (0, 0), (len(label) * 9 + 8, 20), (0, 0, 0), -1)
            cv2.putText(t, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(out / "preview.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\nPreview saved to {out / 'preview.jpg'} - check that the corruptions look realistic.")


if __name__ == "__main__":
    main()
