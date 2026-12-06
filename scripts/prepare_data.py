"""
Prepare CottonWeedDet12 for YOLOv5 training (YOLOWeeds reproduction, Phase 1).

What it does:
  1. Reads the original VIA JSON annotations (the source the paper converted from).
  2. Builds the class list from the annotations (expects 12 classes).
  3. Resizes every image once so its longest side is 640 px (YOLOv5 does this anyway,
     so results are unchanged, but training loads much faster).
  4. Writes YOLO-format labels (class x_center y_center width height, normalised 0-1).
  5. Creates 5 random 65/20/15 splits (3670/1130/848 images), one per seed, for
     Monte Carlo cross-validation as in Dang et al. (2023).
  6. Cross-checks box counts against the official YOLO txt files.
  7. Saves 12 images with boxes drawn, for a visual sanity check.

Run from the project root with the venv active:
    python prepare_data.py
"""

import argparse
import json
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

N_VAL, N_TEST = 1130, 848  # paper: 65%-20%-15% -> 3670 / 1130 / 848 images
SEEDS = [0, 1, 2, 3, 4]    # one split per Monte Carlo replication


def class_name(region):
    """Return the class name stored in a VIA region's attributes."""
    attrs = region.get("region_attributes", {})
    if not attrs:
        return None
    value = next(iter(attrs.values()))
    if isinstance(value, dict):  # checkbox-style attribute: {"Waterhemp": true}
        value = next((k for k, v in value.items() if v), None)
    return str(value).strip() if value else None


def parse_via(json_path):
    """Return a list of (class_name, x, y, w, h) boxes in original pixel coordinates."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if "_via_img_metadata" in data:
        data = data["_via_img_metadata"]
    entries = [data] if "regions" in data else list(data.values())
    boxes = []
    for entry in entries:
        regions = entry.get("regions", [])
        if isinstance(regions, dict):
            # one box: the region object itself; several boxes (VIA 1.x): {"0": region, "1": region}
            regions = [regions] if "shape_attributes" in regions else list(regions.values())
        for region in regions:
            shape = region["shape_attributes"]
            if shape.get("name") != "rect":
                raise ValueError(f"{json_path}: non-rectangle shape {shape.get('name')}")
            boxes.append((class_name(region), shape["x"], shape["y"], shape["width"], shape["height"]))
    return boxes


def process_one(job):
    """Resize one image and write its YOLO label file. Runs in a worker process."""
    img_path, boxes, class_ids, out_img, out_lbl, max_side = job
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")  # apply phone rotation, as browsers/VIA do
        W, H = im.size
        arr = np.asarray(im)

    lines, out_of_bounds, dropped = [], 0, 0
    for name, x, y, w, h in boxes:
        if x + w > W * 1.02 or y + h > H * 1.02 or x < -0.02 * W or y < -0.02 * H:
            out_of_bounds += 1
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(W), x + w), min(float(H), y + h)
        if x2 - x1 < 1 or y2 - y1 < 1:
            dropped += 1
            continue
        lines.append(
            f"{class_ids[name]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
            f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
        )
    out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    r = max_side / max(W, H)
    if r < 1:  # same interpolation YOLOv5 uses when shrinking for evaluation
        arr = cv2.resize(arr, (round(W * r), round(H * r)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_img), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out_of_bounds, dropped, len(lines)


def draw_check(images, labels, names, out_dir, n=12, seed=0):
    """Draw boxes on a few resized images so we can confirm the labels line up."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for img_path in random.Random(seed).sample(images, min(n, len(images))):
        im = cv2.imread(str(img_path))
        h, w = im.shape[:2]
        for row in (labels / f"{img_path.stem}.txt").read_text().splitlines():
            c, xc, yc, bw, bh = row.split()
            xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
            p1 = (int(xc - bw / 2), int(yc - bh / 2))
            p2 = (int(xc + bw / 2), int(yc + bh / 2))
            cv2.rectangle(im, p1, p2, (0, 0, 255), 2)
            cv2.putText(im, names[int(c)], (p1[0], max(12, p1[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imwrite(str(out_dir / img_path.name), im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/CottonWeedDet12", help="extracted dataset folder")
    ap.add_argument("--out", default="data/cw12_640", help="output folder (images/ and labels/)")
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    src, out = Path(args.src).resolve(), Path(args.out).resolve()
    img_dir, json_dir, txt_dir = src / "weedImages", src / "annotation_VGG_json", src / "annotation_YOLO_txt"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    # 1. Parse all annotations and build the class list
    images = sorted(img_dir.glob("*.jpg"))
    print(f"Found {len(images)} images")
    all_boxes, counts = {}, Counter()
    for img in images:
        jp = json_dir / f"{img.stem}.json"
        if not jp.exists():
            raise FileNotFoundError(f"Missing annotation for {img.name}")
        boxes = parse_via(jp)
        if any(b[0] is None for b in boxes):
            raise ValueError(f"{jp.name}: a box has no class name. First JSON content:\n"
                             f"{jp.read_text()[:800]}")
        all_boxes[img] = boxes
        counts.update(b[0] for b in boxes)

    names = [n for n, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    print(f"\nClasses found ({len(names)}), by number of boxes:")
    for i, n in enumerate(names):
        print(f"  {i:2d}  {n:<22s} {counts[n]}")
    print(f"Total boxes: {sum(counts.values())}")
    if len(names) != 12:
        raise SystemExit("Expected 12 classes. Paste this output to Claude before continuing.")
    class_ids = {n: i for i, n in enumerate(names)}

    # 2. Resize images and write labels (in parallel)
    jobs = [(img, all_boxes[img], class_ids, out / "images" / img.name,
             out / "labels" / f"{img.stem}.txt", args.max_side) for img in images]
    print(f"\nResizing {len(jobs)} images with {args.workers} workers (a few minutes)...")
    oob = dropped = written = 0
    with Pool(args.workers) as pool:
        for k, (o, d, w) in enumerate(pool.imap_unordered(process_one, jobs, chunksize=8), 1):
            oob, dropped, written = oob + o, dropped + d, written + w
            if k % 500 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} done")
    print(f"Boxes written: {written} | outside image (clipped): {oob} | too small (dropped): {dropped}")

    # 3. Cross-check against the official YOLO txt files
    if txt_dir.exists():
        diff_files = diff_boxes = 0
        for img in images:
            t = txt_dir / f"{img.stem}.txt"
            official = len([l for l in t.read_text().splitlines() if l.strip()]) if t.exists() else 0
            if official != len(all_boxes[img]):
                diff_files += 1
                diff_boxes += official - len(all_boxes[img])
        print(f"Official YOLO txt vs JSON: {diff_files} files differ, {diff_boxes:+d} boxes in the txt files")

    # 4. Monte Carlo splits: 5 random 65/20/15 partitions
    split_dir = out.parent / "splits"
    split_dir.mkdir(exist_ok=True)
    resized = sorted((out / "images").glob("*.jpg"))
    names_yaml = "\n".join(f"  {i}: {n}" for i, n in enumerate(names))
    for seed in SEEDS:
        order = resized[:]
        random.Random(seed).shuffle(order)
        parts = {"test": order[:N_TEST], "val": order[N_TEST:N_TEST + N_VAL], "train": order[N_TEST + N_VAL:]}
        for part, files in parts.items():
            (split_dir / f"seed{seed}_{part}.txt").write_text(
                "\n".join(str(f) for f in files) + "\n", encoding="utf-8")
        yaml = (f"# CottonWeedDet12, Monte Carlo split seed {seed} "
                f"({len(parts['train'])}/{len(parts['val'])}/{len(parts['test'])})\n"
                f"train: {(split_dir / f'seed{seed}_train.txt').as_posix()}\n"
                f"val: {(split_dir / f'seed{seed}_val.txt').as_posix()}\n"
                f"test: {(split_dir / f'seed{seed}_test.txt').as_posix()}\n"
                f"names:\n{names_yaml}\n")
        (out.parent / f"cw12_seed{seed}.yaml").write_text(yaml, encoding="utf-8")
    print(f"\nSplits: {len(resized) - N_VAL - N_TEST} train / {N_VAL} val / {N_TEST} test, "
          f"seeds {SEEDS}")
    print(f"Dataset files: {out.parent / 'cw12_seed0.yaml'} ... cw12_seed{SEEDS[-1]}.yaml")

    # 5. Visual check
    check_dir = out.parent / "check"
    draw_check(resized, out / "labels", names, check_dir)
    print(f"Check images with boxes drawn: {check_dir}")


if __name__ == "__main__":  # required on Windows for multiprocessing
    main()
