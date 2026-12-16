"""UPPET v1.1 (COCO keypoints, PoseTrack18 topology) -> Ultralytics YOLO-pose dataset (symlinked images + txt labels).

    python make_dataset.py --uppet-root /path/to/uppet_dataset/data --out uppet_yolo

train = annotations/specialization/train_uppet_all.json (images without any person are skipped: in UPPET these are
mostly unannotated TPE frames); val = annotations/specialization/test_uppet_all.json (the public test split; using it
for checkpoint selection is allowed, using it for learning is not, Terms Sec. 1).
Label line: 0 cx cy w h (x y v)*17, normalised; v = 0 unlabelled, 1 occluded, 2 visible. Persons with a box but no
keypoints (UPPET v1.1) are kept as boxes with all keypoints unlabelled.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

NUM_KPTS = 17
# PoseTrack18 order: nose, head_bottom, head_top, then left/right pairs: ear, shoulder, elbow, wrist, hip, knee, ankle
FLIP_IDX = [0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def flat_name(file_name: str) -> str:
    """llvip/infrared/train/1.jpg -> llvip__infrared__train__1.jpg (one directory per split)."""
    return file_name.replace("/", "__")


def label_line(ann: dict[str, Any], width: int, height: int) -> str | None:
    """One YOLO-pose label line, or None for ignore entries (iscrowd or no box)."""
    if ann.get("iscrowd", 0) or not ann.get("bbox"):
        return None
    x, y, w, h = (float(v) for v in ann["bbox"])
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(width), x + w), min(float(height), y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    vals = [(x0 + x1) / 2 / width, (y0 + y1) / 2 / height, (x1 - x0) / width, (y1 - y0) / height]
    kps = ann.get("keypoints") or [0.0] * (3 * NUM_KPTS)
    for k in range(NUM_KPTS):
        kx, ky, kv = kps[3 * k : 3 * k + 3]
        if kv > 0:
            vals += [min(max(kx / width, 0.0), 1.0), min(max(ky / height, 0.0), 1.0), float(min(int(kv), 2))]
        else:
            vals += [0.0, 0.0, 0.0]
    return "0 " + " ".join(f"{v:.6f}" for v in vals)


def convert(gt: dict[str, Any], uppet_root: Path, out: Path, split: str, skip_empty: bool = False) -> dict[str, int]:
    """skip_empty drops images without any person: in UPPET these are mostly unannotated TPE keyframe gaps
    (persons present but not labelled), which would otherwise train the models to ignore people."""
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in gt["annotations"]:
        by_img[int(a["image_id"])].append(a)
    n_lines = n_images = 0
    for im in gt["images"]:
        lines = [ln for a in by_img[int(im["id"])] if (ln := label_line(a, im["width"], im["height"])) is not None]
        if skip_empty and not lines:
            continue
        name = flat_name(im["file_name"])
        link = out / "images" / split / name
        if not link.exists():
            link.symlink_to(uppet_root / im["file_name"])
        (out / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_lines += len(lines)
        n_images += 1
    return {"images": n_images, "persons": n_lines}


KPT_NAMES = [
    "nose", "head_bottom", "head_top", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
    "right_ankle",
]  # fmt: skip


def write_yaml(out: Path) -> None:
    """uppet.yaml (Ultralytics) and the identical data.yaml (the name rfdetr's YOLO reader looks for)."""
    names = "\n".join(f"    - {n}" for n in KPT_NAMES)  # list per class, as in Ultralytics coco-pose.yaml
    text = (
        f"path: {out}\ntrain: images/train\nval: images/val\nkpt_shape: [{NUM_KPTS}, 3]\n"
        f"flip_idx: {FLIP_IDX}\nnames:\n  0: person\nkpt_names:\n  0:\n{names}\n"
    )
    for name in ("uppet.yaml", "data.yaml"):
        (out / name).write_text(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--uppet-root", type=Path, required=True, help="the 'data' folder of uppet_dataset (v1.1)")
    p.add_argument("--val-ann", default="annotations/specialization/test_uppet_all.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    train = json.loads((a.uppet_root / "annotations/specialization/train_uppet_all.json").read_text())
    print("train", convert(train, a.uppet_root.resolve(), a.out, "train", skip_empty=True))
    print("val", convert(json.loads((a.uppet_root / a.val_ann).read_text()), a.uppet_root.resolve(), a.out, "val"))
    write_yaml(a.out.resolve())


if __name__ == "__main__":
    main()
