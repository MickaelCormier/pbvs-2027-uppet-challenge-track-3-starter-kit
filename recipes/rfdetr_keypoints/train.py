"""Train RF-DETR-KeypointPreview on UPPET for Track 3, initialised ONLY from the official DINOv2-small encoder.

    python make_start.py weights/rfdetr_dinov2-small_p12_start.pth
    python train.py --data uppet_yolo --start weights/rfdetr_dinov2-small_p12_start.pth --out runs/rfdetr_kp

--data is the folder written by ../yolo_pose/make_dataset.py (YOLO format; rfdetr reads data.yaml).
The start file must come from make_start.py (DINOv2 encoder, everything else randomly initialised): this script
refuses any other checkpoint, in particular rfdetr's default COCO weights (forbidden in all tracks).
num_classes=1 is set explicitly: otherwise rfdetr may add a second class and pad the keypoint schema to [17, 0], so
the person class gets no keypoints and the keypoint loss stays at zero.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

# challenge ranking sigmas (Evaluation page), PoseTrack18 order: head_bottom / head_top use the shoulder value
SIGMAS = [
    .026, .079, .079, .035, .035, .079, .079, .072, .072, .062, .062, .107, .107, .087, .087, .089, .089,
]  # fmt: skip
SETTINGS: dict[str, Any] = dict(epochs=30, batch_size=8, grad_accum_steps=2, amp_dtype="fp16", num_workers=8)
SOURCE_PREFIX = "facebook/dinov2-small@"


def check_start(path: Path) -> Path:
    """Accept only a start file written by make_start.py from the official DINOv2-small."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not (
        isinstance(ckpt, dict) and ckpt.get("uppet27_start") and str(ckpt.get("source", "")).startswith(SOURCE_PREFIX)
    ):
        raise SystemExit(f"{path}: not a DINOv2-only start file from make_start.py (refusing other checkpoints)")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    a = p.parse_args()
    from rfdetr import RFDETRKeypointPreview

    start = check_start(a.start)
    model = RFDETRKeypointPreview(pretrain_weights=str(start), device=f"cuda:{a.device}", num_classes=1)
    model.train(
        dataset_dir=str(a.data),
        dataset_file="yolo",
        output_dir=str(a.out),
        keypoint_oks_sigmas=SIGMAS,
        **{**SETTINGS, "epochs": a.epochs},
    )


if __name__ == "__main__":
    main()
