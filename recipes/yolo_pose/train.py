"""Train YOLO26m-pose on UPPET for Track 3, initialised ONLY from ImageNet-1k classification weights.

    python ../allowed_weights.py yolo26m-cls.pt --out weights
    python train.py --data uppet_yolo/uppet.yaml --weights weights/yolo26m-cls.pt --out runs/yolo26m_pose

The network is built from the architecture file (yolo26m-pose.yaml, random weights); only the tensors that match the
verified classification checkpoint (the backbone) are copied in. The neck, the box head and the keypoint head are
trained from scratch on UPPET. Allowed by the Terms (Sec. 2): yolo26m.pt (COCO detection) and yolo26m-pose.pt (COCO
keypoints) are NOT, and this script never loads them.

Ultralytics' AMP self-check downloads a COCO detection model (yolo26n.pt) to compare outputs; it is switched off here
so that no forbidden checkpoint is ever fetched. Mixed precision itself stays on.
Reference run (60 epochs, batch 32, one L40): development score 0.805 with the challenge scorer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from allowed_weights import verified_path  # noqa: E402

ARCH = "yolo26m-pose.yaml"
SETTINGS: dict[str, Any] = dict(epochs=60, imgsz=640, batch=32, workers=8, seed=0, fliplr=0.5, plots=False)


def disable_amp_download() -> None:
    """Replace the AMP self-check (it downloads yolo26n.pt, a COCO detector) by 'AMP works'."""
    import ultralytics.engine.trainer as trainer

    trainer.check_amp = lambda *args, **kwargs: True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="uppet.yaml written by make_dataset.py")
    p.add_argument("--weights", type=Path, required=True, help="the verified yolo26m-cls.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    a = p.parse_args()
    from ultralytics import YOLO

    init = verified_path(a.weights)
    disable_amp_download()
    model = YOLO(ARCH).load(str(init))  # copies the matching backbone tensors; heads stay random
    model.train(
        data=str(a.data),
        project=str(a.out.parent.resolve()),
        name=a.out.name,
        exist_ok=True,
        device=a.device,
        **{**SETTINGS, "epochs": a.epochs},
    )


if __name__ == "__main__":
    main()
