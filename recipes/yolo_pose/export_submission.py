"""Export a trained YOLO-pose checkpoint to ONNX and assemble a Track 3 submission folder (TensorRT engine is built in
load_model on the A10; nothing GPU-specific is shipped).

    python export_submission.py --checkpoint runs/yolo26m_pose/weights/best.pt --out submission
    cd submission && zip -r ../submission.zip . && cd ..

The folder contains run.py (the TensorRT single-stage runner from ../../submissions/singlestage_trt), config.json and
model.onnx.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parents[0] / "submissions" / "singlestage_trt" / "run.py"
CONFIG = {"onnx": "model.onnx", "precision": "fp16", "batch": 16, "imgsz": 640, "conf": 0.01, "iou": 0.7, "threads": 8}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("submission"))
    a = p.parse_args()
    from ultralytics import YOLO

    onnx = YOLO(str(a.checkpoint)).export(
        format="onnx", imgsz=CONFIG["imgsz"], opset=17, dynamic=True, simplify=True, device="cpu"
    )
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx, a.out / "model.onnx")
    shutil.copy2(RUNNER, a.out / "run.py")
    (a.out / "config.json").write_text(json.dumps(CONFIG, indent=1))
    print(f"submission folder: {a.out} ({sorted(f.name for f in a.out.iterdir())})")


if __name__ == "__main__":
    main()
