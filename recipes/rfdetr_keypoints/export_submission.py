"""Export a trained RF-DETR-Keypoint checkpoint to ONNX and assemble a Track 3 submission folder (the TensorRT engine
is built in load_model on the A10).

    pip install "rfdetr[onnx]"
    python export_submission.py --checkpoint runs/rfdetr_kp/checkpoint_best_ema.pth --out submission
    cd submission && zip -r ../submission.zip . && cd ..

The folder contains run.py (../submissions/singlestage_rfdetr_trt/run.py), config.json and model.onnx. The runner's
decoding was checked against rfdetr's own PostProcess (same persons, scores within 2e-6, keypoints within 0.003 px).
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parents[0] / "submissions" / "singlestage_rfdetr_trt" / "run.py"
CONFIG = {
    "onnx": "model.onnx",
    "precision": "fp16",
    "batch": 8,
    "resolution": 576,
    "num_select": 100,
    "trace_alpha": 0.2,
    "threads": 8,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("submission"))
    a = p.parse_args()
    from rfdetr import RFDETRKeypointPreview

    model = RFDETRKeypointPreview(pretrain_weights=str(a.checkpoint), device="cpu", num_classes=1)
    CONFIG["resolution"] = int(model.model_config.resolution)
    with tempfile.TemporaryDirectory() as tmp:
        onnx = model.export(output_dir=tmp, dynamic_batch=True, batch_size=1, opset_version=17, verbose=False)
        a.out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx, a.out / "model.onnx")
    shutil.copy2(RUNNER, a.out / "run.py")
    (a.out / "config.json").write_text(json.dumps(CONFIG, indent=1))
    print(f"submission folder: {a.out} ({sorted(f.name for f in a.out.iterdir())})")


if __name__ == "__main__":
    main()
