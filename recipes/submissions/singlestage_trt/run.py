"""UPPET 2027 Track 3 single-stage baseline submission: YOLO-pose (ONNX) -> TensorRT engine built in load_model.

Zip layout (root):
    run.py
    config.json     {"onnx": "model.onnx", "precision": "fp16", "batch": 16, "imgsz": 640,
                     "conf": 0.01, "iou": 0.7, "threads": 8}
    model.onnx      Ultralytics pose export (dynamic=True): input (N, 3, H, W) RGB 0-1,
                    output (N, 5 + 3K, anchors): box cx, cy, w, h (input pixels), person score, K x (x, y, visibility)

The environment variable UPPET_PRECISION overrides config.json (organizer time-budget calibration only).
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
NUM_KEYPOINTS = 17
MAX_PERSONS = 100
PAD_VALUE = 114

_state: dict[str, Any] = {}


# --- geometry (numpy only, unit-tested) -----------------------------------------------------------------------
def letterbox_params(width: int, height: int, size: int) -> tuple[float, float, float]:
    """Scale and (left, top) padding that fit an image into a size x size square, centred."""
    r = min(size / width, size / height)
    return r, (size - round(width * r)) / 2, (size - round(height * r)) / 2


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, tuple[float, float, float]]:
    """BGR image -> (3, size, size) uint8 RGB, plus (r, pad_x, pad_y)."""
    import cv2

    h, w = image.shape[:2]
    r, px, py = letterbox_params(w, h, size)
    nw, nh = round(w * r), round(h * r)
    out = np.full((size, size, 3), PAD_VALUE, np.uint8)
    left, top = int(round(px - 0.1)), int(round(py - 0.1))
    out[top : top + nh, left : left + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(out[:, :, ::-1].transpose(2, 0, 1)), (r, float(left), float(top))


def to_image_coords(xy: np.ndarray, params: tuple[float, float, float]) -> np.ndarray:
    """Letterboxed input pixels -> original image pixels (last axis x, y)."""
    r, px, py = params
    return (xy - np.array([px, py], np.float32)) / r


# --- TensorRT ----------------------------------------------------------------------------------------------------
def _config() -> dict:
    cfg = json.loads((HERE / "config.json").read_text())
    cfg["precision"] = os.environ.get("UPPET_PRECISION", cfg.get("precision", "fp16"))
    return cfg


def build_engine(onnx_path: Path, precision: str, batch: int, size: int):
    import tensorrt as trt

    if precision not in ("fp16", "fp32"):
        raise ValueError("this baseline builds fp16 / fp32 engines")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError(
            "ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    profile = builder.create_optimization_profile()
    name = network.get_input(0).name
    profile.set_shape(name, (1, 3, size, size), (batch, 3, size, size), (batch, 3, size, size))
    config.add_optimization_profile(profile)
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    t = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    t_build = time.time() - t
    t = time.time()
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    mib = serialized.nbytes / 2**20
    print(f"[run.py] engine build {t_build:.0f}s, deserialise {time.time() - t:.1f}s, {mib:.0f} MiB", flush=True)
    return engine, engine.create_execution_context(), name, network.get_output(0).name


def load_model() -> None:
    import torch

    cfg = _config()
    engine, ctx, inp, out = build_engine(HERE / cfg["onnx"], cfg["precision"], int(cfg["batch"]), int(cfg["imgsz"]))
    _state.update(
        engine=engine,
        ctx=ctx,
        inp=inp,
        out=out,
        cfg=cfg,
        pool=ThreadPoolExecutor(int(cfg.get("threads", 8))),
    )
    size = int(cfg["imgsz"])
    _infer(torch.full((int(cfg["batch"]), 3, size, size), PAD_VALUE, dtype=torch.uint8))  # warm-up, synthetic


def _infer(images):  # noqa: ANN001
    """uint8 (N, 3, S, S) CPU tensor -> raw output (N, 5 + 3K, anchors) on the GPU."""
    import torch

    ctx, b = _state["ctx"], int(_state["cfg"]["batch"])
    outs = []
    for i in range(0, len(images), b):
        x = (images[i : i + b].cuda(non_blocking=True).float() / 255.0).contiguous()
        ctx.set_input_shape(_state["inp"], tuple(x.shape))
        shape = tuple(ctx.get_tensor_shape(_state["out"]))
        y = torch.empty(shape, dtype=torch.float32, device="cuda")
        ctx.set_tensor_address(_state["inp"], x.data_ptr())
        ctx.set_tensor_address(_state["out"], y.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        outs.append(y)
    return torch.cat(outs)


def _postprocess(raw, params: list[tuple[float, float, float]]) -> list[dict]:  # noqa: ANN001
    """Score threshold, NMS, top MAX_PERSONS, back to image pixels."""
    import torch
    from torchvision.ops import nms

    cfg = _state["cfg"]
    results = []
    for pred, p in zip(raw.transpose(1, 2), params):  # (anchors, 5 + 3K)
        pred = pred[pred[:, 4] > float(cfg["conf"])]
        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        keep = nms(boxes, pred[:, 4], float(cfg["iou"]))[:MAX_PERSONS]
        pred = pred[keep].cpu().numpy()
        kps = pred[:, 5:].reshape(-1, NUM_KEYPOINTS, 3)
        kps[..., :2] = to_image_coords(kps[..., :2], p)
        results.append({"keypoints": kps.astype(np.float32), "scores": pred[:, 4].astype(np.float32)})
    return results


def _prepare(sample: dict) -> tuple[np.ndarray, tuple[float, float, float]]:
    import cv2

    image = cv2.imread(sample["image_path"], cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image {sample['image_path']}")
    return letterbox(image, int(_state["cfg"]["imgsz"]))


def predict_batch(samples: list[dict]) -> list[dict]:
    import torch

    prepared = list(_state["pool"].map(_prepare, samples))
    images = torch.from_numpy(np.stack([x for x, _ in prepared])).pin_memory()
    return _postprocess(_infer(images), [p for _, p in prepared])


def predict_image(sample: dict) -> list[dict] | dict:
    return predict_batch([sample])[0]
