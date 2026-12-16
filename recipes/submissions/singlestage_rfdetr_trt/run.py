"""UPPET 2027 Track 3 single-stage submission: RF-DETR-Keypoint (ONNX) -> TensorRT engine built in load_model.

Zip layout (root):
    run.py
    config.json     {"onnx": "model.onnx", "precision": "fp16", "batch": 8, "resolution": 576,
                     "num_select": 100, "trace_alpha": 0.2, "threads": 8}
    model.onnx      rfdetr export (RFDETRKeypointPreview.export(dynamic_batch=True)): input (N, 3, R, R)
                    ImageNet-normalised RGB; outputs dets (N, Q, 4) cx cy w h in [0, 1], labels (N, Q, C) logits,
                    keypoints (N, Q, K, 8): x, y in [0, 1], findable logit, -,
                    precision Cholesky (log_l11, l21, log_l22)

Decoding reproduces rfdetr's PostProcess for keypoints (top-k over query x class sigmoid scores, keypoint confidence
= sigmoid(findable), person score fused with the keypoint localisation uncertainty). No NMS (DETR).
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
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

_state: dict[str, Any] = {}


# --- decoding (numpy only, unit-tested) -------------------------------------------------------------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def log_mean_trace(kps: np.ndarray) -> np.ndarray:
    """(..., K, 8) -> (...): log of the findability-weighted mean covariance trace (rfdetr PostProcess)."""
    kps = kps.astype(np.float64)
    log_t1, log_t2 = -2.0 * kps[..., 4], -2.0 * kps[..., 6]
    log_t3 = 2.0 * np.log(np.clip(np.abs(kps[..., 5]), 1e-12, None)) + log_t1 + log_t2
    log_trace = _logsumexp(np.stack([log_t1, log_t2, log_t3], -1), -1)
    log_w = np.log(np.clip(_sigmoid(kps[..., 2]), 1e-12, None))
    return _logsumexp(log_trace + log_w, -1) - _logsumexp(log_w, -1)


def decode(
    dets: np.ndarray,
    logits: np.ndarray,
    kps: np.ndarray,
    width: int,
    height: int,
    num_select: int = 100,
    trace_alpha: float = 0.2,
    person_class: int = 0,
) -> dict[str, np.ndarray]:
    """One image: dets (Q, 4), logits (Q, C), keypoints (Q, K, 8) -> keypoints (N, K, 3) in pixels, scores (N,)."""
    prob = _sigmoid(logits.astype(np.float64)).reshape(-1)
    order = np.argsort(-prob, kind="stable")[: min(num_select, prob.size)]
    query, label = order // logits.shape[1], order % logits.shape[1]
    keep = label == person_class
    query, scores = query[keep], prob[order][keep]
    sel = kps[query, :NUM_KEYPOINTS]
    out = np.empty((len(query), NUM_KEYPOINTS, 3), np.float32)
    out[..., 0] = sel[..., 0] * width
    out[..., 1] = sel[..., 1] * height
    out[..., 2] = _sigmoid(sel[..., 2])
    fused = _sigmoid(np.log(np.clip(scores, 1e-300, None)) - trace_alpha * log_mean_trace(sel))
    fused = np.minimum(fused, np.nextafter(1.0, 0.0))
    return {"keypoints": out, "scores": fused.astype(np.float32)}


# --- TensorRT ----------------------------------------------------------------------------------------------------
def _config() -> dict:
    cfg = json.loads((HERE / "config.json").read_text())
    cfg["precision"] = os.environ.get("UPPET_PRECISION", cfg.get("precision", "fp16"))
    return cfg


def build_engine(onnx_path: Path, precision: str, batch: int, size: int):
    import tensorrt as trt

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
    profile.set_shape("input", (1, 3, size, size), (batch, 3, size, size), (batch, 3, size, size))
    config.add_optimization_profile(profile)
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    t = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    t_build = time.time() - t
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    print(f"[run.py] engine build {t_build:.0f}s, {serialized.nbytes / 2**20:.0f} MiB", flush=True)
    return engine, engine.create_execution_context()


def load_model() -> None:
    import torch

    cfg = _config()
    size = int(cfg["resolution"])
    engine, ctx = build_engine(HERE / cfg["onnx"], cfg["precision"], int(cfg["batch"]), size)
    _state.update(engine=engine, ctx=ctx, cfg=cfg, pool=ThreadPoolExecutor(int(cfg.get("threads", 8))))
    _state["mean"] = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1)
    _state["std"] = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)
    _infer([np.zeros((size, size, 3), np.uint8)] * int(cfg["batch"]))  # warm-up, synthetic


def _infer(images: list[np.ndarray]) -> list[tuple[np.ndarray, ...]]:
    """RGB uint8 images (any size) -> per image (dets, logits, keypoints) numpy arrays."""
    import torch
    import torch.nn.functional as F

    cfg, ctx = _state["cfg"], _state["ctx"]
    size, b = int(cfg["resolution"]), int(cfg["batch"])
    results: list[tuple[np.ndarray, ...]] = []
    for i in range(0, len(images), b):
        chunk = []
        for im in images[i : i + b]:
            x = torch.from_numpy(im).cuda(non_blocking=True).permute(2, 0, 1)[None].float() / 255.0
            chunk.append(F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=False))
        x = ((torch.cat(chunk) - _state["mean"]) / _state["std"]).contiguous()
        ctx.set_input_shape("input", tuple(x.shape))
        outs = {}
        for name in ("dets", "labels", "keypoints"):
            outs[name] = torch.empty(tuple(ctx.get_tensor_shape(name)), dtype=torch.float32, device="cuda")
            ctx.set_tensor_address(name, outs[name].data_ptr())
        ctx.set_tensor_address("input", x.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        host = {k: v.cpu().numpy() for k, v in outs.items()}
        results += [(host["dets"][j], host["labels"][j], host["keypoints"][j]) for j in range(len(chunk))]
    return results


def _read(sample: dict) -> np.ndarray:
    import cv2

    image = cv2.imread(sample["image_path"], cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image {sample['image_path']}")
    return np.ascontiguousarray(image[:, :, ::-1])


def predict_batch(samples: list[dict]) -> list[dict]:
    cfg = _state["cfg"]
    images = list(_state["pool"].map(_read, samples))
    raw = _infer(images)
    return [
        decode(d, lg, kp, im.shape[1], im.shape[0], int(cfg["num_select"]), float(cfg["trace_alpha"]))
        for (d, lg, kp), im in zip(raw, images)
    ]


def predict_image(sample: dict) -> dict:
    return predict_batch([sample])[0]
