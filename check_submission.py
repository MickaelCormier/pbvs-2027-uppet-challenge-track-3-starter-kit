"""Check a submission locally before uploading it: output format and speed (no scoring).

    python check_submission.py --task local_task --submission example_submission [--images 200] [--fold llvip]

Run it inside the challenge Docker image without network, as on the server (see README.md). It loads run.py the way
the server does (from its own folder, which is also the working directory), calls load_model (Track 1:
load_model(train_set) for one fold), sends the first N images of the task through predict_batch (or predict_image),
checks every result against the format of the Submission page, and reports the load time and the prediction time,
extrapolated to the whole task and compared with its prediction budget. Scores come from the development leaderboard.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

NUM_KEYPOINTS = 17
WARMUP_CALLS = 2  # first calls (CUDA context, autotuning) are reported separately


class CheckError(RuntimeError):
    """The submission does not follow the format of the Submission page."""


def as_array(value: Any, where: str) -> Any:
    import numpy as np

    if hasattr(value, "detach"):  # torch tensor
        value = value.detach().cpu()
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise CheckError(f"{where}: not numeric ({type(value).__name__})") from None
    if not np.all(np.isfinite(arr)):
        raise CheckError(f"{where}: contains NaN or Inf")
    return arr


def check_pose(pose: Any, where: str) -> None:
    """One person: (17, 3) / (17, 2) or flat 51 / 34 numbers."""
    arr = as_array(pose, where)
    if arr.shape not in ((NUM_KEYPOINTS, 3), (NUM_KEYPOINTS, 2), (NUM_KEYPOINTS * 3,), (NUM_KEYPOINTS * 2,)):
        raise CheckError(f"{where}: expected 17 keypoints as (17, 3) [x, y, score], got shape {arr.shape}")


def check_result(result: Any, n_boxes: int | None, where: str) -> int:
    """One image's result; n_boxes for top-down tracks (one pose per box, in order), None for Track 3.
    Returns the number of persons."""
    scores = None
    if isinstance(result, dict):
        if "keypoints" not in result:
            raise CheckError(f"{where}: a dict result needs a 'keypoints' key")
        scores, result = result.get("scores"), result["keypoints"]
    if result is None:
        result = []
    if hasattr(result, "detach") or hasattr(result, "shape"):
        arr = as_array(result, where)
        if arr.size and (arr.ndim < 2 or arr.shape[-2:] not in ((NUM_KEYPOINTS, 3), (NUM_KEYPOINTS, 2))):
            if not (arr.ndim == 2 and arr.shape[1] in (NUM_KEYPOINTS * 3, NUM_KEYPOINTS * 2)):
                raise CheckError(f"{where}: expected an array of poses (N, 17, 3), got shape {arr.shape}")
        persons = list(arr) if arr.size else []
    elif isinstance(result, (list, tuple)):
        persons = list(result)
    else:
        raise CheckError(f"{where}: expected a list of poses, got {type(result).__name__}")
    for i, item in enumerate(persons):
        if isinstance(item, dict):
            if "keypoints" not in item:
                raise CheckError(f"{where}, person {i}: a dict pose needs a 'keypoints' key")
            as_array(item.get("score", 1.0), f"{where}, person {i}: score")
            item = item["keypoints"]
        check_pose(item, f"{where}, person {i}")
    if scores is not None:
        s = as_array(scores, f"{where}: scores").reshape(-1)
        if len(s) != len(persons):
            raise CheckError(f"{where}: {len(s)} scores for {len(persons)} poses")
    if n_boxes is not None and len(persons) != n_boxes:
        raise CheckError(f"{where} has {n_boxes} box(es) but {len(persons)} pose(s): return one pose per box, in order")
    return len(persons)


def load_run_py(submission: Path) -> ModuleType:
    run_py = submission / "run.py"
    if not run_py.is_file():
        raise CheckError(f"no run.py at the root of {submission}: zip the CONTENTS of your submission folder")
    sys.path.insert(0, str(run_py.parent))
    os.chdir(run_py.parent)
    spec = importlib.util.spec_from_file_location("participant_run", run_py)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "predict_batch", None)) and not callable(getattr(module, "predict_image", None)):
        raise CheckError("run.py must define predict_image(sample) or predict_batch(samples)")
    return module


def call_load_model(module: ModuleType, train_set: str | None) -> None:
    fn = getattr(module, "load_model", None)
    if train_set is None:
        if callable(fn):
            fn()
        return
    if not callable(fn) or not inspect.signature(fn).parameters:
        raise CheckError("Track 1 needs load_model(train_set): it is called once per fold")
    fn(train_set)


def build_samples(task_dir: Path, fold: str | None) -> tuple[dict, list[dict], str | None]:
    """task.json, the samples of the evaluated images (Track 1: of one fold) and the fold's train_set."""
    inp = task_dir / "input_data"
    task = json.loads((inp / "task.json").read_text())
    inputs = json.loads((inp / "inputs.json").read_text())
    topdown = task["mode"] != "singlestage"
    samples: dict[int, dict[str, Any]] = {}
    for img in inputs["images"]:
        s: dict[str, Any] = {
            "file_name": img["file_name"],
            "image_path": str((inp / "images" / img["file_name"]).resolve()),
            "width": int(img["width"]),
            "height": int(img["height"]),
        }
        if topdown:
            s["boxes"] = []
        samples[int(img["id"])] = s
    if topdown:
        for ann in inputs.get("annotations", []):
            samples[int(ann["image_id"])]["boxes"].append([float(v) for v in ann["bbox"]])
    order = [int(img["id"]) for img in inputs["images"]]
    train_set = None
    if task["mode"] == "topdown_cv":
        folds = {f["train_set"]: f for f in task["folds"]}
        train_set = fold or next(iter(folds))
        if train_set not in folds:
            raise CheckError(f"unknown fold {train_set!r}, choose from {sorted(folds)}")
        keep = set(folds[train_set]["image_ids"])
        order = [i for i in order if i in keep]
        for i in order:
            samples[i]["train_set"] = train_set
    return task, [samples[i] for i in order], train_set


def total_units(task_dir: Path, task: dict) -> int:
    """Persons (top-down, all folds of Track 1) or images (Track 3) the server times in this task."""
    inputs = json.loads((task_dir / "input_data" / "inputs.json").read_text())
    if task["mode"] == "singlestage":
        return len(inputs["images"])
    per_image: dict[int, int] = {}
    for ann in inputs.get("annotations", []):
        per_image[int(ann["image_id"])] = per_image.get(int(ann["image_id"]), 0) + 1
    if task["mode"] == "topdown_cv":
        return sum(per_image.get(i, 0) for f in task["folds"] for i in f["image_ids"])
    return sum(per_image.values())


def run_check(task_dir: Path, submission: Path, n_images: int, fold: str | None) -> dict[str, Any]:
    task_dir, submission = task_dir.resolve(), submission.resolve()
    task, samples, train_set = build_samples(task_dir, fold)
    samples = samples[:n_images]
    t = time.perf_counter()
    module = load_run_py(submission)
    call_load_model(module, train_set)
    load_s = time.perf_counter() - t
    batch_fn = getattr(module, "predict_batch", None)
    bs = int(task.get("batch_size", 32)) if callable(batch_fn) else 1
    topdown = task["mode"] != "singlestage"
    calls: list[tuple[float, int]] = []  # (seconds, units)
    persons = 0
    for start in range(0, len(samples), bs):
        chunk = samples[start : start + bs]
        t = time.perf_counter()
        results = batch_fn(chunk) if bs > 1 and batch_fn is not None else [module.predict_image(chunk[0])]
        if hasattr(results, "shape") or hasattr(results, "detach"):
            results = list(results)
        if not isinstance(results, list) or len(results) != len(chunk):
            raise CheckError(f"predict_batch must return a list with one result per sample ({len(chunk)})")
        seconds = time.perf_counter() - t
        units = 0
        for sample, result in zip(chunk, results):
            n_boxes = len(sample["boxes"]) if topdown else None
            persons += check_result(result, n_boxes, f"image {sample['file_name']}")
            units += n_boxes if n_boxes is not None else 1
        calls.append((seconds, units))
    steady = calls[WARMUP_CALLS:] or calls
    rate = sum(c[0] for c in steady) / max(1, sum(c[1] for c in steady))
    units_total = total_units(task_dir, task)
    budget = float(task.get("prediction_budget_s", 0) or 0)
    return {
        "track": task["track"],
        "mode": task["mode"],
        "fold": train_set,
        "images": len(samples),
        "persons": persons,
        "entry_point": f"predict_batch ({bs} images per call)" if bs > 1 else "predict_image",
        "load_s": load_s,
        "warmup_s": sum(c[0] for c in calls[:WARMUP_CALLS]),
        "unit": "person" if topdown else "image",
        "ms_per_unit": 1000 * rate,
        "units_total": units_total,
        "estimate_s": rate * units_total,
        "budget_s": budget,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=Path, required=True, help="task folder written by make_local_task.py")
    p.add_argument("--submission", type=Path, required=True, help="folder with run.py at its root")
    p.add_argument("--images", type=int, default=200, help="images to run (default 200)")
    p.add_argument("--fold", default=None, help="Track 1: train_set of the fold to check (default: the first)")
    a = p.parse_args()
    try:
        r = run_check(a.task, a.submission, a.images, a.fold)
    except CheckError as exc:
        print(f"[check] FAILED: {exc}")
        sys.exit(1)
    fold = f", fold {r['fold']}" if r["fold"] else ""
    print(f"[check] Track {r['track']} ({r['mode']}{fold}): format OK on {r['images']} images, {r['persons']} poses")
    print(
        f"[check] entry point {r['entry_point']}; import + load_model {r['load_s']:.1f}s, "
        f"first calls {r['warmup_s']:.2f}s"
    )
    line = (
        f"[check] {r['ms_per_unit']:.2f} ms per {r['unit']} -> about {r['estimate_s']:.1f}s for the "
        f"{r['units_total']:,} {r['unit']}s of this task"
    )
    if r["budget_s"]:
        verdict = "within" if r["estimate_s"] <= r["budget_s"] else "OVER"
        line += f": {verdict} its prediction budget of {r['budget_s']:g}s"
        if not math.isfinite(r["estimate_s"]) or r["estimate_s"] > 0.9 * r["budget_s"]:
            line += " (little or no margin: speed differs between machines, check on the development leaderboard)"
    print(line)
    print("[check] Times are from this machine; the server is an A10 at a fixed 1,050 MHz (Evaluation page).")


if __name__ == "__main__":
    main()
