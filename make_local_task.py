"""Turn the public UPPET test annotations into the exact task layout used on Codabench.

    python make_local_task.py --uppet-root /path/to/uppet_dataset/data --track 2 --out local_task
    python make_local_task.py ... --poses-per-dataset 2000      # same size as the development phase

Writes  <out>/input_data/{task.json, inputs.json, images -> <uppet-root>}
        <out>/reference_data/{task.json, ground_truth.json}
Then run check_submission.py on it (format and speed of your run.py)
(see README.md). The server uses anonymous file names and a random subset; otherwise identical.
"""

import argparse
import json
import os
import random
from pathlib import Path

DATASETS = ("llvip", "otp", "camel", "tpe")
MODES = {1: "topdown_cv", 2: "topdown", 3: "singlestage"}
# evaluation settings of the server (kept identical to the organizers' task builder by a test)
SIGMAS = [
    0.026,
    0.079,
    0.079,
    0.035,
    0.035,
    0.079,
    0.079,
    0.072,
    0.072,
    0.062,
    0.062,
    0.107,
    0.107,
    0.087,
    0.087,
    0.089,
    0.089,
]
MAX_DETS = 100
STABILITY_PENALTY = 0.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--uppet-root", type=Path, required=True, help="the 'data' folder of uppet_dataset")
    p.add_argument("--track", type=int, choices=[1, 2, 3], required=True)
    p.add_argument("--out", type=Path, default=Path("local_task"))
    p.add_argument("--poses-per-dataset", type=int, default=0, help="0 = whole test split")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time-budget", type=float, default=0, help="prediction budget in seconds, 0 = none")
    p.add_argument("--load-budget", type=float, default=900, help="load_model limit per model in seconds, 0 = none")
    args = p.parse_args()

    gt = json.loads((args.uppet_root / "annotations/specialization/test_uppet_all.json").read_text())
    anns_by_img: dict[int, list[dict]] = {}
    for a in gt["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    rng = random.Random(args.seed)
    images = []
    for ds in DATASETS:
        imgs = [i for i in gt["images"] if i["file_name"].split("/")[0] == ds and i["id"] in anns_by_img]
        if args.poses_per_dataset:
            rng.shuffle(imgs)
            n, keep = 0, []
            for i in imgs:
                if n >= args.poses_per_dataset:
                    break
                keep.append(i)
                n += sum(1 for a in anns_by_img[i["id"]] if a.get("num_keypoints", 0) > 0)  # poses, as on the server
            imgs = keep
        images += [
            {"id": i["id"], "file_name": i["file_name"], "width": i["width"], "height": i["height"], "dataset": ds}
            for i in imgs
        ]
    ids = {i["id"] for i in images}
    anns = [
        dict(
            {k: a[k] for k in ("id", "image_id", "category_id", "bbox", "area", "keypoints", "num_keypoints")},
            iscrowd=a.get("iscrowd", 0),
        )
        for a in gt["annotations"]
        if a["image_id"] in ids
    ]
    cats = [{"id": 1, "name": "person"}]

    inp, ref = args.out / "input_data", args.out / "reference_data"
    inp.mkdir(parents=True, exist_ok=True)
    ref.mkdir(parents=True, exist_ok=True)
    link = inp / "images"
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(args.uppet_root.resolve(), link)

    mode = MODES[args.track]
    task = {
        "track": args.track,
        "mode": mode,
        "phase": "local",
        "title": f"UPPET Track {args.track} (local)",
        "prediction_budget_s": args.time_budget,
        "load_budget_s": args.load_budget,
    }
    ref_task = dict(task, weights={d: 0.25 for d in DATASETS}, sigmas=SIGMAS, max_dets=MAX_DETS)
    if mode == "topdown_cv":
        folds = []
        for ds in DATASETS:
            held = [d for d in DATASETS if d != ds]
            folds.append(
                {
                    "name": f"train_{ds}",
                    "train_set": ds,
                    "eval_datasets": held,
                    "image_ids": [i["id"] for i in images if i["dataset"] in held],
                }
            )
        task["folds"] = [{k: f[k] for k in ("name", "train_set", "image_ids")} for f in folds]
        ref_task["folds"] = folds
        ref_task["stability_penalty"] = STABILITY_PENALTY
    inputs = {"images": [{k: i[k] for k in ("id", "file_name", "width", "height")} for i in images], "categories": cats}
    if mode != "singlestage":
        inputs["annotations"] = [
            {"id": a["id"], "image_id": a["image_id"], "category_id": 1, "bbox": a["bbox"]} for a in anns
        ]
    (inp / "task.json").write_text(json.dumps(task))
    (inp / "inputs.json").write_text(json.dumps(inputs))
    (ref / "task.json").write_text(json.dumps(ref_task))
    (ref / "ground_truth.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    print(f"track {args.track}: {len(images)} images, {len(anns)} poses -> {args.out}")


if __name__ == "__main__":
    main()
