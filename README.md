# Starting kit - PBVS2027 - UPPET Challenge @ CVPR 2027, Track 3

```
example_submission/     run.py format example (NOT a baseline): zip its CONTENTS to submit
recipes/                starter recipes: training, export, TensorRT submission (allow-listed weights only)
factsheet/              fact-sheet template of this track
make_local_task.py      public UPPET test split -> the task layout used on the server
check_submission.py     checks your run.py locally: output format and speed (no scoring)
```

## Check your submission locally

```bash
# 1. task data from your UPPET copy (2,000 poses per dataset = development-phase size)
python make_local_task.py --uppet-root /path/to/uppet_dataset/data --track 3 \
       --poses-per-dataset 2000 --time-budget 30 --out local_task

# 2. inside the challenge image, without network (as on the server)
docker run --rm --gpus all --network none \
  -v $PWD:/kit:ro -v $PWD/local_task:/task:ro -v $PWD/example_submission:/sub:ro \
  -v /path/to/uppet_dataset/data:/path/to/uppet_dataset/data:ro \
  ghcr.io/mickaelcormier/uppet27-runtime:0.2 python3 /kit/check_submission.py --task /task --submission /sub --images 500
```

`check_submission.py` loads `run.py` as the server does, calls `load_model` and `predict_batch` / `predict_image` on the first `--images` images, checks every result
against the format of the Submission page, and reports the load time and the prediction time per image,
extrapolated to the whole task and compared with its prediction budget. Times on your machine differ from the server
(an A10 at a fixed 1,050 MHz): check your margin on the development leaderboard, which also gives the scores.

## Submit

```bash
cd example_submission && zip -r ../submission.zip . && cd ..
```

`run.py` must be at the root of the zip. Put all weights in the zip; there is no network access.

## Fact sheet (`factsheet/`)

The top five teams of the final ranking send a fact sheet with their code by 1 March 2027 AoE (Terms, Sec. 5); it
also declares the team, its members and its submitting account (Terms, Sec. 4). Template: `factsheet_track3.tex`
(with `factsheet_body.tex`; replace every `\todoA`, tick boxes with `\tick`) and the blank PDF
`factsheet_track3.pdf` to read the questions. Compile with `latexmk -pdf factsheet_track3.tex`.

## Contact

Questions: **pbvs.uppet.challenge@gmail.com**. Please always write to this challenge address, not to an organizer's personal or work address: all organizers read it, so someone can answer even when one of us is unavailable.

## Starter recipes (`recipes/`)

The recipes show a complete, rule-compliant pipeline; they are starting points, not the organizers' baselines
(those are stronger and appear on the leaderboard, Terms, Sec. 5). Every recipe starts **only from allow-listed weights** (Terms, Sec. 2), downloaded from their official source and
checked against a pinned SHA-256. Each recipe folder has its own README with the exact commands.

| Recipe | Model | Initialisation | Submission |
|---|---|---|---|
| `yolo_pose/` | YOLO26m-pose, 640 (Ultralytics) | `yolo26m-cls.pt`, ImageNet-1k classification | ONNX -> `submissions/singlestage_trt/` |
| `rfdetr_keypoints/` | RF-DETR-KeypointPreview, 576 | official DINOv2-small (patch kernel adapted 14 -> 12) | ONNX -> `submissions/singlestage_rfdetr_trt/` |

Both use the YOLO-format data written by `yolo_pose/make_dataset.py`. Reference: YOLO26m-pose from ImageNet weights
reaches 0.805 on the development set and needs about 13 s of prediction time on the A10 (budget: 30 s).

**Never use** (forbidden in all tracks, and the default of several libraries): COCO / Objects365 / AI Challenger
detection, segmentation or pose checkpoints, e.g. Ultralytics `yolo26m.pt` / `yolo26m-pose.pt` (downloaded
automatically when you name them), RF-DETR without `pretrain_weights` (it loads COCO weights), MMPose ViTPose / RTMPose
COCO checkpoints and their `*-aic-coco*` backbones, OpenMMLab's `mae_pretrain_vit_small` (no official MAE ViT-S
exists), Hugging Face ViTPose / ViTPose+. When in doubt, check the Terms or write to pbvs.uppet.challenge@gmail.com.

