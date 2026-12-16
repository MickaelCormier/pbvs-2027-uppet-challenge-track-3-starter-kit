# RF-DETR-Keypoint for Track 3 (single-stage, DINOv2 initialisation)

Allowed initialisation only: the encoder starts from the **official DINOv2-small** weights (`facebook/dinov2-small` at a
pinned revision); its patch kernel is adapted from 14 to 12 pixels (FlexiViT pseudo-inverse resize, allowed by the
Terms as an adaptation of the checkpoint). The decoder and all heads start from random weights. Never call RF-DETR
without `pretrain_weights`: it then loads COCO weights, which are forbidden.

```bash
pip install "rfdetr[onnx]==1.13.2"            # environment used for the reference run
python make_start.py weights/rfdetr_dinov2-small_p12_start.pth
python ../yolo_pose/make_dataset.py --uppet-root /path/to/uppet_dataset/data --out uppet_yolo   # same data as YOLO
python train.py --data uppet_yolo --start weights/rfdetr_dinov2-small_p12_start.pth --out runs/rfdetr_kp
python export_submission.py --checkpoint runs/rfdetr_kp/checkpoint_best_ema.pth --out submission
cd submission && zip -r ../submission.zip . && cd ..
```

`train.py` refuses any start file that was not written by `make_start.py`, and sets `num_classes=1` (otherwise RF-DETR
may give the person class no keypoints). The submission runner (`../submissions/singlestage_rfdetr_trt/run.py`)
reproduces RF-DETR's own post-processing; it was checked against RF-DETR in PyTorch (same persons, scores within
2e-6, keypoints within 0.003 px). Check its prediction time on the development leaderboard: the Track 3 budget is 30 s.
