# YOLO26m-pose for Track 3 (single-stage, ImageNet-1k initialisation)

Allowed initialisation only: the network is built from `yolo26m-pose.yaml` (random weights) and only the backbone
tensors of the Ultralytics **ImageNet-1k classification** checkpoint `yolo26m-cls.pt` are copied in. The neck, the box
head and the keypoint head are trained on UPPET from scratch. `yolo26m.pt` (COCO detection) and `yolo26m-pose.pt`
(COCO keypoints) are forbidden and never loaded; Ultralytics' AMP self-check, which would download the COCO model
`yolo26n.pt`, is switched off in `train.py`.

```bash
pip install "ultralytics==8.4.239"            # environment used for the reference run
python ../allowed_weights.py yolo26m-cls.pt --out weights     # official URL, SHA-256 checked
python make_dataset.py --uppet-root /path/to/uppet_dataset/data --out uppet_yolo   # UPPET v1.1 -> YOLO format
python train.py --data uppet_yolo/uppet.yaml --weights weights/yolo26m-cls.pt --out runs/yolo26m_pose
python export_submission.py --checkpoint runs/yolo26m_pose/weights/best.pt --out submission
cd submission && zip -r ../submission.zip . && cd ..
```

Reference (60 epochs, batch 32, one L40): **0.805** on the development set with the challenge scorer; on the A10 the
TensorRT FP16 submission needs about **13 s** of prediction time (Track 3 budget: 30 s) and about 8 min to build its
engine in `load_model` (limit: 15 min).

`make_dataset.py` uses the public test split as validation set: selecting checkpoints on it is allowed, learning from
it is not (Terms, Sec. 1). Persons with a box but no keypoints (UPPET v1.1) are kept as boxes.
