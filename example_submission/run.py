"""Format example for Track 3 (no boxes given): NOT a baseline, it scores ~0 AP.

It predicts one person with the mean UPPET pose in the centre of each image.
A real submission runs a detector (or a single-stage model) and
returns every person it finds, with a confidence score per person.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MEAN = json.load(open(os.path.join(HERE, "prior.json")))["all"]


def load_model():
    pass


def predict_image(sample):
    # sample: image_id, file_name, image_path, width, height (no boxes)
    W, H = sample["width"], sample["height"]
    w, h = 0.15 * W, 0.45 * H
    x, y = (W - w) / 2, (H - h) / 2
    person = {"keypoints": [[x + u * w, y + v * h, 1.0] for u, v in MEAN], "score": 0.1}
    return [person]  # any number of persons; top 100 by score are kept and evaluated
