"""Start checkpoint for RF-DETR-KeypointPreview from the official DINOv2-small weights only (no COCO, Track 3).

    python make_start.py weights/rfdetr_dinov2-small_p12_start.pth

Allow-list item: DINOv2, official release (facebook/dinov2-small, pinned revision = content-addressed commit).

Do NOT use rfdetr's default pretrain_weights (COCO detection / keypoints: forbidden).
RF-DETR loads DINOv2 itself only for patch 14 and its own position-encoding size; the keypoint model uses patch 12,
so without this file its encoder would start from random weights. The official facebook/dinov2-small weights (the
revision rfdetr pins) are renamed to RF-DETR's encoder keys, the patch kernel is resampled 14 -> 12
(resample_patch_embed.py, pseudo-inverse resize) and rfdetr interpolates the position embeddings when loading.
The decoder and all heads keep RF-DETR's own random initialisation (allow-list initialisation: DINOv2 only); they
are stored too, because rfdetr's loader expects a complete checkpoint (e.g. the class head).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resample_patch_embed import resample_kernel  # noqa: E402

REPO, REVISION = "facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056"  # as pinned by rfdetr 1.13
PREFIX = "backbone.0.encoder.encoder."  # RF-DETR's key prefix of the Hugging Face Dinov2Model
PATCH_KEY = "embeddings.patch_embeddings.projection.weight"
# newer transformers name the attention projections q/k/v/o_proj; RF-DETR's DINOv2 copy keeps the older names
RENAME = (
    (".attention.q_proj.", ".attention.attention.query."),
    (".attention.k_proj.", ".attention.attention.key."),
    (".attention.v_proj.", ".attention.attention.value."),
    (".attention.o_proj.", ".attention.output.dense."),
)


def to_rfdetr(hf_state: dict[str, Any], patch: int) -> dict[str, Any]:
    """Hugging Face Dinov2Model state dict -> RF-DETR encoder keys, patch kernel resampled to ``patch``."""
    out = {}
    for k, v in hf_state.items():
        if k == PATCH_KEY and v.shape[-1] != patch:
            v = resample_kernel(v, patch)
        for old, new in RENAME:
            k = k.replace(old, new)
        out[PREFIX + k] = v
    return out


def merge(full_state: dict[str, Any], encoder: dict[str, Any]) -> dict[str, Any]:
    """The freshly initialised model state with the encoder tensors replaced (every encoder key must exist)."""
    unknown = [k for k in encoder if k not in full_state]
    if unknown:
        raise KeyError(f"{len(unknown)} encoder keys not in the model, e.g. {unknown[:3]}")
    return {**full_state, **encoder}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--patch", type=int, default=12)
    a = p.parse_args()
    from transformers import AutoModel

    from rfdetr import RFDETRKeypointPreview

    hf = AutoModel.from_pretrained(REPO, revision=REVISION).state_dict()
    encoder = to_rfdetr(hf, a.patch)
    torch.manual_seed(0)
    net = RFDETRKeypointPreview(pretrain_weights=None, device="cpu").model.model
    assert net is not None
    fresh = net.state_dict()
    state = merge(fresh, encoder)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": state, "source": f"{REPO}@{REVISION}, patch kernel resampled to {a.patch}", "uppet27_start": True},
        a.out,
    )
    print(f"{a.out}: {len(encoder)} encoder tensors from {REPO}@{REVISION[:8]}, {len(state) - len(encoder)} untrained")


if __name__ == "__main__":
    main()
