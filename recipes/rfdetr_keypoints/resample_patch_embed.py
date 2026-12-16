"""Resample the patch-embedding kernel of an RF-DETR detection checkpoint to another patch size.

    python resample_patch_embed.py rf-detr-medium.pth rf-detr-medium_p12.pth --patch 12

RF-DETR-KeypointPreview uses patch 12; the closest detection checkpoint (RF-DETR Medium: same encoder, resolution,
decoder depth, windows and feature layers) uses patch 16. rfdetr interpolates position embeddings itself but not the
patch kernel. The kernel is resampled with the FlexiViT pseudo-inverse resize (as timm.layers.resample_patch_embed):
a patch downsampled to the new size gives (approximately) the same token as the original patch with the old kernel.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

KEY_SUFFIX = "patch_embeddings.projection.weight"


def resize_matrix(old: int, new: int) -> np.ndarray:
    """D with x_new = D @ x_old (bicubic, antialiased downsampling of flattened square patches)."""
    cols = []
    for i in range(old * old):
        basis = torch.zeros(1, 1, old, old, dtype=torch.float64)
        basis.view(-1)[i] = 1.0
        out = F.interpolate(basis, size=(new, new), mode="bicubic", antialias=True)
        cols.append(out.reshape(-1).numpy())
    return np.stack(cols, axis=1)  # (new*new, old*old)


def resample_kernel(weight: torch.Tensor, new: int) -> torch.Tensor:
    """(out, in, old, old) -> (out, in, new, new) with w' = pinv(D^T) w."""
    old = weight.shape[-1]
    pinv = torch.from_numpy(np.linalg.pinv(resize_matrix(old, new).T))  # (new*new, old*old)
    flat = weight.detach().to(torch.float64).reshape(-1, old * old)
    return (flat @ pinv.T).reshape(*weight.shape[:2], new, new).to(weight.dtype)


def resample_checkpoint(ckpt: dict[str, Any], new: int) -> list[str]:
    """Resample every patch-embedding kernel in ckpt['model'] in place; returns the changed keys."""
    changed = []
    for k, v in ckpt["model"].items():
        if k.endswith(KEY_SUFFIX) and v.shape[-1] != new:
            ckpt["model"][k] = resample_kernel(v, new)
            changed.append(k)
    return changed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--patch", type=int, default=12)
    a = p.parse_args()
    from rfdetr.utilities.io import _safe_torch_load  # rfdetr's allow-listed (weights-only) loader

    ckpt = _safe_torch_load(a.src)
    changed = resample_checkpoint(ckpt, a.patch)
    if not changed:
        raise SystemExit(f"no '*{KEY_SUFFIX}' with another patch size in {a.src}")
    torch.save(ckpt, a.dst)
    print(f"{a.dst}: resampled {changed} to patch {a.patch}")


if __name__ == "__main__":
    main()
