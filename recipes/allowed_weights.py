"""The pretrained weights the starter-kit recipes use: allow-list items only (Terms, Sec. 2), official URLs, pinned
SHA-256. Download and verify with:

    python allowed_weights.py yolo26m-cls.pt --out weights/

Every recipe loads its initial weights through verified_path(), which refuses a file whose hash is not listed here.
Never initialise from detection, segmentation or pose checkpoints (e.g. yolo26m.pt, yolo26m-pose.pt, the default
RF-DETR COCO weights, ViTPose / RTMPose COCO checkpoints): they are forbidden in all tracks.
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

ALLOWED: dict[str, dict[str, str]] = {
    "yolo26m-cls.pt": {
        "url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-cls.pt",
        "sha256": "9f6546f33a70d910e2cd6dcca5265c4617b5670b19a1f287c39e99258bade01a",
        "allow_list": "Supervised ImageNet-1k classification weights (Ultralytics YOLO26m-cls)",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_path(path: Path) -> Path:
    """Return path if its SHA-256 belongs to an allowed checkpoint, else raise."""
    digest = sha256(path)
    names = [n for n, w in ALLOWED.items() if w["sha256"] == digest]
    if not names:
        raise SystemExit(f"{path}: not an allowed checkpoint (sha256 {digest}); see allowed_weights.py")
    return path


def fetch(name: str, out_dir: Path) -> Path:
    """Download an allowed checkpoint from its official URL and verify it."""
    if name not in ALLOWED:
        raise SystemExit(f"{name} is not in the allow-list of the starter kit: {sorted(ALLOWED)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / name
    if not dest.is_file():
        urllib.request.urlretrieve(ALLOWED[name]["url"], dest)
    if sha256(dest) != ALLOWED[name]["sha256"]:
        dest.unlink()
        raise SystemExit(f"{name}: checksum mismatch, file removed")
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+", choices=sorted(ALLOWED))
    p.add_argument("--out", type=Path, default=Path("weights"))
    a = p.parse_args()
    for name in a.names:
        print(f"{fetch(name, a.out)}  ({ALLOWED[name]['allow_list']})")


if __name__ == "__main__":
    main()
