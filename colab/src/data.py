"""Load the empirical manifest and serve image/mask samples for training and XAI."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from PIL import Image

from . import config


def read_manifest(data_dir: Path | None = None) -> list[dict]:
    """Read dataset_manifest.csv, filtered to the empirical origin."""
    d = Path(data_dir or config.DATA_DIR)
    rows = []
    with (d / "dataset_manifest.csv").open(newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r.get("data_origin") == config.DATA_ORIGIN:
                rows.append(r)
    return rows


def eligible_manipulated(rows: list[dict]) -> list[dict]:
    """Tampered samples that have a reference mask and are FEP-eligible."""
    return [r for r in rows if r.get("class_label") == "1"
            and r.get("fef_eligible") == "1" and r.get("mask_path")]


def asset_path(data_dir: Path, rel: str) -> Path:
    """Resolve a manifest-relative asset path safely inside the data dir."""
    p = (data_dir / rel).resolve()
    if not p.is_file() or not p.is_relative_to(data_dir.resolve()):
        raise ValueError(f"Missing/unsafe asset: {rel}")
    return p


def load_mask(data_dir: Path, rel: str, size: int | None = None) -> np.ndarray:
    """Load a reference mask as a bool array, optionally resized."""
    p = asset_path(data_dir, rel)
    with Image.open(p) as im:
        im = im.convert("L")
        if size is not None:
            im = im.resize((size, size))
        z = np.asarray(im, dtype=np.float32)
    return z > (127 if z.max() > 1.5 else 0.5)


def load_image(data_dir: Path, rel: str, size: int | None = None) -> np.ndarray:
    """Load an image as an RGB float32 array in [0, 1]."""
    p = asset_path(data_dir, rel)
    with Image.open(p) as im:
        im = im.convert("RGB")
        if size is not None:
            im = im.resize((size, size))
        return np.asarray(im, dtype=np.float32) / 255.0
