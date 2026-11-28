"""Dataset access: a subset of 89 animals of the public release, at native resolution."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "release"
SPLIT = ROOT / "splits" / "animals_89.csv"


def release_root() -> Path:
    hits = sorted(DATA.rglob("checksums.sha256"))
    if not hits:
        raise FileNotFoundError("Dataset not found. Run: python scripts/get_data.py --help")
    return hits[0].parent


def load_table() -> pd.DataFrame:
    """One row per animal of the 89, joined with labels.csv of the release.

    Columns used downstream: id (release id_trabajo_p3), base, image, mask_full, weight_g,
    length_cm, group ('adult' / 'juvenile', from the release column cohorte_peso), px_per_cm.
    """
    root = release_root()
    labels = pd.read_csv(root / "labels.csv")
    ids = pd.read_csv(SPLIT)
    if len(ids) != 89 or ids.id_trabajo_p3.duplicated().any():
        raise ValueError("splits/animals_89.csv must list 89 unique ids")
    df = ids.merge(labels, on="id_trabajo_p3", how="left", suffixes=("", "_labels"))
    if df.archivo.isna().any() or not (df.base == df.base_labels).all():
        raise ValueError("some ids of splits/animals_89.csv are not in labels.csv")
    out = pd.DataFrame({
        "id": df.id_trabajo_p3,
        "base": df.base,
        "image": [str(root / b / a) for b, a in zip(df.base, df.archivo)],
        "mask_full": [str(root / b / a.split("_frame")[0]) + "_mask_full.png" for b, a in zip(df.base, df.archivo)],
        "weight_g": df.peso_g.astype(float),
        "length_cm": df.longitud_cm.astype(float),
        "group": df.cohorte_peso.map({"adulto": "adult", "juvenil": "juvenile", "intermedio": "intermediate"}),
        "px_per_cm": df.px_por_cm_base.astype(float),
    })
    return out


def read_image(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def read_mask(path: str) -> np.ndarray:
    """Release convention: 255 = annotated region, 0 = background."""
    return np.array(Image.open(path).convert("L")) > 127
