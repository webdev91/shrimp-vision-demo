"""Convert manual full-body masks to YOLO-seg polygons and build 5 grouped, base-stratified folds.

    python stage2_weight/prepare_data.py

Writes data/derived/yolo/{images,labels}/, one dataset YAML per fold and for "all 89",
and splits/folds_5.csv. Images are copied unchanged (native 640x480).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.data import ROOT, load_table, read_mask  # noqa: E402
from sv.geom import clean  # noqa: E402

SEED = 42
YOLO = ROOT / "data" / "derived" / "yolo"


def polygon(mask: np.ndarray) -> np.ndarray:
    m = clean(mask).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 0.7, True)  # sub-pixel-level simplification only
    return c.reshape(-1, 2)


def main():
    df = load_table()
    (YOLO / "images").mkdir(parents=True, exist_ok=True)
    (YOLO / "labels").mkdir(parents=True, exist_ok=True)
    worst = 0.0
    for r in df.itertuples():
        m = read_mask(r.mask_full)
        h, w = m.shape
        poly = polygon(m)
        # check the polygon reproduces the mask
        back = np.zeros_like(m, np.uint8)
        cv2.fillPoly(back, [poly.astype(np.int32)], 1)
        inter = np.logical_and(back > 0, clean(m)).sum()
        iou = inter / np.logical_or(back > 0, clean(m)).sum()
        worst = max(worst, 1 - iou)
        xy = poly.astype(float) / [w, h]
        (YOLO / "labels" / f"{r.id}.txt").write_text("0 " + " ".join(f"{v:.6f}" for v in xy.ravel()) + "\n")
        shutil.copyfile(r.image, YOLO / "images" / f"{r.id}.png")
    print(f"polygons written; worst polygon-vs-mask IoU loss {worst:.4f}")

    # One image per animal in this release, so splitting images = splitting animals.
    assert not df.id.duplicated().any(), "an animal appears twice: use a grouped split"
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    df["fold"] = -1
    for k, (_, te) in enumerate(skf.split(df, df.base)):
        df.loc[df.index[te], "fold"] = k
    df[["id", "base", "group", "fold"]].to_csv(ROOT / "splits" / "folds_5.csv", index=False)
    print(pd.crosstab(df.base, df.fold))

    def lst(ids, name):
        p = YOLO / f"{name}.txt"
        p.write_text("\n".join(str(YOLO / "images" / f"{i}.png") for i in ids) + "\n")
        return p

    for k in range(5):
        tr = lst(df.id[df.fold != k], f"fold{k}_train")
        te = lst(df.id[df.fold == k], f"fold{k}_test")
        (YOLO / f"fold{k}.yaml").write_text(
            f"path: {YOLO.as_posix()}\ntrain: {tr.as_posix()}\nval: {te.as_posix()}\nnames:\n  0: shrimp\n")
    al = lst(df.id, "all89")
    (YOLO / "all89.yaml").write_text(
        f"path: {YOLO.as_posix()}\ntrain: {al.as_posix()}\nval: {al.as_posix()}\nnames:\n  0: shrimp\n")


if __name__ == "__main__":
    main()
