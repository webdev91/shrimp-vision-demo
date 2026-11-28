"""Mask descriptors for the regressor comparison (GPU only for the YOLO masks; one job at a time).

    python stage2_weight/extract_features.py --sizes n s   -> stage2_weight/features.csv

One row per animal x mask source:
  source = manual  : the dataset's manual full-body mask (all 89 animals)
  source = yolo_n/s: the mask predicted by the fold model that did NOT see the animal (its test fold),
                     same rule as evaluate.py (highest confidence, retry at conf 0.01)
Columns: sv.shape descriptors in px and cm, plus allo_area_cm2 / allo_length_cm (the inputs of the
log-log allometry, sv.geom.measure, unchanged from the first version of stage 2).
The predicted masks are also cached in data/derived/stage2_masks/ (outside git) for the figures.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import predict_masks  # noqa: E402
from sv.data import ROOT, load_table, read_mask  # noqa: E402
from sv.geom import iou, measure  # noqa: E402
from sv.shape import descriptors  # noqa: E402
from sv.thermal import cool_down, wait_for_free_gpu  # noqa: E402

HERE = Path(__file__).parent
RUNS = ROOT / "runs" / "stage2"
MASKS = ROOT / "data" / "derived" / "stage2_masks"


def row(r, mask, source, extra=None):
    meas = measure(mask, r.px_per_cm)
    return {"id": r.id, "source": source, "fold": r.fold, "base": r.base, "group": r.group,
            "weight_g": r.weight_g, "px_per_cm": r.px_per_cm, **(extra or {}),
            "allo_area_cm2": meas["area_cm2"], "allo_length_cm": meas["length_cm"],
            **descriptors(mask, r.px_per_cm)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["n", "s"])
    args = ap.parse_args()
    df = load_table().merge(pd.read_csv(ROOT / "splits" / "folds_5.csv")[["id", "fold"]], on="id")
    rows = [row(r, read_mask(r.mask_full), "manual") for r in df.itertuples()]
    wait_for_free_gpu()
    for size in args.sizes:
        out = MASKS / size
        out.mkdir(parents=True, exist_ok=True)
        for k in range(5):
            cool_down()
            te = df[df.fold == k]
            for (m, conf), r in zip(predict_masks(RUNS / f"{size}_fold{k}" / "weights" / "last.pt", list(te.image)),
                                    te.itertuples()):
                assert m is not None, r.id  # every test animal was detected in evaluate.py
                np.savez_compressed(out / f"{r.id}.npz", mask=m)
                rows.append(row(r, m, f"yolo_{size}", {"det_conf": conf, "iou": iou(m, read_mask(r.mask_full))}))
            print(size, k, "done", flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(HERE / "features.csv", index=False, float_format="%.6g")
    print(F.groupby("source").size(), F.groupby("source").iou.median())


if __name__ == "__main__":
    main()
