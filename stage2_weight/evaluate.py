"""Stage 2 evaluation on the 5 test folds: segmentation quality and photo -> weight error.

    python stage2_weight/evaluate.py --sizes n s

For each fold, the allometry is fitted ONLY on the training animals of that fold, using their
manual masks (area and Feret length in cm via the px/cm published with the release). It is then
applied to the masks the fold's YOLO model predicts on the test animals.

Writes stage2_weight/predictions.csv (one row per animal x model size), metrics.csv (MAE and
relative error with bootstrap 95 % intervals, global / adults / juveniles) and segmentation.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.data import ROOT, load_table, read_mask  # noqa: E402
from sv.geom import iou, measure  # noqa: E402
from sv.thermal import cool_down  # noqa: E402
from sv.weight import bootstrap_ci, fit_allometry  # noqa: E402

HERE = Path(__file__).parent
RUNS = ROOT / "runs" / "stage2"
YOLO_DATA = ROOT / "data" / "derived" / "yolo"


def manual_measures(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        m = measure(read_mask(r.mask_full), r.px_per_cm)
        rows.append({"id": r.id, "man_area_cm2": m["area_cm2"], "man_length_cm": m["length_cm"]})
    return pd.DataFrame(rows)


def best_mask(result):
    """Highest-confidence instance mask at native resolution, or None."""
    if result.masks is None or len(result.boxes) == 0:
        return None, 0.0
    k = int(np.argmax(result.boxes.conf.cpu().numpy()))
    return result.masks.data[k].cpu().numpy() > 0.5, float(result.boxes.conf[k])


def predict_masks(weights: Path, paths: list[str], device=0):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    out = []
    for p in paths:
        r = model.predict(p, imgsz=640, conf=0.25, retina_masks=True, device=device, verbose=False)[0]
        m, c = best_mask(r)
        if m is None:  # retry with a low threshold before declaring a miss
            r = model.predict(p, imgsz=640, conf=0.01, retina_masks=True, device=device, verbose=False)[0]
            m, c = best_mask(r)
        out.append((m, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["n", "s"])
    args = ap.parse_args()
    from ultralytics import YOLO

    df = load_table().merge(pd.read_csv(ROOT / "splits" / "folds_5.csv")[["id", "fold"]], on="id")
    df = df.merge(manual_measures(df), on="id")
    preds, segrows = [], []
    for size in args.sizes:
        for k in range(5):
            cool_down()
            w = RUNS / f"{size}_fold{k}" / "weights" / "last.pt"
            tr, te = df[df.fold != k], df[df.fold == k]
            fits = {f: fit_allometry(f, tr.man_area_cm2, tr.man_length_cm, tr.weight_g)
                    for f in ("area", "length+area")}
            gmean = tr.groupby("group").weight_g.mean()
            allmean = tr.weight_g.mean()
            masks = predict_masks(w, list(te.image))
            for (m, conf), r in zip(masks, te.itertuples()):
                gt = read_mask(r.mask_full)
                row = {"size": size, "fold": k, "id": r.id, "base": r.base, "group": r.group,
                       "weight_g": r.weight_g, "det_conf": conf, "detected": m is not None,
                       "w_baseline_group_mean": gmean[r.group],
                       "w_baseline_global_mean": allmean,
                       "w_manual_area": fits["area"].predict([r.man_area_cm2], [r.man_length_cm])[0],
                       "w_manual_length+area": fits["length+area"].predict([r.man_area_cm2], [r.man_length_cm])[0]}
                if m is not None:
                    meas = measure(m, r.px_per_cm)
                    row.update({"iou": iou(m, gt), "area_cm2": meas["area_cm2"], "length_cm": meas["length_cm"],
                                "w_yolo_area": fits["area"].predict([meas["area_cm2"]], [meas["length_cm"]])[0],
                                "w_yolo_length+area": fits["length+area"].predict([meas["area_cm2"]], [meas["length_cm"]])[0]})
                preds.append(row)
            v = YOLO(str(w)).val(data=str(YOLO_DATA / f"fold{k}.yaml"), split="val", imgsz=640, batch=8,
                                 device=0, plots=False, verbose=False, project=str(ROOT / "runs" / "val"),
                                 name=f"{size}_fold{k}", exist_ok=True)
            segrows.append({"size": size, "fold": k, "n_test": len(te),
                            "mask_mAP50": float(v.seg.map50), "mask_mAP50_95": float(v.seg.map)})
            print(size, k, "done")

    P = pd.DataFrame(preds)
    P.to_csv(HERE / "predictions.csv", index=False, float_format="%.4f")
    seg = pd.DataFrame(segrows)
    seg_iou = P.groupby(["size", "fold"]).iou.median().rename("iou_median").reset_index()
    seg = seg.merge(seg_iou, on=["size", "fold"])
    seg.to_csv(HERE / "segmentation.csv", index=False, float_format="%.4f")

    rows = []
    estimators = {"yolo_area": "w_yolo_area", "yolo_length+area": "w_yolo_length+area",
                  "baseline_group_mean": "w_baseline_group_mean",
                  "baseline_global_mean": "w_baseline_global_mean",
                  "manual_mask_area": "w_manual_area", "manual_mask_length+area": "w_manual_length+area"}
    for size, g in P.groupby("size"):
        for name, col in estimators.items():
            for subset, s in [("all", g), ("adult", g[g.group == "adult"]), ("juvenile", g[g.group == "juvenile"])]:
                s = s[s[col].notna()]
                ci = bootstrap_ci(np.abs(s[col] - s.weight_g), s.weight_g)
                r = np.corrcoef(s[col], s.weight_g)[0, 1] if s[col].std() > 0 else np.nan
                rows.append({"yolo_size": size, "estimator": name, "subset": subset, **ci,
                             "bias_g": float((s[col] - s.weight_g).mean()), "pearson_r": r})
    M = pd.DataFrame(rows)
    M.to_csv(HERE / "metrics.csv", index=False, float_format="%.3f")
    print(M.to_string(float_format=lambda x: f"{x:.2f}"))
    print(seg.to_string())
    print("not detected:", int((~P.detected).sum()), "IoU median by size:", P.groupby("size").iou.median().to_dict())


if __name__ == "__main__":
    main()
