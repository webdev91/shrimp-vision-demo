"""Stage 1: zero-shot SAM 2.1 with a simulated click, against the manual full-body mask.

No fine-tuning. One positive point per image (or two with --points 2). The point is computed
from the manual mask because there is no human clicking: this is a *simulated click*.

  1 point : centroid of the manual full-body mask; if the centroid falls outside the mask,
            the interior point farthest from the border.
  2 points: two interior points on the main axis of the manual mask, one in each half
            (at 25 % and 75 % of the axis length).

With one point SAM 2 returns three candidate masks; we keep the one with the highest predicted
score (the model's own choice, no peeking at the manual mask). With two points we ask for one mask.

    python stage1_sam2/run_sam2.py                # 1 point  -> stage1_sam2/results.csv
    python stage1_sam2/run_sam2.py --points 2     # 2 points -> stage1_sam2/results_2pt.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.data import ROOT, load_table, read_image, read_mask  # noqa: E402
from sv.geom import interior_point, iou, missed_fraction  # noqa: E402
from sv.thermal import cool_down, wait_for_free_gpu  # noqa: E402

CKPT = ROOT / "checkpoints" / "sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
OUT_MASKS = ROOT / "data" / "derived" / "sam2_masks"


def two_axis_points(m: np.ndarray):
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs, ys]).astype(float)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    axis = vt[0]
    proj = (pts - c) @ axis
    lo, hi = proj.min(), proj.max()
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    out = []
    for t in (0.25, 0.75):
        target = lo + t * (hi - lo)
        sel = np.abs(proj - target) <= 0.03 * (hi - lo) + 1
        cand = pts[sel].astype(int)
        k = np.argmax(dist[cand[:, 1], cand[:, 0]])
        out.append(cand[k].astype(float))
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=1, choices=[1, 2])
    args = ap.parse_args()

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    wait_for_free_gpu()
    model = build_sam2(CFG, str(CKPT), device="cuda")
    predictor = SAM2ImagePredictor(model)

    df = load_table()
    rows = []
    out_dir = OUT_MASKS / f"{args.points}pt"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, r in df.iterrows():
        if i % 15 == 0:
            cool_down()
        img = read_image(r.image)
        gt = read_mask(r.mask_full)
        assert gt.shape == img.shape[:2], "mask and image size differ"
        if args.points == 1:
            (x, y), rule = interior_point(gt)
            coords = np.array([[x, y]])
        else:
            coords = two_axis_points(gt)
            rule = "main_axis_25_75"
        labels = np.ones(len(coords), dtype=int)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(img)
            masks, scores, _ = predictor.predict(point_coords=coords, point_labels=labels,
                                                 multimask_output=(args.points == 1))
        k = int(np.argmax(scores))
        pred = masks[k] > 0
        Image.fromarray((pred * 255).astype(np.uint8)).save(out_dir / f"{r.id}.png")
        rows.append({
            "id": r.id, "base": r.base, "group": r.group,
            "n_points": args.points, "point_rule": rule,
            "points_xy": ";".join(f"{a:.1f},{b:.1f}" for a, b in coords),
            "iou": iou(pred, gt),
            "missed_frac": missed_fraction(pred, gt),
            "excess_frac": float(np.logical_and(pred, ~gt).sum() / gt.sum()),
            "sam_score": float(scores[k]),
            "sam_area_px": int(pred.sum()), "manual_area_px": int(gt.sum()),
        })
    res = pd.DataFrame(rows)
    name = "results.csv" if args.points == 1 else "results_2pt.csv"
    res.to_csv(Path(__file__).parent / name, index=False, float_format="%.4f")
    print(f"{len(res)} animals in {time.time() - t0:.0f} s; median IoU {res.iou.median():.3f}")


if __name__ == "__main__":
    main()
