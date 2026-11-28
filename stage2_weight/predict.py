"""Photo -> estimated weight, on CPU. Saves the photo with mask, length, area and weight drawn on it.

    python stage2_weight/predict.py --image photo.png
    python stage2_weight/predict.py --image photo.png --px-per-cm 26.4 --out result.png

Weight model (--model): "svr_px" (default) is an SVR-RBF on 15 standard mask descriptors in pixels, the
lowest held-out error in stage 2's cross-validation. It does not use the scale: the weight depends only on
the mask in pixels. The silhouette-weight relation is specific to each camera set-up, so a new
installation needs its own calibration. "allometry" is the log-log baseline on length and area in cm,
which does use the scale.
The scale (--px-per-cm) sets the length and area drawn on the photo (and the allometry's weight); without
it, the dataset's typical value is assumed and the output says so.
Valid only for photos like the dataset's: one shrimp, top view, same kind of camera and container.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.pipeline import WEIGHTS, TorchSegmenter, draw, estimate, load_calibration, read_rgb, resolve_scale  # noqa: E402

DEFAULT_MODEL = "svr_px"  # lowest held-out MAE with YOLO26n-seg masks (stage2_weight/metrics_regressors.csv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", default=str(WEIGHTS / "yolo26n-seg_shrimp.pt"))
    ap.add_argument("--px-per-cm", type=float)
    ap.add_argument("--model", choices=["svr_px", "allometry"], default=DEFAULT_MODEL)
    ap.add_argument("--out")
    args = ap.parse_args()

    cal = load_calibration()
    scale, note = resolve_scale(cal, args.px_per_cm)
    img = read_rgb(args.image)
    mask, conf = TorchSegmenter(args.weights, device="cpu")(img)
    est = None if mask is None else estimate(mask, scale, cal, args.model)
    out = args.out or str(Path(args.image).with_name(Path(args.image).stem + "_weight.png"))
    Image.fromarray(draw(img, mask, est, note)).save(out)
    if est is None:
        print("No shrimp detected")
    else:
        print(f"weight {est['weight_g']:.1f} g ({args.model}) | length {est['length_cm']:.2f} cm | area {est['area_cm2']:.2f} cm2 "
              f"| detection confidence {conf:.2f} | scale {note}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
