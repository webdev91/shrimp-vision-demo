"""Cost of the weight step alone (after the network), on CPU: allometry vs the SVR on 15 pixel descriptors.

    python stage3_edge/time_postprocess.py   -> stage3_edge/postprocess_ms.csv

Masks: the final YOLO26n-seg (ONNX, OpenVINO, 4 threads) on the 89 photos, computed once. Then, per mask,
the step "clean mask -> Feret length and area -> weight" is timed 3 times and the minimum kept; the CSV
gives the median over the 89 masks. Same functions as bench_edge.py.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from bench_edge import ShrimpONNX, WeightModel, weight_from_mask  # noqa: E402
from sv.data import load_table  # noqa: E402
from sv.pipeline import WEIGHTS, read_rgb  # noqa: E402


def main():
    t = load_table().sort_values("id")
    net = ShrimpONNX(str(HERE / "models" / "yolo26n-seg_shrimp.onnx"), 4, "openvino")
    masks = [net.segment(read_rgb(p))[0] for p in t.image]
    rows = []
    for name, path in (("allometry", WEIGHTS / "allometry.json"), ("svr_px", WEIGHTS / "weight_svr_px.json")):
        wm = WeightModel(str(path))
        per = []
        for m, s in zip(masks, t.px_per_cm):
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                weight_from_mask(m, s, wm)
                ts.append((time.perf_counter() - t0) * 1000)
            per.append(min(ts))
        rows.append({"weight_model": name, "median_ms": float(np.median(per)), "p95_ms": float(np.percentile(per, 95)),
                     "n_masks": len(per)})
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "postprocess_ms.csv", index=False, float_format="%.2f")
    print(R.to_string())


if __name__ == "__main__":
    main()
