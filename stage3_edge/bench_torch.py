"""PyTorch (Ultralytics) variant of the benchmark, same protocol and output format as bench_edge.py."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_edge import WeightModel, cpu_name, peak_rss_mb, weight_from_mask  # noqa: E402
from sv.pipeline import TorchSegmenter, read_rgb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--weight-model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--features", default="length+area")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out")
    ap.add_argument("--summary")
    args = ap.parse_args()
    import torch

    model = WeightModel(args.weight_model, args.features)
    files = [Path(l.strip()) for l in Path(args.images).read_text().splitlines() if l.strip()]
    labels = {r["file"]: r for r in csv.DictReader(open(args.labels, newline=""))}
    imgs = [read_rgb(p) for p in files]
    dev = int(args.device) if args.device.isdigit() else args.device
    seg = TorchSegmenter(args.weights, device=dev)

    def chain(i):
        m, s = seg(imgs[i])
        if m is None:
            return None, s
        return weight_from_mask(m, float(labels[files[i].name]["px_per_cm"]), model), s

    for i in range(args.warmup):
        chain(i % len(imgs))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    times, results = [], {}
    for j in range(args.n):
        i = j % len(imgs)
        if dev != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        r, s = chain(i)
        times.append((time.perf_counter() - t0) * 1000)
        results[i] = (r, s)
    t = np.array(times)
    rows = [{"file": files[i].name, "score": s, "weight_g": r["weight_g"] if r else "",
             "length_cm": r["length_cm"] if r else "", "area_cm2": r["area_cm2"] if r else "",
             "true_weight_g": labels[files[i].name]["weight_g"]} for i, (r, s) in sorted(results.items())]
    with open(args.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    errs = [abs(float(r["weight_g"]) - float(r["true_weight_g"])) for r in rows if r["weight_g"] != ""]
    summary = {"model": Path(args.weights).name, "weight_model": model.kind, "runtime": f"pytorch-{'gpu' if dev != 'cpu' else 'cpu'}",
               "threads": torch.get_num_threads(), "model_mb": os.path.getsize(args.weights) / 2 ** 20,
               "n_timed": args.n, "n_images": len(imgs), "median_ms": float(np.median(t)),
               "p95_ms": float(np.percentile(t, 95)), "fps": 1000.0 / float(np.median(t)),
               "peak_mem_mb": peak_rss_mb(),
               "gpu_peak_mem_mb": (torch.cuda.max_memory_allocated() / 2 ** 20) if dev != "cpu" else None,
               "mae_g": float(np.mean(errs)), "n_mae": len(errs), "cpu": cpu_name(),
               "gpu": torch.cuda.get_device_name(0) if dev != "cpu" else None}
    print(json.dumps(summary, indent=2))
    with open(args.summary, "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
