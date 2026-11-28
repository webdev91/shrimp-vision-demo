"""Run every stage-3 variant in one session, one after another (never two at once), --reps times.

    python stage3_edge/bench_all.py               -> stage3_edge/bench.csv, stage3_edge/environment.json

Weight model: the demo's SVR on 15 pixel descriptors (weights/weight_svr_px.json, the same model as
predict.py and app.py, evaluated from its exported numbers). Same images for every variant: the 89
photos, cycled to 100 timed runs after 10 warm-up runs. Each variant runs in its own process so that peak
memory is that variant's own. With --reps 2 (default) the whole list of variants runs once, then again,
in the same session; bench.csv has one row per variant and repetition (column `rep`).

MAE here is computed with the final model, which was trained on these same 89 animals: it is
in-sample and serves only to compare the variants with each other. The held-out error is in stage 2.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.data import ROOT, load_table  # noqa: E402
from sv.pipeline import WEIGHTS  # noqa: E402
from sv.thermal import cool_down, wait_for_free_gpu  # noqa: E402

HERE = Path(__file__).parent
MODELS = HERE / "models"
PY = sys.executable


def environment() -> dict:
    import platform

    import cv2
    import onnxruntime
    import openvino
    import torch
    import ultralytics
    cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                         capture_output=True, text=True).stdout.strip() if sys.platform == "win32" else platform.processor()
    return {"cpu": cpu, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "ultralytics": ultralytics.__version__, "onnxruntime": onnxruntime.__version__,
            "openvino": openvino.__version__, "numpy": np.__version__, "opencv": cv2.__version__}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--weight-model", default=str(WEIGHTS / "weight_svr_px.json"))
    ap.add_argument("--features", default="length+area", help="only for an allometry weight model")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    work = ROOT / "data" / "derived" / f"bench{suffix}"
    work.mkdir(parents=True, exist_ok=True)
    df = load_table().sort_values("id")
    (work / "images.txt").write_text("\n".join(df.image) + "\n")
    pd.DataFrame({"file": [Path(p).name for p in df.image], "px_per_cm": df.px_per_cm, "weight_g": df.weight_g}) \
        .to_csv(work / "labels.csv", index=False)
    common = ["--weight-model", args.weight_model, "--images", str(work / "images.txt"),
              "--labels", str(work / "labels.csv"), "--features", args.features, "--n", "100", "--warmup", "10"]

    variants = []
    for size in ("n", "s"):
        pt = WEIGHTS / f"yolo26{size}-seg_shrimp.pt"
        fp32 = MODELS / f"yolo26{size}-seg_shrimp.onnx"
        int8 = MODELS / f"yolo26{size}-seg_shrimp_int8.onnx"
        variants += [
            (size, "PyTorch GPU", [PY, str(HERE / "bench_torch.py"), "--weights", str(pt), "--device", "0"]),
            (size, "ONNX Runtime CPU 1 thread", [PY, str(HERE / "bench_edge.py"), "--model", str(fp32), "--threads", "1"]),
            (size, "ONNX Runtime CPU 4 threads", [PY, str(HERE / "bench_edge.py"), "--model", str(fp32), "--threads", "4"]),
            (size, "OpenVINO CPU 4 threads", [PY, str(HERE / "bench_edge.py"), "--model", str(fp32), "--threads", "4",
                                              "--runtime", "openvino"]),
            (size, "ONNX Runtime INT8 CPU 1 thread", [PY, str(HERE / "bench_edge.py"), "--model", str(int8), "--threads", "1"]),
            (size, "ONNX Runtime INT8 CPU 4 threads", [PY, str(HERE / "bench_edge.py"), "--model", str(int8), "--threads", "4"]),
        ]
    wait_for_free_gpu()
    rows = []
    t_start = time.strftime("%Y-%m-%d %H:%M:%S")
    for rep in range(1, args.reps + 1):
        summary = work / f"summary_rep{rep}.jsonl"
        summary.unlink(missing_ok=True)
        done = []
        for size, label, cmd in variants:
            cool_down()
            out = work / f"rep{rep}_{size}_{label.replace(' ', '_')}.csv"
            print(f"[{time.strftime('%H:%M:%S')}] rep {rep} {size} {label}", flush=True)
            r = subprocess.run(cmd + common + ["--summary", str(summary), "--out", str(out)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stderr[-2000:])
                continue
            done.append((size, label, out))
            time.sleep(20)  # let the CPU settle between variants
        S = [json.loads(l) for l in summary.read_text().splitlines()]
        for (size, label, out), s_ in zip(done, S):
            per = pd.read_csv(out)
            ref = pd.read_csv(work / f"rep{rep}_{size}_PyTorch_GPU.csv")
            m = per.merge(ref, on="file", suffixes=("", "_ref"))
            rows.append({"rep": rep, "model": f"yolo26{size}-seg", "variant": label,
                         "weight_model": s_["weight_model"], "model_mb": s_["model_mb"],
                         "median_ms": s_["median_ms"], "p95_ms": s_["p95_ms"], "fps": s_["fps"],
                         "peak_mem_mb": s_["peak_mem_mb"], "gpu_peak_mem_mb": s_.get("gpu_peak_mem_mb"),
                         "mae_g_in_sample": s_["mae_g"], "n_images": s_["n_mae"],
                         "mean_abs_diff_vs_pytorch_g": float(np.mean(np.abs(m.weight_g - m.weight_g_ref))),
                         "max_abs_diff_vs_pytorch_g": float(np.max(np.abs(m.weight_g - m.weight_g_ref)))})
    B = pd.DataFrame(rows)
    B.to_csv(HERE / f"bench{suffix}.csv", index=False, float_format="%.3f")
    env = {**environment(), "session_start": t_start, "session_end": time.strftime("%Y-%m-%d %H:%M:%S"),
           "repetitions": args.reps}
    (HERE / f"environment{suffix}.json").write_text(json.dumps(env, indent=2))
    print(B.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
