"""Build a folder to copy to a Raspberry Pi (or any CPU machine) and measure there.

    python stage3_edge/make_pi_kit.py   -> data/pi_kit/   (not tracked by git: it contains dataset images)

Contents: bench_edge.py, the n model in ONNX fp32 and INT8, weight_svr_px.json, 20 photos and labels.csv.
On the Pi:
    pip install numpy opencv-python-headless onnxruntime psutil scikit-image
    python bench_edge.py --model yolo26n-seg_shrimp.onnx --weight-model weight_svr_px.json \
        --images images --labels images/labels.csv --threads 4 --n 100 --warmup 10 --summary pi.jsonl
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.data import ROOT, load_table  # noqa: E402

kit = ROOT / "data" / "pi_kit"
(kit / "images").mkdir(parents=True, exist_ok=True)
for f in ["stage3_edge/bench_edge.py", "stage3_edge/models/yolo26n-seg_shrimp.onnx",
          "stage3_edge/models/yolo26n-seg_shrimp_int8.onnx", "stage2_weight/weights/weight_svr_px.json"]:
    shutil.copyfile(ROOT / f, kit / Path(f).name)
df = load_table().sort_values("id").reset_index(drop=True)
sel = df.iloc[np.linspace(0, len(df) - 1, 20).round().astype(int)]
for p in sel.image:
    shutil.copyfile(p, kit / "images" / Path(p).name)
pd.DataFrame({"file": [Path(p).name for p in sel.image], "px_per_cm": sel.px_per_cm, "weight_g": sel.weight_g}) \
    .to_csv(kit / "images" / "labels.csv", index=False)
print(f"kit ready at {kit} ({len(sel)} photos)")
