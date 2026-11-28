"""Train YOLO-seg (Ultralytics, default family of the installed version) on each of the 5 folds,
and the final demo models on all 89 animals.

    python stage2_weight/train_folds.py --sizes n s           # 5 folds x sizes
    python stage2_weight/train_folds.py --sizes n s --final   # all 89 -> stage2_weight/weights/

No model selection on the test fold: validation is switched off during training and the
weights of the last epoch (last.pt) are the ones evaluated. Fixed hyper-parameters, fixed seed.
Native resolution: the images are 640x480 and imgsz=640 (letterbox pads, it does not shrink).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.data import ROOT  # noqa: E402
from sv.thermal import cool_down, wait_for_free_gpu  # noqa: E402

FAMILY = "yolo26"
EPOCHS = 100
BATCH = {"n": 8, "s": 8, "m": 4}  # about half of what fits at 640 on an 8 GB laptop GPU (m: 8 used 6 GB)
YOLO_DATA = ROOT / "data" / "derived" / "yolo"
RUNS = ROOT / "runs" / "stage2"
CKPT = ROOT / "checkpoints"


def pretrained(size: str) -> str:
    from ultralytics.utils.downloads import attempt_download_asset
    CKPT.mkdir(exist_ok=True)
    return attempt_download_asset(str(CKPT / f"{FAMILY}{size}-seg.pt"))


def train(size: str, data_yaml: Path, name: str) -> Path:
    from ultralytics import YOLO
    last = RUNS / name / "weights" / "last.pt"
    if last.exists() and (RUNS / name / "DONE").exists():
        print(f"skip {name}: already trained")
        return last
    wait_for_free_gpu()
    cool_down()
    model = YOLO(pretrained(size))
    model.add_callback("on_train_epoch_end", lambda trainer: cool_down())
    model.train(data=str(data_yaml), epochs=EPOCHS, imgsz=640, batch=BATCH[size], amp=True, seed=42,
                deterministic=True, val=False, workers=2, plots=False, project=str(RUNS), name=name,
                exist_ok=True, cache="ram", verbose=False)
    (RUNS / name / "DONE").write_text("ok\n")
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["n", "s"])
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    for size in args.sizes:
        if args.final:
            last = train(size, YOLO_DATA / "all89.yaml", f"{size}_all89")
            out = ROOT / "stage2_weight" / "weights"
            out.mkdir(exist_ok=True)
            shutil.copyfile(last, out / f"{FAMILY}{size}-seg_shrimp.pt")
        else:
            for k in range(5):
                train(size, YOLO_DATA / f"fold{k}.yaml", f"{size}_fold{k}")


if __name__ == "__main__":
    main()
