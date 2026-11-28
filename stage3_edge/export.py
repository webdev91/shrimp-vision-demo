"""Export the final stage-2 models to ONNX (fp32 and INT8) and check the masks against PyTorch.

    python stage3_edge/export.py

- ONNX input is 480x640, the native size of the photos (no padding, no downscaling).
- Check: on 20 images, IoU between the PyTorch mask and the ONNX mask must be >= 0.98 for every
  image (fp32). Result in stage3_edge/onnx_check.csv.
- INT8: ONNX Runtime static quantisation (QDQ, per-channel weights) of the backbone and neck convolutions,
  head kept in fp32, calibrated on 32 training images.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_edge import ShrimpONNX  # noqa: E402
from sv.data import ROOT, load_table, read_image  # noqa: E402
from sv.geom import iou  # noqa: E402
from sv.pipeline import WEIGHTS, TorchSegmenter  # noqa: E402

MODELS = ROOT / "stage3_edge" / "models"


def export(size: str) -> Path:
    from ultralytics import YOLO
    src = WEIGHTS / f"yolo26{size}-seg_shrimp.pt"
    out = MODELS / f"yolo26{size}-seg_shrimp.onnx"
    if not out.exists():
        p = YOLO(str(src)).export(format="onnx", imgsz=(480, 640), simplify=True, device="cpu", verbose=False)
        shutil.move(p, out)
    return out


def quantize(fp32: Path, calib_imgs: list[np.ndarray]) -> Path:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out = fp32.with_name(fp32.stem + "_int8.onnx")
    if out.exists():
        return out
    pre = fp32.with_name(fp32.stem + "_pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    net = ShrimpONNX(str(fp32))

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{net.in_name: (net.letterbox(im)[0].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)}
                            for im in calib_imgs])

        def get_next(self):
            return next(self.it, None)

    # Only the convolutions of the backbone and neck go to INT8. The detection/segmentation head
    # (/model.23/) stays in fp32: its output concatenates box coordinates (0-640), class scores (0-1)
    # and mask coefficients, and a single INT8 scale for that tensor rounds every score to zero.
    import onnx
    head = [n.name for n in onnx.load(str(pre)).graph.node if "/model.23/" in n.name]
    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv"], nodes_to_exclude=head)
    pre.unlink()
    return out


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    df = load_table().sort_values("id").reset_index(drop=True)
    check_idx = np.linspace(0, len(df) - 1, 20).round().astype(int)
    rng = np.random.default_rng(0)
    calib_idx = rng.choice(len(df), 32, replace=False)
    rows = []
    for size in ("n", "s"):
        fp32 = export(size)
        int8 = quantize(fp32, [read_image(df.image[i]) for i in calib_idx])
        torch_seg = TorchSegmenter(WEIGHTS / f"yolo26{size}-seg_shrimp.pt", device="cpu")
        nets = {"onnx_fp32": ShrimpONNX(str(fp32), threads=4), "onnx_int8": ShrimpONNX(str(int8), threads=4)}
        for i in check_idx:
            img = read_image(df.image[i])
            mt, _ = torch_seg(img)
            for name, net in nets.items():
                mo, _ = net.segment(img)
                rows.append({"size": size, "variant": name, "id": df.id[i],
                             "iou_vs_pytorch": iou(mt, mo) if (mt is not None and mo is not None) else 0.0})
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "stage3_edge" / "onnx_check.csv", index=False, float_format="%.4f")
    summ = res.groupby(["size", "variant"]).iou_vs_pytorch.agg(["min", "median", "count"])
    print(summ)
    bad = res[(res.variant == "onnx_fp32") & (res.iou_vs_pytorch < 0.98)]
    print("fp32 images below 0.98:", len(bad))
    sys.exit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()
