"""Photo -> mask -> descriptors -> weight, plus drawing. Shared by predict.py and app.py.

Weight models: "svr_px" (default; SVR-RBF on 15 pixel descriptors, chosen by cross-validation) or
"allometry" (log-log on length and area in cm, the baseline)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sv.geom import clean, feret_endpoints, measure
from sv.shape import descriptors
from sv.weight import Allometry

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "stage2_weight" / "weights"


def load_calibration(path: Path = WEIGHTS / "allometry.json") -> dict:
    """Allometry and default px/cm scale; adds the SVR regressor under "svr_px" if weight_svr_px.joblib exists."""
    d = json.loads(Path(path).read_text())
    d["models"] = {k: Allometry.from_dict(v) for k, v in d["models"].items()}
    svr = Path(path).with_name("weight_svr_px.joblib")
    if svr.exists():
        import joblib
        meta = json.loads(svr.with_suffix(".json").read_text())
        d["svr_px"] = {"model": joblib.load(svr), "features": meta["features"]}
    return d


def resolve_scale(cal: dict, px_per_cm: float | None):
    """Scale of the photo in px/cm. Without one, the dataset's typical value is assumed and the output says so."""
    if px_per_cm:
        return float(px_per_cm), f"{px_per_cm:.2f} px/cm (given)"
    s = float(cal["px_per_cm_default"])
    return s, f"{s:.2f} px/cm (ASSUMED: typical value of the dataset)"


def estimate(mask: np.ndarray, px_per_cm: float, cal: dict, model: str = "svr_px") -> dict:
    """model = "svr_px" (pixel descriptors; px/cm only changes the length and area shown) or
    "allometry" (length + area in cm)."""
    meas = measure(mask, px_per_cm)
    if model == "svr_px":
        d = descriptors(mask, px_per_cm)
        x = np.array([[d[f] for f in cal["svr_px"]["features"]]])
        w = cal["svr_px"]["model"].predict(x)[0]
    else:
        w = cal["models"]["length+area"].predict([meas["area_cm2"]], [meas["length_cm"]])[0]
    return {**meas, "weight_g": float(w), "model": model}


def _font(size):
    for f in ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw(img: np.ndarray, mask: np.ndarray | None, est: dict | None, scale_note: str) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    if mask is not None:
        m = clean(mask)
        col = np.array([42, 120, 214], float)
        out[m] = (0.55 * out[m] + 0.45 * col).astype(np.uint8)
        cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnt, -1, (255, 255, 255), 1, cv2.LINE_AA)
        a, b = feret_endpoints(m)
        cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), (237, 161, 0), 2, cv2.LINE_AA)
        for p in (a, b):
            cv2.circle(out, tuple(map(int, p)), 4, (237, 161, 0), -1, cv2.LINE_AA)
    bar = 74
    canvas = Image.new("RGB", (w, h + bar), (252, 252, 251))
    canvas.paste(Image.fromarray(out), (0, 0))
    d = ImageDraw.Draw(canvas)
    if est is None:
        d.text((10, h + 8), "No shrimp detected", fill=(11, 11, 11), font=_font(22))
    else:
        d.text((10, h + 6), f"Estimated weight {est['weight_g']:.1f} g", fill=(11, 11, 11), font=_font(24))
        d.text((10, h + 40), f"Length {est['length_cm']:.1f} cm · Area {est['area_cm2']:.1f} cm² · {scale_note}",
               fill=(82, 81, 78), font=_font(15))
    return np.array(canvas)


class TorchSegmenter:
    """Ultralytics YOLO-seg; highest-confidence instance mask at native resolution."""

    def __init__(self, weights: str | Path, device="cpu"):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.device = device

    def __call__(self, img_rgb: np.ndarray):
        bgr = img_rgb[:, :, ::-1]
        for conf in (0.25, 0.01):  # same rule as the evaluation: retry once with a low threshold
            r = self.model.predict(bgr, imgsz=640, conf=conf, retina_masks=True, device=self.device,
                                   verbose=False)[0]
            if r.masks is not None and len(r.boxes) > 0:
                break
        else:
            return None, 0.0
        k = int(np.argmax(r.boxes.conf.cpu().numpy()))
        return r.masks.data[k].cpu().numpy() > 0.5, float(r.boxes.conf[k])


def read_rgb(path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))
