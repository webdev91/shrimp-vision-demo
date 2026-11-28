"""Standalone CPU benchmark: shrimp photo -> mask -> descriptors -> weight, with an ONNX model.

Self-contained on purpose: copy this file, the .onnx model, the weight model (.json) and a folder of
images to any machine (e.g. a Raspberry Pi) and run it there. Needs only:

    pip install numpy opencv-python-headless onnxruntime psutil scikit-image

Example (the demo's weight model, SVR on 15 pixel descriptors, read from plain JSON, no pickle):
    python bench_edge.py --model yolo26n-seg_shrimp.onnx --weight-model weight_svr_px.json \
        --images pi_images/ --labels pi_images/labels.csv --threads 4 --n 100 --warmup 10
--weight-model also accepts allometry.json (the stage-2 baseline: log-log on length and area in cm).

--labels (optional) is a CSV with columns file,px_per_cm,weight_g; with it the script also reports MAE and
uses each image's px/cm (for length and area; the SVR's weight does not use it). Timing covers decoded
image in memory -> weight in grams (pre-processing, network, mask decoding, cleaning, Feret length, area,
the 15 descriptors and the SVR, or the allometry). Disk reads and
PNG decoding are excluded. The --n timed runs cycle over the images if there are fewer than --n.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------- model
class ShrimpONNX:
    def __init__(self, model_path: str, threads: int = 1, runtime: str = "onnxruntime"):
        self.runtime = runtime
        if runtime == "onnxruntime":
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
            inp = self.sess.get_inputs()[0]
            self.in_name, shape = inp.name, inp.shape
            self._run = lambda x: self.sess.run(None, {self.in_name: x})
        elif runtime == "openvino":
            import openvino as ov
            core = ov.Core()
            cfg = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"}
            self.compiled = core.compile_model(model_path, "CPU", cfg)
            shape = list(self.compiled.inputs[0].shape)
            req = self.compiled.create_infer_request()
            outs = self.compiled.outputs

            def run(x):
                res = req.infer({0: x})
                return [res[o] for o in outs]
            self._run = run
        else:
            raise ValueError(runtime)
        self.h, self.w = int(shape[2]), int(shape[3])

    def letterbox(self, img):
        h0, w0 = img.shape[:2]
        r = min(self.h / h0, self.w / w0)
        nh, nw = round(h0 * r), round(w0 * r)
        top, left = (self.h - nh) // 2, (self.w - nw) // 2
        if (nh, nw) != (h0, w0):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.h, self.w, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = img
        return canvas, (top, left, nh, nw)

    def segment(self, img_rgb: np.ndarray, conf: float = 0.25):
        """Highest-scoring instance mask at the image's own resolution, or (None, score)."""
        lb, (top, left, nh, nw) = self.letterbox(img_rgb)
        x = (lb.transpose(2, 0, 1)[None].astype(np.float32)) / 255.0
        out0, protos = self._run(np.ascontiguousarray(x))[:2]
        p = out0[0].T  # (anchors, 4 + nc + 32)
        nm = protos.shape[1]
        nc = p.shape[1] - 4 - nm
        scores = p[:, 4:4 + nc].max(1)
        k = int(np.argmax(scores))
        # Only the top detection is used, so "0.25, then retry at 0.01" reduces to a 0.01 floor.
        if scores[k] < min(conf, 0.01):
            return None, float(scores[k])
        cx, cy, bw, bh = p[k, :4]
        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        coef = p[k, 4 + nc:]
        _, _, ph, pw = protos.shape
        logits = (coef @ protos[0].reshape(nm, -1)).reshape(ph, pw)
        logits = cv2.resize(logits, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.ogrid[:self.h, :self.w]
        inside = (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)
        m = (logits > 0) & inside
        m = m[top:top + nh, left:left + nw]
        h0, w0 = img_rgb.shape[:2]
        if (nh, nw) != (h0, w0):
            m = cv2.resize(m.astype(np.uint8), (w0, h0), interpolation=cv2.INTER_NEAREST) > 0
        return m, float(scores[k])


# ---------------------------------------------------------------- geometry and weight
def clean(m: np.ndarray) -> np.ndarray:
    """Largest 4-connected component with holes filled."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    if n <= 1:
        return m.astype(bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
    return (filled | comp).astype(bool)


def feret_px(m: np.ndarray) -> float:
    ys, xs = np.nonzero(m)
    if len(xs) < 2:
        return 0.0
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.float32)).reshape(-1, 2)
    d = hull[:, None, :] - hull[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max())


def feret_min_px(m: np.ndarray) -> float:
    """Minimum caliper width over the convex hull of the pixel corners (same as sv/shape.py)."""
    ys, xs = np.nonzero(m)
    corners = np.concatenate([np.column_stack([xs + dx, ys + dy]) for dx in (0, 1) for dy in (0, 1)])
    h = cv2.convexHull(corners.astype(np.float32)).reshape(-1, 2).astype(float)
    e = np.roll(h, -1, axis=0) - h
    n = np.column_stack([-e[:, 1], e[:, 0]]) / np.linalg.norm(e, axis=1, keepdims=True)
    proj = h @ n.T
    return float((proj.max(0) - proj.min(0)).min())


def descriptors_px(m: np.ndarray) -> dict:
    """The 15 pixel descriptors of sv/shape.py (scikit-image regionprops), on an already cleaned mask."""
    from skimage.measure import regionprops
    p = regionprops(m.astype(np.uint8))[0]
    d = {"area_px": float(p.area), "perimeter_px": float(p.perimeter),
         "feret_max_px": float(p.feret_diameter_max), "feret_min_px": feret_min_px(m),
         "axis_major_px": float(p.axis_major_length), "axis_minor_px": float(p.axis_minor_length),
         "solidity": float(p.solidity), "extent": float(p.extent)}
    for i, h in enumerate(np.asarray(p.moments_hu, float), 1):
        d[f"hu{i}"] = float(-np.sign(h) * np.log10(abs(h))) if h != 0 else 0.0
    return d


class WeightModel:
    """weight_svr_px.json (SVR-RBF, evaluated from its exported numbers) or allometry.json."""

    def __init__(self, path: str, features: str = "length+area"):
        d = json.loads(Path(path).read_text())
        if "numeric" in d:
            self.kind, self.features, nm = "svr_px", d["features"], d["numeric"]
            self.x_mean, self.x_scale = np.array(nm["x_mean"]), np.array(nm["x_scale"])
            self.sv, self.coef = np.array(nm["support_vectors"]), np.array(nm["dual_coef"])
            self.gamma, self.b, self.y_mean, self.y_scale = nm["gamma"], nm["intercept"], nm["y_mean"], nm["y_scale"]
        else:
            self.kind, self.allo = "allometry", d["models"][features]
        self.px_per_cm_default = float(d.get("px_per_cm_default", 26.402))

    def weight(self, m: np.ndarray, area_cm2: float, length_cm: float) -> float:
        if self.kind == "svr_px":
            d = descriptors_px(m)
            z = (np.array([d[f] for f in self.features]) - self.x_mean) / self.x_scale
            k = np.exp(-self.gamma * ((self.sv - z) ** 2).sum(1))
            return float(self.y_mean + self.y_scale * (k @ self.coef + self.b))
        a = self.allo
        x = (np.array([1.0, np.log(area_cm2)]) if a["features"] == "area"
             else np.array([1.0, np.log(length_cm), np.log(area_cm2)]))
        return float(np.exp(x @ np.array(a["coef"])) * a["smear"])


def weight_from_mask(m: np.ndarray, px_per_cm: float, model: WeightModel) -> dict:
    m = clean(m)
    area_cm2 = float(m.sum()) / px_per_cm ** 2
    length_cm = feret_px(m) / px_per_cm
    return {"area_cm2": area_cm2, "length_cm": length_cm, "weight_g": model.weight(m, area_cm2, length_cm)}


# ---------------------------------------------------------------- memory
def peak_rss_mb() -> float:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        if hasattr(mi, "peak_wset"):
            return mi.peak_wset / 2 ** 20
    except ImportError:
        pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2 ** 20 if sys.platform == "darwin" else r / 1024
    except Exception:
        return float("nan")


def cpu_name() -> str:
    try:
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo"):
                if line.lower().startswith(("model name", "model")):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--weight-model", required=True, help="weight_svr_px.json (demo) or allometry.json")
    ap.add_argument("--images", required=True, help="folder of images, or a .txt list of paths")
    ap.add_argument("--labels", help="CSV with file,px_per_cm,weight_g (optional)")
    ap.add_argument("--px-per-cm", type=float, help="scale for every image (overrides --labels)")
    ap.add_argument("--features", default="length+area", choices=["area", "length+area"])
    ap.add_argument("--runtime", default="onnxruntime", choices=["onnxruntime", "openvino"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", help="per-image CSV")
    ap.add_argument("--summary", help="append a JSON summary line to this file")
    args = ap.parse_args()

    model = WeightModel(args.weight_model, args.features)
    src = Path(args.images)
    files = ([Path(l.strip()) for l in src.read_text().splitlines() if l.strip()] if src.is_file()
             else sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")))
    labels = {}
    if args.labels:
        with open(args.labels, newline="") as f:
            for row in csv.DictReader(f):
                labels[row["file"]] = row
    imgs = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in files]

    def scale_for(p: Path) -> float:
        if args.px_per_cm:
            return args.px_per_cm
        if p.name in labels:
            return float(labels[p.name]["px_per_cm"])
        return model.px_per_cm_default

    net = ShrimpONNX(args.model, args.threads, args.runtime)

    def chain(i):
        m, s = net.segment(imgs[i])
        if m is None:
            return None, s
        return weight_from_mask(m, scale_for(files[i]), model), s

    for i in range(args.warmup):
        chain(i % len(imgs))
    times, results = [], {}
    for j in range(args.n):
        i = j % len(imgs)
        t0 = time.perf_counter()
        r, s = chain(i)
        times.append((time.perf_counter() - t0) * 1000)
        results[i] = (r, s)
    t = np.array(times)
    rows = []
    for i, (r, s) in sorted(results.items()):
        lab = labels.get(files[i].name, {})
        rows.append({"file": files[i].name, "score": s,
                     "weight_g": r["weight_g"] if r else "", "length_cm": r["length_cm"] if r else "",
                     "area_cm2": r["area_cm2"] if r else "", "true_weight_g": lab.get("weight_g", "")})
    if args.out:
        with open(args.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    errs = [abs(float(r["weight_g"]) - float(r["true_weight_g"])) for r in rows
            if r["weight_g"] != "" and r["true_weight_g"] != ""]
    summary = {
        "model": Path(args.model).name, "weight_model": model.kind, "runtime": args.runtime, "threads": args.threads,
        "model_mb": os.path.getsize(args.model) / 2 ** 20, "n_timed": args.n, "n_images": len(imgs),
        "median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
        "fps": 1000.0 / float(np.median(t)), "peak_mem_mb": peak_rss_mb(),
        "mae_g": float(np.mean(errs)) if errs else None, "n_mae": len(errs),
        "cpu": cpu_name(), "python": platform.python_version(),
    }
    print(json.dumps(summary, indent=2))
    if args.summary:
        with open(args.summary, "a") as f:
            f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
