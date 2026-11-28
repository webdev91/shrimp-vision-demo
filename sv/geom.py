"""Mask geometry: IoU, largest component, area and maximum Feret diameter."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def missed_fraction(pred: np.ndarray, gt: np.ndarray) -> float:
    """Fraction of the manual mask that the prediction does not cover."""
    gt = gt.astype(bool)
    return float(np.logical_and(gt, ~pred.astype(bool)).sum() / max(gt.sum(), 1))


def largest_component(m: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(m)
    if n == 0:
        return m.astype(bool)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def clean(m: np.ndarray) -> np.ndarray:
    """Largest connected component with holes filled."""
    return ndimage.binary_fill_holes(largest_component(m))


def feret_px(m: np.ndarray) -> float:
    """Maximum distance between two pixel centres of the mask (via its convex hull)."""
    ys, xs = np.nonzero(m)
    if len(xs) < 2:
        return 0.0
    pts = np.column_stack([xs, ys]).astype(float)
    try:
        hull = pts[ConvexHull(pts).vertices]
    except Exception:
        hull = pts
    return float(pdist(hull).max())


def feret_endpoints(m: np.ndarray):
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs, ys]).astype(float)
    hull = pts[ConvexHull(pts).vertices]
    d = np.linalg.norm(hull[:, None] - hull[None], axis=-1)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    return hull[i], hull[j]


def measure(m: np.ndarray, px_per_cm: float) -> dict:
    m = clean(m)
    area_px = float(m.sum())
    f = feret_px(m)
    return {"area_px": area_px, "feret_px": f,
            "area_cm2": area_px / px_per_cm ** 2, "length_cm": f / px_per_cm}


def interior_point(m: np.ndarray):
    """Centroid of the mask; if it falls outside, the interior point farthest from the border."""
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean(), ys.mean()
    ix, iy = int(round(cx)), int(round(cy))
    if m[iy, ix]:
        return (cx, cy), "centroid"
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return (float(x), float(y)), "farthest_from_border"
