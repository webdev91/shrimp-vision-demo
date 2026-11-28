"""Standard mask descriptors (scikit-image regionprops) in pixels and in cm.

Size descriptors: area, perimeter, maximum and minimum Feret diameter, major and minor axis of the
equivalent ellipse. Shape descriptors (no units, identical in both sets): solidity, extent and the 7 Hu
moments (log-scaled as -sign(h)·log10|h|, the usual way to bring them to comparable ranges).

The mask is cleaned first exactly as in the rest of the repo: largest connected component, holes filled.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from skimage.measure import regionprops

from sv.geom import clean

SIZE_1D = ["perimeter", "feret_max", "feret_min", "axis_major", "axis_minor"]  # lengths
SHAPE = ["solidity", "extent"] + [f"hu{i}" for i in range(1, 8)]
PX_FEATURES = ["area_px"] + [f"{s}_px" for s in SIZE_1D] + SHAPE
CM_FEATURES = ["area_cm2"] + [f"{s}_cm" for s in SIZE_1D] + SHAPE


def feret_min_px(m: np.ndarray) -> float:
    """Minimum caliper width of the pixelated shape: convex hull of the pixel corners, rotating calipers
    (the minimum width is attained with one side flush against a hull edge)."""
    ys, xs = np.nonzero(m)
    corners = np.concatenate([np.column_stack([xs + dx, ys + dy]) for dx in (0, 1) for dy in (0, 1)]).astype(float)
    h = corners[ConvexHull(corners).vertices]
    e = np.roll(h, -1, axis=0) - h
    n = np.column_stack([-e[:, 1], e[:, 0]]) / np.linalg.norm(e, axis=1, keepdims=True)
    proj = h @ n.T  # (points, edges)
    return float((proj.max(0) - proj.min(0)).min())


def descriptors(mask: np.ndarray, px_per_cm: float) -> dict:
    m = clean(mask).astype(np.uint8)
    p = regionprops(m)[0]
    hu = np.asarray(p.moments_hu, float)
    d = {
        "area_px": float(p.area),
        "perimeter_px": float(p.perimeter),
        "feret_max_px": float(p.feret_diameter_max),
        "feret_min_px": feret_min_px(m),
        "axis_major_px": float(p.axis_major_length),
        "axis_minor_px": float(p.axis_minor_length),
        "solidity": float(p.solidity),
        "extent": float(p.extent),
    }
    for i, h in enumerate(hu, 1):
        d[f"hu{i}"] = float(-np.sign(h) * np.log10(abs(h))) if h != 0 else 0.0
    d["area_cm2"] = d["area_px"] / px_per_cm ** 2
    for s in SIZE_1D:
        d[f"{s}_cm"] = d[f"{s}_px"] / px_per_cm
    return d
