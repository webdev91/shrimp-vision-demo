"""Allometric weight model and error metrics for stage 2."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class Allometry:
    """log(W) = b0 + b1 log(A)            (features='area')
       log(W) = b0 + b1 log(L) + b2 log(A) (features='length+area')
    Back-transformed with Duan's smearing factor estimated on the training residuals."""
    features: str
    coef: list
    smear: float

    def X(self, area_cm2, length_cm):
        a = np.log(np.asarray(area_cm2, float))
        if self.features == "area":
            return np.column_stack([np.ones_like(a), a])
        l_ = np.log(np.asarray(length_cm, float))
        return np.column_stack([np.ones_like(a), l_, a])

    def predict(self, area_cm2, length_cm):
        return np.exp(self.X(area_cm2, length_cm) @ np.asarray(self.coef)) * self.smear

    def to_json(self):
        return json.dumps(asdict(self))

    @staticmethod
    def from_dict(d):
        return Allometry(**d)


def fit_allometry(features, area_cm2, length_cm, weight_g) -> Allometry:
    m = Allometry(features, [], 1.0)
    X = m.X(area_cm2, length_cm)
    y = np.log(np.asarray(weight_g, float))
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    return Allometry(features, coef.tolist(), float(np.mean(np.exp(resid))))


def bootstrap_ci(err_abs, weight, n_boot=10_000, seed=0):
    """MAE (g) and mean relative error (%) with percentile 95 % bootstrap intervals over animals."""
    rng = np.random.default_rng(seed)
    e = np.asarray(err_abs, float)
    w = np.asarray(weight, float)
    rel = e / w
    idx = rng.integers(0, len(e), size=(n_boot, len(e)))
    mae_b = e[idx].mean(1)
    rel_b = rel[idx].mean(1)
    return {
        "n": len(e),
        "mae_g": e.mean(), "mae_lo": np.percentile(mae_b, 2.5), "mae_hi": np.percentile(mae_b, 97.5),
        "rel_pct": 100 * rel.mean(), "rel_lo": 100 * np.percentile(rel_b, 2.5),
        "rel_hi": 100 * np.percentile(rel_b, 97.5),
    }
