"""Fit the demo weight models on all 89 manual masks and save them with a default px/cm scale.

    python stage2_weight/fit_final.py
      -> stage2_weight/weights/allometry.json      log-log allometry (baseline)
      -> stage2_weight/weights/weight_svr_px.joblib SVR-RBF on pixel descriptors (used by predict.py / app.py)
      -> stage2_weight/weights/weight_svr_px.json   its descriptors, hyper-parameters, versions and the
                                                    fitted numbers (scalers, support vectors) as plain JSON,
                                                    so stage 3 can evaluate it with NumPy, without a pickle

The SVR is the model chosen by the cross-validation in evaluate_regressors.py (lowest held-out MAE with
YOLO26n-seg masks). Its hyper-parameters are chosen here by the same inner 5-fold grid search, now on
all 89 animals. The .joblib file is a pickle: load it only from a copy you produced yourself.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_regressors import make_search  # noqa: E402
from sv.data import ROOT, load_table, read_mask  # noqa: E402
from sv.geom import measure  # noqa: E402
from sv.shape import PX_FEATURES, descriptors  # noqa: E402
from sv.weight import fit_allometry  # noqa: E402

W = ROOT / "stage2_weight" / "weights"
W.mkdir(exist_ok=True)
df = load_table()
masks = [read_mask(r.mask_full) for r in df.itertuples()]
ms = [measure(m, r.px_per_cm) for m, r in zip(masks, df.itertuples())]
area = [m["area_cm2"] for m in ms]
length = [m["length_cm"] for m in ms]
models = {f: json.loads(fit_allometry(f, area, length, df.weight_g).to_json()) for f in ("area", "length+area")}
out = {
    "fitted_on": "manual full-body masks of the 89 animals",
    "px_per_cm_default": round(float(np.median(df.px_per_cm.unique())), 3),
    "px_per_cm_default_note": "median of the px/cm values published with the dataset; used only when no scale is given",
    "models": models,
}
(W / "allometry.json").write_text(json.dumps(out, indent=2))

X = pd.DataFrame([descriptors(m, r.px_per_cm) for m, r in zip(masks, df.itertuples())])[PX_FEATURES]
s = make_search("svr").fit(X.to_numpy(), df.weight_g.to_numpy())
joblib.dump(s.best_estimator_, W / "weight_svr_px.joblib")
meta = {"model": "SVR-RBF (standardised descriptors and weight)", "features": PX_FEATURES,
        "fitted_on": "manual full-body masks of the 89 animals",
        "best_params": {k.split("__")[-1]: v for k, v in s.best_params_.items()},
        "inner_cv_mae_g": round(-s.best_score_, 3), "scikit_learn": sklearn.__version__,
        "note": "pixel descriptors: the weight does not use px/cm; the silhouette-weight relation is specific "
                "to each camera set-up, so a new installation needs its own calibration"}
ttr = s.best_estimator_
xs, svr, ys = ttr.regressor_.named_steps["standardscaler"], ttr.regressor_.named_steps["svr"], ttr.transformer_
meta["numeric"] = {
    "formula": "w = y_mean + y_scale * (sum_i dual_coef_i * exp(-gamma * |z - sv_i|^2) + intercept), "
               "z = (x - x_mean) / x_scale, x = features in the order above",
    "x_mean": xs.mean_.tolist(), "x_scale": xs.scale_.tolist(), "gamma": float(svr._gamma),
    "support_vectors": svr.support_vectors_.tolist(), "dual_coef": svr.dual_coef_[0].tolist(),
    "intercept": float(svr.intercept_[0]), "y_mean": float(ys.mean_[0]), "y_scale": float(ys.scale_[0])}
# check: the plain-NumPy formula reproduces scikit-learn on the 89 training masks
nm = meta["numeric"]
z = (X.to_numpy() - np.array(nm["x_mean"])) / np.array(nm["x_scale"])
k = np.exp(-nm["gamma"] * ((z[:, None, :] - np.array(nm["support_vectors"])[None]) ** 2).sum(-1))
w_np = nm["y_mean"] + nm["y_scale"] * (k @ np.array(nm["dual_coef"]) + nm["intercept"])
nm["max_abs_diff_vs_sklearn_g"] = float(np.abs(w_np - ttr.predict(X.to_numpy())).max())
assert nm["max_abs_diff_vs_sklearn_g"] < 1e-9, nm["max_abs_diff_vs_sklearn_g"]
(W / "weight_svr_px.json").write_text(json.dumps(meta, indent=2))
print(json.dumps({k: v for k, v in meta.items() if k != "numeric"}, indent=2), len(nm["dual_coef"]), "support vectors,", "numpy vs sklearn", nm["max_abs_diff_vs_sklearn_g"])
