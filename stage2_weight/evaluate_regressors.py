"""Mask descriptors -> weight: random forest and SVR-RBF against the log-log allometry (CPU only).

    python stage2_weight/evaluate_regressors.py   (needs stage2_weight/features.csv)

Same 5 folds as the rest of stage 2. In each fold every model (allometry, forest, SVR; descriptors in px
or in cm) is fitted ONLY on the training animals' manual masks, hyper-parameters chosen by an inner
5-fold grid search on those same animals. Each model is then applied to the test animals' masks:
held-out YOLO26n-seg, held-out YOLO26s-seg, and manual (reference).

Writes
  predictions_regressors.csv : one row per animal x mask source x estimator
  metrics_regressors.csv     : MAE [95 % CI] global / adults / juveniles, and paired difference in
                               absolute error against the size-group mean and against the allometry
  regressor_params.csv       : hyper-parameters chosen in each fold
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.shape import CM_FEATURES, PX_FEATURES  # noqa: E402
from sv.weight import bootstrap_ci, fit_allometry  # noqa: E402

HERE = Path(__file__).parent
SOURCES = ["yolo_n", "yolo_s", "manual"]
FEATS = {"px": PX_FEATURES, "cm": CM_FEATURES}
N_BOOT = 10_000


def make_search(kind: str, seed: int = 0) -> GridSearchCV:
    inner = KFold(5, shuffle=True, random_state=seed)
    if kind == "rf":
        est = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=1)
        grid = {"max_features": [1.0, 0.33, "sqrt"], "min_samples_leaf": [1, 3, 5]}
    else:
        est = TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR(kernel="rbf")),
                                         transformer=StandardScaler())
        grid = {"regressor__svr__C": [1, 10, 100, 1000], "regressor__svr__gamma": ["scale", 0.01, 0.03, 0.1],
                "regressor__svr__epsilon": [0.01, 0.05, 0.1]}
    return GridSearchCV(est, grid, cv=inner, scoring="neg_mean_absolute_error", n_jobs=4)


def fit_regressor(kind: str, unit: str, train: pd.DataFrame) -> GridSearchCV:
    return make_search(kind).fit(train[FEATS[unit]].to_numpy(), train.weight_g.to_numpy())


def paired_diff_ci(err_a, err_b, n_boot=N_BOOT, seed=0):
    """Mean of |err_a| - |err_b| per animal, percentile 95 % bootstrap over animals."""
    d = np.abs(np.asarray(err_a, float)) - np.abs(np.asarray(err_b, float))
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    b = d[idx].mean(1)
    lo, hi = np.percentile(b, 2.5), np.percentile(b, 97.5)
    verdict = "lower error" if hi < 0 else "higher error" if lo > 0 else "not distinguishable"
    return float(d.mean()), float(lo), float(hi), verdict


def main():
    F = pd.read_csv(HERE / "features.csv")
    man = F[F.source == "manual"].set_index("id")
    preds, params = [], []
    for k in range(5):
        tr = man[man.fold != k]
        allo = fit_allometry("length+area", tr.allo_area_cm2, tr.allo_length_cm, tr.weight_g)
        gmean = tr.groupby("group").weight_g.mean()
        models = {}
        for kind in ("rf", "svr"):
            for unit in ("px", "cm"):
                s = fit_regressor(kind, unit, tr)
                models[f"{kind}_{unit}"] = s.best_estimator_
                params.append({"fold": k, "model": f"{kind}_{unit}", "inner_cv_mae_g": -s.best_score_,
                               **{p.split("__")[-1]: v for p, v in s.best_params_.items()}})
        for src in SOURCES:
            te = F[(F.source == src) & (F.fold == k)]
            est = {"allometry": allo.predict(te.allo_area_cm2, te.allo_length_cm),
                   "group_mean": te.group.map(gmean).to_numpy(),
                   "global_mean": np.full(len(te), tr.weight_g.mean())}
            for name, m in models.items():
                est[name] = m.predict(te[FEATS[name.split("_")[1]]].to_numpy())
            for name, w in est.items():
                preds.append(pd.DataFrame({"mask_source": src, "estimator": name, "fold": k, "id": te.id.values,
                                           "base": te.base.values, "group": te.group.values,
                                           "weight_g": te.weight_g.values, "w_pred": w}))
        print("fold", k, "done", flush=True)
    P = pd.concat(preds, ignore_index=True)
    P["err_g"] = P.w_pred - P.weight_g
    P.to_csv(HERE / "predictions_regressors.csv", index=False, float_format="%.4f")
    pd.DataFrame(params).to_csv(HERE / "regressor_params.csv", index=False, float_format="%.3f")

    rows = []
    for src in SOURCES:
        W = P[P.mask_source == src].pivot(index="id", columns="estimator", values="err_g")
        info = P[(P.mask_source == src) & (P.estimator == "group_mean")].set_index("id")[["group", "weight_g"]]
        W = W.join(info)
        for name in ["allometry", "rf_px", "rf_cm", "svr_px", "svr_cm", "group_mean", "global_mean"]:
            for subset in ("all", "adult", "juvenile"):
                s = W if subset == "all" else W[W.group == subset]
                ci = bootstrap_ci(np.abs(s[name]), s.weight_g, n_boot=N_BOOT)
                r = {"mask_source": src, "estimator": name, "subset": subset, **ci,
                     "bias_g": float(s[name].mean())}
                for ref in ("group_mean", "allometry"):
                    if name != ref and name != "global_mean":
                        d, lo, hi, v = paired_diff_ci(s[name], s[ref])
                        r.update({f"diff_vs_{ref}_g": d, f"diff_vs_{ref}_lo": lo, f"diff_vs_{ref}_hi": hi,
                                  f"verdict_vs_{ref}": v})
                rows.append(r)
    M = pd.DataFrame(rows)
    M.to_csv(HERE / "metrics_regressors.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    cols = ["mask_source", "estimator", "subset", "mae_g", "mae_lo", "mae_hi", "rel_pct",
            "diff_vs_group_mean_g", "diff_vs_group_mean_lo", "diff_vs_group_mean_hi", "verdict_vs_group_mean",
            "diff_vs_allometry_g", "diff_vs_allometry_lo", "diff_vs_allometry_hi", "verdict_vs_allometry"]
    print(M[cols].to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
