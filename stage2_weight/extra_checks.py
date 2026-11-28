"""Extra numbers quoted in RESULTADO.md for the demo model (SVR px), from predictions_regressors.csv.

    python stage2_weight/extra_checks.py   -> stage2_weight/extra_checks.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_regressors import paired_diff_ci  # noqa: E402

HERE = Path(__file__).parent


def main():
    P = pd.read_csv(HERE / "predictions_regressors.csv")
    E = P.pivot_table(index="id", columns=["mask_source", "estimator"], values="err_g")
    grp = P.drop_duplicates("id").set_index("id").group.reindex(E.index)
    rows = []
    pairs = [("svr_px yolo_n - rf_px yolo_n", ("yolo_n", "svr_px"), ("yolo_n", "rf_px")),
             ("svr_px yolo_n - svr_px manual", ("yolo_n", "svr_px"), ("manual", "svr_px")),
             ("svr_px yolo_n - svr_cm yolo_n", ("yolo_n", "svr_px"), ("yolo_n", "svr_cm"))]
    for name, a, b in pairs:
        for sub in ("all", "adult", "juvenile"):
            m = slice(None) if sub == "all" else (grp == sub).to_numpy()
            d, lo, hi, v = paired_diff_ci(E[a].to_numpy()[m], E[b].to_numpy()[m])
            rows.append({"check": name, "subset": sub, "value": d, "lo": lo, "hi": hi, "note": v})
    for src in ("yolo_n", "manual"):
        s = P[(P.mask_source == src) & (P.estimator == "svr_px")]
        rows.append({"check": f"svr_px {src} max estimate, juveniles", "subset": "juvenile",
                     "value": s[s.group == "juvenile"].w_pred.max()})
        rows.append({"check": f"svr_px {src} min estimate, adults", "subset": "adult",
                     "value": s[s.group == "adult"].w_pred.min()})
        for g, t in s.groupby("group"):
            rows.append({"check": f"svr_px {src} pearson r", "subset": g,
                         "value": np.corrcoef(t.w_pred, t.weight_g)[0, 1]})
            rows.append({"check": f"svr_px {src} mean error (bias)", "subset": g, "value": t.err_g.mean()})
    s = P[(P.mask_source == "manual") & (P.estimator == "group_mean")]
    rows.append({"check": "scale weight max, juveniles", "subset": "juvenile", "value": s[s.group == "juvenile"].weight_g.max()})
    rows.append({"check": "scale weight min, adults", "subset": "adult", "value": s[s.group == "adult"].weight_g.min()})
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "extra_checks.csv", index=False, float_format="%.3f")
    print(R.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
