"""Stage 2 figures.

    python stage2_weight/make_figures.py --size n

assets/stage2_scatter.png : scale weight vs estimated weight on the held-out folds, two panels with the
                            same axes: the log-log allometry (baseline) and the SVR on pixel descriptors
                            (the demo's model). Colour and marker = size group.
assets/stage2_examples.png: 8 outputs of the predict.py drawing, each made by the fold model that did NOT
                            see that animal (CPU), with that fold's SVR (fitted on its training animals).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_regressors import make_search  # noqa: E402
from sv.data import ROOT, load_table  # noqa: E402
from sv.geom import measure  # noqa: E402
from sv.pipeline import TorchSegmenter, draw, read_rgb  # noqa: E402
from sv.shape import PX_FEATURES, descriptors  # noqa: E402

HERE = Path(__file__).parent
COL = {"adult": "#2a78d6", "juvenile": "#eb6834"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TITLES = {"allometry": "Baseline: log-log allometry (length + area, cm)",
          "svr_px": "Demo model: SVR on 15 mask descriptors (px)"}


def scatter(P, M, size):
    src = f"yolo_{size}"
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.6), dpi=150, sharex=True, sharey=True)
    fig.patch.set_facecolor(SURF)
    lim = (0, 46)
    for ax, est in zip(axes, ("allometry", "svr_px")):
        ax.set_facecolor(SURF)
        g = P[(P.mask_source == src) & (P.estimator == est)]
        ax.plot(lim, lim, color=INK2, lw=1, ls="--", zorder=1)
        for grp, marker in (("adult", "o"), ("juvenile", "s")):
            s = g[g.group == grp]
            m = M[(M.mask_source == src) & (M.estimator == est) & (M.subset == grp)].iloc[0]
            ax.scatter(s.weight_g, s.w_pred, s=44, marker=marker, color=COL[grp], edgecolor=SURF, linewidth=1.2,
                       zorder=3, label=f"{grp.capitalize()}s (n={len(s)}): MAE {m.mae_g:.2f} g "
                                       f"[{m.mae_lo:.2f}, {m.mae_hi:.2f}]")
        a = M[(M.mask_source == src) & (M.estimator == est) & (M.subset == "all")].iloc[0]
        ax.set_title(f"{TITLES[est]}\nAll 89: MAE {a.mae_g:.2f} g [{a.mae_lo:.2f}, {a.mae_hi:.2f}], "
                     f"mean relative error {a.rel_pct:.1f} %", fontsize=10, color=INK, loc="left")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("Scale weight (g), resolution 0.5 g", color=INK)
        ax.grid(color=GRID, lw=0.8)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.tick_params(colors=INK2)
        ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
        ax.text(45, 1.5, "dashed line: estimate = scale", ha="right", fontsize=8.5, color=INK2)
    axes[0].set_ylabel("Weight estimated from the photo (g)", color=INK)
    gm = M[(M.mask_source == src) & (M.estimator == "group_mean") & (M.subset == "adult")].iloc[0]
    fig.suptitle(f"Held-out folds, 89 animals, YOLO26{size}-seg masks. Both models fitted only on each fold's "
                 f"training animals.\nReference: predicting the adult mean weight gives MAE {gm.mae_g:.2f} g "
                 f"on adults.", fontsize=10.5, color=INK2, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(ROOT / "assets" / "stage2_scatter.png", facecolor=SURF, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def examples(P, size):
    df = load_table()
    folds = pd.read_csv(ROOT / "splits" / "folds_5.csv")[["id", "fold"]]
    df = df.merge(folds, on="id")
    F = pd.read_csv(HERE / "features.csv")
    man = F[F.source == "manual"]
    g = P[(P.mask_source == f"yolo_{size}") & (P.estimator == "svr_px")]
    g = g.merge(df[["id", "image", "px_per_cm"]], on="id")
    # 8 animals: 4 adults, 4 juveniles, spread across the error range (rank-based, not hand-picked)
    g["abs_err"] = g.err_g.abs()
    pick = []
    for grp in ("adult", "juvenile"):
        s = g[g.group == grp].sort_values("abs_err").reset_index(drop=True)
        pick += [s.iloc[int(q * (len(s) - 1))] for q in (0.1, 0.4, 0.7, 0.95)]
    svr = {}
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), dpi=110)
    fig.patch.set_facecolor(SURF)
    for ax, r in zip(axes.flat, pick):
        k = int(r.fold)
        if k not in svr:
            tr = man[man.fold != k]
            svr[k] = make_search("svr").fit(tr[PX_FEATURES].to_numpy(), tr.weight_g.to_numpy()).best_estimator_
        seg = TorchSegmenter(ROOT / "runs" / "stage2" / f"{size}_fold{k}" / "weights" / "last.pt", device="cpu")
        img = read_rgb(r.image)
        m, _ = seg(img)
        d = descriptors(m, r.px_per_cm)
        est = {**measure(m, r.px_per_cm), "weight_g": float(svr[k].predict([[d[f] for f in PX_FEATURES]])[0])}
        ax.imshow(draw(img, m, est, f"{r.px_per_cm:.1f} px/cm"))
        ax.set_title(f"{r.group} · scale {r.weight_g:.1f} g · error {est['weight_g'] - r.weight_g:+.1f} g",
                     fontsize=10, color=INK, loc="left")
        ax.axis("off")
    fig.suptitle("Output of predict.py on 8 held-out animals (each processed by the fold model and SVR that never "
                 "saw it, on CPU). Chosen by rank of absolute error: 10th, 40th, 70th, 95th percentile per group.",
                 fontsize=11, color=INK2, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3.0)
    fig.savefig(ROOT / "assets" / "stage2_examples.png", facecolor=SURF)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="n")
    a = ap.parse_args()
    P = pd.read_csv(HERE / "predictions_regressors.csv")
    M = pd.read_csv(HERE / "metrics_regressors.csv")
    scatter(P, M, a.size)
    examples(P, a.size)


if __name__ == "__main__":
    main()
