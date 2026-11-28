"""assets/stage3_latency.png: median ms per image for each variant in each repetition of the session.

Each row is one variant; the two dots are the medians of the two complete repetitions (same session) and
the line between them is their range. The label gives that range and the in-sample MAE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COL = {"yolo26n-seg": "#2a78d6", "yolo26s-seg": "#eb6834"}
MARK = {"yolo26n-seg": "o", "yolo26s-seg": "s"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def main(csv="bench.csv"):
    B = pd.read_csv(ROOT / "stage3_edge" / csv)
    env = json.loads((ROOT / "stage3_edge" / csv.replace("bench", "environment").replace(".csv", ".json")).read_text())
    order = list(dict.fromkeys(B.variant))
    reps = sorted(B.rep.unique())
    fig, ax = plt.subplots(figsize=(10.5, 6.4), dpi=150)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    xmax = B.median_ms.max() * 1.75
    for j, (model, g) in enumerate(B.groupby("model", sort=False)):
        for variant, v in g.groupby("variant", sort=False):
            y = order.index(variant) + (j - 0.5) * 0.36
            lo, hi = v.median_ms.min(), v.median_ms.max()
            ax.plot([lo, hi], [y, y], color=COL[model], lw=2, zorder=3, solid_capstyle="round")
            ax.scatter(v.median_ms, [y] * len(v), s=46, marker=MARK[model], color=COL[model], edgecolor=SURF,
                       linewidth=1.5, zorder=4, label=model if variant == order[0] else None)
            ax.text(hi + xmax * 0.015, y, f"{lo:.0f}–{hi:.0f} ms · MAE {v.mae_g_in_sample.mean():.2f} g",
                    va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, color=INK, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Milliseconds per image, photo in memory → weight in grams\n"
                  "(median of 100 runs; one dot per repetition)", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title(f"Same 89 photos, {len(reps)} complete repetitions in one session. Weight model: SVR on 15 pixel "
                 f"descriptors.\nCPU: {env['cpu']} · GPU: {env['gpu']}\n"
                 "MAE is in-sample (final models) and only compares variants; held-out error is in stage 2.",
                 fontsize=9.5, color=INK2, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "stage3_latency.png", facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
