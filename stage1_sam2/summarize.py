"""Median and quartiles of IoU, global and by size group; writes stage1_sam2/summary.csv."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent


def table(res: pd.DataFrame, label: str) -> pd.DataFrame:
    def stats(g):
        return pd.Series({"n": len(g), "iou_q1": g.iou.quantile(.25), "iou_median": g.iou.median(),
                          "iou_q3": g.iou.quantile(.75), "missed_median": g.missed_frac.median(),
                          "excess_median": g.excess_frac.median(),
                          "n_iou_below_0.8": int((g.iou < 0.8).sum())})
    rows = [stats(res).rename("all")]
    rows += [stats(g).rename(k) for k, g in res.groupby("group")]
    out = pd.DataFrame(rows)
    out.index.name = "subset"
    out.insert(0, "prompt", label)
    return out


def main():
    parts = [table(pd.read_csv(HERE / "results.csv"), "1 point")]
    if (HERE / "results_2pt.csv").exists():
        parts.append(table(pd.read_csv(HERE / "results_2pt.csv"), "2 points"))
    out = pd.concat(parts)
    out.to_csv(HERE / "summary.csv", float_format="%.3f")
    print(out.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
