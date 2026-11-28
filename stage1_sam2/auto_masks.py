"""Gallery only: SAM 2.1 automatic mask generator, no click at all.

    python stage1_sam2/auto_masks.py   -> assets/stage1_auto_gallery.png

Eight animals, chosen by a fixed rule (not by hand). Every mask SAM 2
proposes is drawn in a different colour; the white line is the manual outline. This is a gallery, not an
evaluation. To check what the picture shows, stage1_sam2/auto_gallery.csv records, per photo, the IoU of
the best-matching proposal against the manual mask.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.data import ROOT, load_table, read_image, read_mask  # noqa: E402
from sv.thermal import cool_down, wait_for_free_gpu  # noqa: E402

CKPT = ROOT / "checkpoints" / "sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def main():
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    wait_for_free_gpu()
    cool_down()
    gen = SAM2AutomaticMaskGenerator(build_sam2(CFG, str(CKPT), device="cuda"), points_per_side=32,
                                     pred_iou_thresh=0.8, stability_score_thresh=0.92, min_mask_region_area=50)
    df = load_table().sort_values("id").reset_index(drop=True)
    pick = []
    for b in ["DB1", "DB2", "DB3", "DB4", "DB5"]:
        s = df[df.base == b]
        pick.append(s.iloc[len(s) // 3])
        if b in ("DB2", "DB3", "DB5"):
            pick.append(s.iloc[2 * len(s) // 3])
    rng = np.random.default_rng(0)
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.6), dpi=110)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, r in zip(axes.flat, pick):
        img = read_image(r.image)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            masks = gen.generate(img)
        gt = read_mask(r.mask_full)
        best = max((float(np.logical_and(m["segmentation"], gt).sum() / np.logical_or(m["segmentation"], gt).sum())
                    for m in masks), default=0.0)
        rows.append({"id": r.id, "group": r.group, "n_proposals": len(masks),
                     "best_proposal_iou": best})
        out = img.astype(float)
        for m in sorted(masks, key=lambda d: -d["area"]):
            col = rng.integers(40, 255, 3)
            seg = m["segmentation"]
            out[seg] = 0.5 * out[seg] + 0.5 * col
        out = out.astype(np.uint8)
        cnt, _ = cv2.findContours(read_mask(r.mask_full).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnt, -1, (255, 255, 255), 1)
        ax.imshow(out)
        ax.set_title(f"{r.group} · {len(masks)} mask{'s' if len(masks) != 1 else ''} proposed", fontsize=10.5, color="#0b0b0b", loc="left")
        ax.axis("off")
    fig.suptitle("SAM 2.1 automatic mask generator, no click (gallery only, no score). "
                 "Each colour is one proposed mask; white line: manual outline.",
                 fontsize=11.5, color="#52514e", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ROOT / "assets" / "stage1_auto_gallery.png", facecolor=fig.get_facecolor())
    pd.DataFrame(rows).to_csv(Path(__file__).parent / "auto_gallery.csv", index=False, float_format="%.3f")
    print("saved assets/stage1_auto_gallery.png and stage1_sam2/auto_gallery.csv")


if __name__ == "__main__":
    main()
