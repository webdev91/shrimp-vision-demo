"""Stage 1 figures: 3x4 gallery (6 highest-IoU, 6 lowest-IoU, chosen by IoU) and a short animation
(media/sam2_demo.gif and .mp4, not tracked by git).

    python stage1_sam2/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.data import ROOT, load_table, read_image, read_mask  # noqa: E402

HERE = Path(__file__).parent
MASKS = ROOT / "data" / "derived" / "sam2_masks" / "1pt"
GOOD = np.array([42, 120, 214])     # blue: SAM 2 mask
MISSED = np.array([235, 104, 52])   # orange: manual mask not covered by SAM 2


def overlay(img, pred, gt, alpha=0.45):
    out = img.astype(float).copy()
    out[pred] = (1 - alpha) * out[pred] + alpha * GOOD
    miss = gt & ~pred
    out[miss] = (1 - alpha) * out[miss] + alpha * MISSED
    out = out.astype(np.uint8)
    cnt, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnt, -1, (255, 255, 255), 1)
    return out


def pick(res):
    s = res.sort_values("iou", ascending=False)
    return s.head(6), s.tail(6).iloc[::-1]


def grid(res, tab):
    best, worst = pick(res)
    fig, axes = plt.subplots(3, 4, figsize=(16, 9.6), dpi=110)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (_, r), kind in zip(axes.flat, list(best.iterrows()) + list(worst.iterrows()),
                                ["works"] * 6 + ["fails"] * 6):
        t = tab.set_index("id").loc[r.id]
        img, gt = read_image(t.image), read_mask(t.mask_full)
        pred = np.array(Image.open(MASKS / f"{r.id}.png")) > 127
        ax.imshow(overlay(img, pred, gt))
        x, y = map(float, r.points_xy.split(";")[0].split(","))
        ax.plot(x, y, marker="*", ms=14, mfc="#eda100", mec="black", mew=1)
        ax.set_title(f"{'Top-6' if kind == 'works' else 'Bottom-6'} · IoU {r.iou:.2f} · {t.group}",
                     fontsize=11, color="#0b0b0b", loc="left")
        ax.axis("off")
    fig.suptitle("Top-6 and bottom-6 of 89 by IoU. SAM 2.1 (no fine-tuning), one simulated click (star). Blue: SAM 2 mask. "
                 "Orange: manual mask SAM 2 missed. White line: manual outline.",
                 fontsize=12, color="#52514e", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(ROOT / "assets" / "stage1_grid.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def font(size):
    for f in ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def frame(img, caption, W=1080):
    h = int(img.shape[0] * W / img.shape[1])
    big = cv2.resize(img, (W, h), interpolation=cv2.INTER_NEAREST)  # display only; analysis is native
    canvas = Image.new("RGB", (W, h + 70), (252, 252, 251))
    canvas.paste(Image.fromarray(big), (0, 0))
    d = ImageDraw.Draw(canvas)
    d.text((16, h + 16), caption, fill=(11, 11, 11), font=font(30))
    return np.array(canvas)


def star(img, x, y):
    out = img.copy()
    cv2.drawMarker(out, (int(x), int(y)), (0, 0, 0), cv2.MARKER_STAR, 26, 5)
    cv2.drawMarker(out, (int(x), int(y)), (237, 161, 0), cv2.MARKER_STAR, 22, 3)
    return out


def animation(res, tab, fps=10):
    best, worst = pick(res)
    order = [best.iloc[0], worst.iloc[0], best.iloc[2], worst.iloc[1], best.iloc[4], worst.iloc[2]]
    frames = []
    for r in order:
        t = tab.set_index("id").loc[r.id]
        img, gt = read_image(t.image), read_mask(t.mask_full)
        pred = np.array(Image.open(MASKS / f"{r.id}.png")) > 127
        x, y = map(float, r.points_xy.split(";")[0].split(","))
        cap_end = f"{'High' if r.iou >= res.iou.median() else 'Low'} IoU: {r.iou:.2f} vs manual mask"
        seq = ([frame(img, "Photo, never seen by the model")] * 4
               + [frame(star(img, x, y), "One simulated click")] * 4
               + [frame(star(overlay(img, pred, gt), x, y), cap_end)] * 14)
        frames += seq
    out = ROOT / "media"  # not tracked by git
    out.mkdir(exist_ok=True)
    imageio.mimsave(out / "sam2_demo.mp4", frames, fps=fps, codec="libx264", quality=8,
                    macro_block_size=8)
    # GIF: same frames, palette-quantised to keep it small
    pil = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    pil[0].save(out / "sam2_demo.gif", save_all=True, append_images=pil[1:],
                duration=int(1000 / fps), loop=0, optimize=True)
    return len(frames) / fps


def main():
    res = pd.read_csv(HERE / "results.csv")
    tab = load_table()
    grid(res, tab)
    secs = animation(res, tab)
    for p in (ROOT / "media").glob("sam2_demo.*"):
        print(p.name, f"{p.stat().st_size / 1e6:.2f} MB", f"{secs:.1f} s")


if __name__ == "__main__":
    main()
