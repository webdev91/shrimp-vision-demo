"""Local web demo: upload a shrimp photo, get the estimated weight. Runs on CPU, local only.

    python stage2_weight/app.py      # then open http://127.0.0.1:7860
"""
from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sv.pipeline import WEIGHTS, TorchSegmenter, draw, estimate, load_calibration, resolve_scale  # noqa: E402

CAL = load_calibration()
SEG = {s: TorchSegmenter(WEIGHTS / f"yolo26{s}-seg_shrimp.pt", device="cpu") for s in ("n", "s")}


def run(img: np.ndarray, px_per_cm: float, size: str):
    if img is None:
        return None, "Upload a photo first."
    px, note = resolve_scale(CAL, px_per_cm)
    mask, conf = SEG[size](img)
    if mask is None:
        return draw(img, None, None, note), "No shrimp detected."
    est = estimate(mask, px, CAL, "svr_px")
    txt = (f"**Estimated weight: {est['weight_g']:.1f} g**  \n"
           f"Length {est['length_cm']:.2f} cm · area {est['area_cm2']:.2f} cm² · "
           f"detection confidence {conf:.2f} · scale {note}  \n"
           f"Weight model: SVR on pixel descriptors (the scale changes length and area, not the weight).")
    return draw(img, mask, est, note), txt


EXAMPLES = sorted(str(p) for p in (Path(__file__).resolve().parents[1] / "assets" / "samples").glob("*.png"))

with gr.Blocks(title="Shrimp photo to weight") as demo:
    gr.Markdown("## Shrimp photo → estimated weight\nOne whiteleg shrimp, top view, photographed like the "
                "public dataset. Segmentation (YOLO-seg) → 15 mask descriptors in pixels → "
                "weight (SVR). The silhouette-weight relation is specific to each camera set-up: "
                "a new installation needs its own calibration.")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Photo")
            scale = gr.Number(value=CAL["px_per_cm_default"], label="Scale (px/cm; length and area only)")
            size = gr.Radio(["n", "s"], value="n", label="Segmenter size")
            btn = gr.Button("Estimate weight", variant="primary")
        with gr.Column():
            out = gr.Image(type="numpy", label="Result")
            txt = gr.Markdown()
    btn.click(run, [inp, scale, size], [out, txt])
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=inp)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
