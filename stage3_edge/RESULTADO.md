# Stage 3 — Running without a GPU

**Question.** Does the photo → weight pipeline run without a GPU, and how fast?

## Setup

- Models: the final stage-2 segmenters (YOLO26n-seg and YOLO26s-seg, trained on all 89 animals) and the
  demo's weight model, the **SVR on 15 pixel descriptors** (`weight_svr_px.json`, the same model that
  `predict.py` and `app.py` use; fitted on the 89 manual masks).
- Exported to ONNX at 480×640, the native photo size (opset 18, simplified). **Check against PyTorch**
  on 20 photos: IoU between the PyTorch mask and the ONNX mask = 1.000 on all 20, for both sizes
  (`onnx_check.csv`).
- INT8: ONNX Runtime static quantisation (QDQ, per-channel weights) of the backbone and neck
  convolutions, with the head kept in fp32, calibrated on 32 training photos. Mask IoU against PyTorch:
  median 0.983 (n) and 0.986 (s), minimum 0.935 and 0.924 (`onnx_check.csv`). A first attempt that
  quantised the whole graph returned no detections: the last output joins box coordinates (0–643),
  class scores (0–1) and mask coefficients, and one INT8 scale for all of them rounded every score to 0.
- The SVR runs without scikit-learn and without a pickle: `fit_final.py` writes its fitted numbers
  (scalers, 84 support vectors, coefficients) to `weight_svr_px.json`, and `bench_edge.py` evaluates the
  RBF formula with NumPy. On the 89 photos it gives the same weights as the scikit-learn model used by the
  app (largest difference 5 × 10⁻¹³ g).
- Timing: **one session, two complete repetitions** (27-nov-2026, 14:30–14:49). Every variant runs one
  after another in its own process; after the twelve variants, the twelve run again. Each run: the 89
  photos, 10 warm-up runs, then 100 timed runs (the 89 photos plus the first 11 again). The timer covers
  *decoded photo in memory → weight in grams*: pre-processing, network, mask decoding, cleaning, Feret
  length, area, the 15 descriptors and the SVR. Reading and decoding the PNG file is excluded. Same
  post-processing code for every variant (`bench_edge.py`); the PyTorch variant uses Ultralytics' own pre-
  and post-processing for the network part.
- Machine: **13th Gen Intel(R) Core(TM) i7-13650HX** (14 cores: 6 performance + 8 efficiency, 20
  threads), NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), Windows 11, Python 3.10.11. Versions in
  `environment.json`: torch 2.14.1+cu126, Ultralytics 8.4.152, ONNX Runtime 1.23.2, OpenVINO 2026.4.1,
  NumPy 2.2.6, OpenCV 5.1.0, scikit-image 0.25.2.

## Results (`bench.csv`, one row per variant and repetition)

Ranges are minimum–maximum over the two repetitions.

| Model | Variant | Size (MB) | Median ms | p95 ms | Photos/s | Peak RAM (MB) | MAE (g, in-sample) | Mean \|Δ weight\| vs PyTorch (g) |
|---|---|---|---|---|---|---|---|---|
| n | PyTorch GPU | 6.2 | 44.1–56.0 | 67–174 | 17.8–22.7 | 1463 (+70 GPU) | 1.36 | — |
| n | ONNX Runtime CPU, 1 thread | 10.5 | 195.5–195.8 | 227–295 | 5.1 | 289 | 1.36 | 0.00 (max 0.02) |
| n | ONNX Runtime CPU, 4 threads | 10.5 | 74.4–80.9 | 104–319 | 12.4–13.4 | 288 | 1.36 | 0.00 (max 0.02) |
| n | OpenVINO CPU, 4 threads | 10.5 | **63.1–67.5** | 201–387 | 14.8–15.8 | 275 | 1.36 | 0.00 (max 0.02) |
| n | ONNX Runtime INT8 CPU, 1 thread | 4.3 | 189.6–195.4 | 281–447 | 5.1–5.3 | 256 | 1.70 | 0.56 (max 15.43) |
| n | ONNX Runtime INT8 CPU, 4 threads | 4.3 | 88.6–89.9 | 178–251 | 11.1–11.3 | 257 | 1.70 | 0.56 (max 15.43) |
| s | PyTorch GPU | 22.3 | 51.7–56.9 | 225–261 | 17.6–19.4 | 1526 (+125 GPU) | 1.36 | — |
| s | ONNX Runtime CPU, 1 thread | 39.8 | 591.6–609.0 | 612–638 | 1.6–1.7 | 393 | 1.36 | 0.00 (max 0.04) |
| s | ONNX Runtime CPU, 4 threads | 39.8 | 163.1–167.4 | 200–352 | 6.0–6.1 | 394 | 1.36 | 0.00 (max 0.04) |
| s | OpenVINO CPU, 4 threads | 39.8 | 114.9–125.3 | 179–194 | 8.0–8.7 | 341 | 1.36 | 0.00 (max 0.04) |
| s | ONNX Runtime INT8 CPU, 1 thread | 14.4 | 503.3–504.7 | 515–523 | 2.0 | 321 | 1.58 | 0.44 (max 3.85) |
| s | ONNX Runtime INT8 CPU, 4 threads | 14.4 | 153.7–166.9 | 201–303 | 6.0–6.5 | 321 | 1.58 | 0.44 (max 3.85) |
| n | Raspberry Pi | 10.5 | *to be measured* | | | | | |

Size: file on disk (`.pt` for PyTorch, `.onnx` otherwise). Peak RAM: peak working set of the process
(largest of the two repetitions). The MAE and weight differences are the same in both repetitions.

**About the MAE column.** Both the segmenters and the SVR were fitted on these same 89 animals, so this MAE
is in-sample. It is here only to show whether a variant changes the result. The held-out error is the one
in stage 2 (1.77 g for `n` + SVR).

**Cost of the weight step alone** (`time_postprocess.py`, `postprocess_ms.csv`; masks from OpenVINO `n`,
median over the 89 masks): 18.8 ms for cleaning + length + area + 15 descriptors + SVR, against 3.7 ms for
the same step with the allometry. The descriptors are computed on one CPU thread whatever the network
uses.

## What this says

1. **It runs without a GPU.** With the SVR, the `n` model goes from photo to weight in a median of
   63–67 ms with OpenVINO on 4 CPU threads (about 15–16 photos per second), 74–81 ms with ONNX Runtime on
   4 threads and 196 ms on 1 thread.
2. **Exporting to ONNX / OpenVINO does not change the answer**: identical masks (IoU 1.000 on the 20
   control photos) and weights within 0.02 g (`n`) and 0.04 g (`s`) of PyTorch on all 89.
3. **INT8 is not worth it here.** It cuts the file to about 40 % of its size, but with `n` it is not
   faster (190–195 vs 196 ms on 1 thread; 89–90 vs 74–81 ms on 4 threads), it adds 0.34 g of in-sample
   MAE and it changes one animal's weight by 15.4 g. The SVR on pixel descriptors reacts more to small
   mask changes than the allometry did. With `s`, INT8 is faster on 1 thread (503–505 vs 592–609 ms) but
   still adds 0.22 g.
4. The `s` model is about 2–3× slower than `n` on CPU and, per stage 2, not clearly more accurate.
5. **Variation.** Between the two repetitions of the same session the medians moved by up to 27 %
   (PyTorch GPU, `n`), and by under 10 % in every CPU variant. The p95 is well above the median in most
   variants: this laptop CPU mixes performance and efficiency cores, and Windows does not always schedule
   the work on the fast ones.
6. These times are not comparable with the earlier allometry timings of this repository, which came from
   other sessions; the weight step itself costs about 15 ms more with the SVR (above).

## Raspberry Pi

Not measured. `bench_edge.py` is a single file that needs only NumPy, OpenCV, ONNX Runtime, psutil and
scikit-image. `make_pi_kit.py` builds a folder with it, the ONNX models, `weight_svr_px.json` and 20 photos
with their labels. On the Pi:

```bash
pip install numpy opencv-python-headless onnxruntime psutil scikit-image
python bench_edge.py --model yolo26n-seg_shrimp.onnx --weight-model weight_svr_px.json \
    --images images --labels images/labels.csv --threads 4 --n 100 --warmup 10 --summary pi.jsonl
```
