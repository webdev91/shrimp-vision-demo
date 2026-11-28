# shrimp-vision-demo

Computer vision on a public dataset of whiteleg shrimp (*Litopenaeus vannamei*) photographed from above:
a foundation model with one click, a fine-tuned segmenter that turns a photo into a weight estimate,
and the same pipeline running on a CPU without a GPU.

Everything here uses a **subset of 89 animals of the public dataset** (`splits/animals_89.csv`), one
photo each (640×480), with a manual full-body mask and a scale weight per animal. All numbers are measured within that dataset:
same cameras, same containers. Nothing here says how the method would do on another farm.

## Stage 1 — A foundation model with one click (SAM 2.1, no training)

![Top-6 and bottom-6 of 89 by IoU](assets/stage1_grid.png)

How well does a model that never saw a shrimp separate it from the background, given a single click?
SAM 2.1 Hiera-Large, official weights, no fine-tuning. The click is **simulated**: the centroid of the
manual mask (nobody clicked).

- Median IoU against the manual full-body mask **0.921** (Q1 0.890, Q3 0.939), 89 animals; 85 of 89 at or above 0.80.
- It fails in two visible ways: in some photos it leaves out the tail fan, in others it includes the long
  antennae (see the bottom row of the figure). No animal has more than 22 % of its manual mask missed.
- A second click on the body axis changes nothing that matters (median IoU 0.921; median change per animal +0.002).
- Without any click, SAM 2's automatic mode proposes a mask for the animal in 7 of 8 sample photos
  (`assets/stage1_auto_gallery.png`, a gallery, not an evaluation).

Details: [stage1_sam2/RESULTADO.md](stage1_sam2/RESULTADO.md) · numbers: `stage1_sam2/summary.csv`.

## Stage 2 — From the photo to the weight (YOLO-seg + mask descriptors)

![Held-out estimated vs scale weight](assets/stage2_scatter.png)

YOLO26-seg (Ultralytics) fine-tuned on the manual masks, 5-fold cross-validation over the 89 animals
(stratified by set-up). From each predicted mask, 15 standard descriptors (scikit-image `regionprops`: area,
perimeter, max and min Feret diameter, ellipse axes, solidity, extent, Hu moments), in pixels or in cm. A
random forest and an SVR-RBF on those descriptors, and the earlier log–log allometry on length and area as
the baseline, all fitted only on each fold's training animals.

- Held-out MAE **1.77 g** [95 % CI 1.41–2.15], mean relative error 8.7 % (YOLO26n-seg + SVR on pixel
  descriptors, 89 animals). The allometry gives 2.78 g [2.19–3.44].
- **Adults (n = 60): 2.11 g, a smaller error than predicting the adult mean weight (3.29 g)**; paired
  difference −1.18 g [−1.99, −0.45]. With the allometry that difference was not distinguishable.
  **Juveniles (n = 29): 1.07 g against 1.18 g for the juvenile mean, not distinguishable** (−0.11 g [−0.66, +0.55]).
- **The silhouette–weight relation is specific to each camera set-up; a new installation needs its own
  calibration.**
- Segmentation quality: mask IoU median 0.928, mask mAP50-95 0.865. With manual masks the same SVR gives
  1.63 g; YOLO masks against manual masks: not distinguishable with 89 animals (+0.14 g [−0.06, +0.35]).
- A bigger segmenter (YOLO26m-seg, trained with half the batch size to fit the laptop) did worse, not
  better (MAE 3.81 g, with the allometry).
- `predict.py` (CPU) draws the mask, length, area and weight on the photo; `app.py` is a local Gradio page.
  Both use the SVR on pixel descriptors, so the weight does not use the px/cm scale (`--model allometry`
  does).

![Eight held-out outputs of predict.py](assets/stage2_examples.png)

Details: [stage2_weight/RESULTADO.md](stage2_weight/RESULTADO.md) · numbers:
`stage2_weight/metrics_regressors.csv`, `stage2_weight/extra_checks.csv`, `stage2_weight/segmentation.csv`.

## Stage 3 — Running without a GPU (ONNX, OpenVINO, INT8)

![Latency per variant](assets/stage3_latency.png)

The stage-2 segmenters exported to ONNX at the native 480×640, with the demo's weight model (the SVR on
15 pixel descriptors, the same as `app.py`), timed on the same 89 photos from decoded photo to weight in
grams: 10 warm-up runs and 100 timed runs per variant, **two complete repetitions in one session**.
Processor: **13th Gen Intel(R) Core(TM) i7-13650HX**; GPU: NVIDIA GeForce RTX 4060 Laptop GPU.
Ranges are minimum–maximum of the medians over the two repetitions.

| Variant (YOLO26n-seg + SVR) | Median ms | p95 ms | Photos/s | Model MB |
|---|---|---|---|---|
| PyTorch, GPU | 44–56 | 67–174 | 17.8–22.7 | 6.2 |
| ONNX Runtime, CPU, 1 thread | 196–196 | 227–295 | 5.1 | 10.5 |
| ONNX Runtime, CPU, 4 threads | 74–81 | 104–319 | 12.4–13.4 | 10.5 |
| OpenVINO, CPU, 4 threads | **63–67** | 201–387 | 14.8–15.8 | 10.5 |
| ONNX Runtime INT8, CPU, 4 threads | 89–90 | 178–251 | 11.1–11.3 | 4.3 |
| Raspberry Pi (`bench_edge.py`) | to be measured | | | |

- ONNX masks are identical to PyTorch (IoU 1.000 on 20 of 20 photos) and weights agree to within 0.02 g.
- The weight step alone (cleaning, length, area, 15 descriptors, SVR) takes about 19 ms per photo on one
  CPU thread (`stage3_edge/postprocess_ms.csv`).
- INT8 shrinks the file but is not faster with `n` on this CPU, adds 0.34 g of in-sample MAE and changes
  one animal's weight by 15 g; not worth it here.
- Between the two repetitions the medians moved by up to 27 % (PyTorch GPU) and by under 10 % on CPU.
- `stage3_edge/bench_edge.py` is a single file (NumPy, OpenCV, ONNX Runtime, scikit-image; the SVR is read
  from plain JSON, no pickle) meant to be copied to a Raspberry Pi with the model and 20 photos. No Pi
  numbers are reported until it has been run there.

Details: [stage3_edge/RESULTADO.md](stage3_edge/RESULTADO.md) · numbers: `stage3_edge/bench.csv`.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python scripts/get_data.py --zip <release zip>         # or without --zip to download (see DATA.md)

# Stage 1: SAM 2.1, zero-shot
curl -L -o checkpoints/sam2.1_hiera_large.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
python stage1_sam2/run_sam2.py && python stage1_sam2/run_sam2.py --points 2
python stage1_sam2/summarize.py && python stage1_sam2/make_figures.py
python stage1_sam2/auto_masks.py                       # no-click gallery

# Stage 2: YOLO-seg, 5 folds, photo -> weight
python stage2_weight/prepare_data.py
python stage2_weight/train_folds.py --sizes n s          # add m for the bigger model
python stage2_weight/train_folds.py --sizes n s --final
python stage2_weight/evaluate.py --sizes n s           # segmentation quality, allometry (first version)
python stage2_weight/extract_features.py --sizes n s   # mask descriptors, held-out YOLO and manual masks
python stage2_weight/evaluate_regressors.py            # forest / SVR / allometry, 5 folds
python stage2_weight/extra_checks.py
python stage2_weight/fit_final.py && python stage2_weight/make_figures.py
python stage2_weight/predict.py --image assets/samples/M2_s34_frame04.png --px-per-cm 26.4
python stage2_weight/app.py                             # local web demo at http://127.0.0.1:7860
python stage2_weight/record_app.py                      # screen recording (needs: pip install playwright)

# Stage 3: ONNX, OpenVINO, INT8 and timing
python stage3_edge/export.py
python stage3_edge/bench_all.py && python stage3_edge/make_figures.py   # 2 repetitions, one session
python stage3_edge/time_postprocess.py                 # cost of the weight step alone
python stage3_edge/make_pi_kit.py                       # folder to copy to a Raspberry Pi
```

Random seeds are fixed (42), but GPU training is not bit-for-bit deterministic, so retrained models
give slightly different numbers.

## Limitations

- **89 animals** of one dataset, one photo per animal. Confidence intervals are wide for that reason.
- **Same cameras and containers** in training and test. The cross-validation folds keep each animal out
  of its own training set. This is not evidence of transfer to other farms or cameras.
- **Simulated click** in stage 1: the point comes from the manual mask, so it is always well placed.
- **Scale (px/cm)** is the value published with the dataset, derived from the dataset's own
  measurements, not a camera calibration. A new camera needs its own scale.
- **Weight labels** come from a scale with 0.5 g resolution; errors below that are not meaningful.
- The demo model (`stage2_weight/weights/`) is trained on all 89 animals, so running it on dataset photos
  is in-sample. Held-out numbers are the stage-2 cross-validation ones.

## Data and citation

Dataset: *Litopenaeus vannamei anatomical segmentation subset: 148 curated top-view images with four
manual masks per specimen and verified weight and size measurements*. Mendeley Data, V1.
DOI [10.17632/n244f3kyd3](https://doi.org/10.17632/n244f3kyd3). License CC BY 4.0. Details in
[DATA.md](DATA.md).

Please also cite the parent dataset and the published articles:

- Ramírez-Coronel, F. J., Esquer-Miranda, E., Rodríguez-Elias, O. M., García-Hinostro, P., &
  Parra-Salazar, G. C. (2024). A *Litopenaeus vannamei* shrimp dataset for artificial intelligence-based
  biomass estimation and organism detection algorithms. *Data in Brief*, 57, 110964.
  DOI [10.1016/j.dib.2024.110964](https://doi.org/10.1016/j.dib.2024.110964). Parent dataset: Mendeley Data,
  DOI [10.17632/h8tcn6ykky.1](https://doi.org/10.17632/h8tcn6ykky.1).
- Ramírez-Coronel, F. J., Rodríguez-Elías, O. M., Esquer-Miranda, E., Pérez-Patricio, M.,
  Pérez-Báez, A. J., & Hinojosa-Palafox, E. A. (2024). Non-Invasive Fish Biometrics for Enhancing
  Precision and Understanding of Aquaculture Farming through Statistical Morphology Analysis and
  Machine Learning. *Animals*, 14(13), 1850.
  DOI [10.3390/ani14131850](https://doi.org/10.3390/ani14131850).

## Licenses

Code in this repository: **GNU AGPL-3.0** (see `LICENSE`), Copyright (C) 2026 F. J. Ramírez-Coronel.
The reason is the dependency on **Ultralytics YOLO, which is AGPL-3.0**: the stage-2 and stage-3 code
imports it, and the segmentation models were trained and exported with it, so the repository is
distributed under the same license. `stage3_edge/bench_edge.py` does not import Ultralytics but runs
models exported with it. Dataset: CC BY 4.0, not included. SAM 2 keeps its own license (Apache-2.0).

## Resumen en español

- Demo pública de visión por computadora sobre un subconjunto de 89 animales del dataset público de camarón blanco (una foto cenital cada uno).
- Etapa 1: SAM 2.1 sin entrenar y con un clic simulado separa al camarón con IoU mediana 0.921; falla perdiendo el abanico de la cola o incluyendo antenas.
- Etapa 2: YOLO26-seg ajustado y un SVR sobre 15 descriptores de la máscara en píxeles estiman el peso con MAE de 1.77 g (8.7 %) en validación cruzada de 5 pliegues; la alometría log-log da 2.78 g.
- En adultos el error (2.11 g) es menor que el de predecir la media de los adultos (3.29 g); en juveniles (1.07 g contra 1.18 g) la diferencia es no distinguible.
- La relación silueta-peso es propia de cada montaje de cámara; una instalación nueva requiere calibración.
- Con máscaras manuales el error es 1.63 g; máscaras de YOLO contra manuales: no distinguible con 89 animales (+0.14 g [−0.06, +0.35]).
- Etapa 3: corre sin GPU; con el SVR de la app y OpenVINO en 4 hilos de CPU tarda 63–67 ms por foto (Intel Core i7-13650HX, dos repeticiones en una sesión), y exportar a ONNX no cambia el resultado.
- INT8 reduce el archivo, pero con el modelo n no es más rápido y añade 0.34 g de error; la Raspberry Pi queda por medir.
- Todo es dentro del mismo dataset, con las mismas cámaras y contenedores; no dice nada sobre otras granjas.
- La balanza resuelve 0.5 g y la escala px/cm es la publicada con el dataset, no una calibración de cámara.
- Código AGPL-3.0 por la dependencia de Ultralytics; datos CC BY 4.0 (DOI 10.17632/n244f3kyd3); cita también Data in Brief 2024 (DOI 10.1016/j.dib.2024.110964) y Animals 2024 (DOI 10.3390/ani14131850).
