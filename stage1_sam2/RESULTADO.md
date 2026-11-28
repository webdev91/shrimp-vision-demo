# Stage 1 — Zero-shot SAM 2.1 with one simulated click

**Question.** How well does a foundation model that has never been trained on shrimp separate
the animal from the background, given a single click?

## Setup

- Model: SAM 2.1 Hiera-Large (`sam2.1_hiera_large.pt`, official Meta checkpoint, the largest
  size; it runs at about 0.3 s per image on the RTX 4060 Laptop GPU). No fine-tuning.
- Data: a subset of 89 animals of the public release (one 640×480 image per animal), at native
  resolution. SAM 2 resizes internally to its own input size; nothing is downscaled before it.
- **Simulated click.** Nobody clicks: the point is the centroid of the manual full-body mask
  (if the centroid fell outside the mask, the interior point farthest from the border would be
  used; it never happened, 89/89 centroids were inside). With one point SAM 2 proposes three
  masks and we keep the one with the highest *predicted* score — the model's own choice.
- Reference: the manual full-body mask of the release. IoU = intersection / union.
  "Missed" = fraction of the manual mask not covered by SAM 2. "Excess" = SAM 2 area outside the
  manual mask, divided by the manual area.

## Results (source: `stage1_sam2/summary.csv`, per animal: `results.csv`)

| Subset | n | IoU Q1 | IoU median | IoU Q3 | Missed (median) | Excess (median) | IoU < 0.8 |
|---|---|---|---|---|---|---|---|
| All | 89 | 0.890 | **0.921** | 0.939 | 3.7 % | 3.3 % | 4 |
| Adults | 60 | 0.915 | 0.933 | 0.942 | 3.6 % | 2.9 % | 3 |
| Juveniles | 29 | 0.870 | 0.891 | 0.915 | 4.0 % | 7.9 % | 1 |

This describes mask quality only. It says nothing about weight (that is stage 2).

## Where it fails (from the gallery, `assets/stage1_grid.png`, chosen by IoU rank, not by hand)

Two failure patterns are visible in the six lowest-IoU animals:

1. **Tail fan left out.** SAM 2 stops at the base of the tail: the telson and uropods are missing
   (orange in the figure).
2. **Antennae included.** SAM 2 follows the long antennae, which the manual mask excludes. The lowest
   IoU of all (0.62) is one of these.

We did not see the model lose an animal: no animal has more than 22 % of its manual mask missed
(the maximum, a tail fan), and the lowest-IoU case still covers 98 % of the manual mask — it
over-segments rather than misses.

## Variant: two clicks

Two interior points on the main axis of the manual mask (at 25 % and 75 % of its length).
Median IoU 0.921 (Q1 0.893, Q3 0.940), the same as with one click. Per animal the median change is
+0.002 IoU (55 better, 34 worse); animals with IoU < 0.8 go from 4 to 6. A second click
does not fix the tail-fan problem. Source: `summary.csv`, `results_2pt.csv`.

## Extra: no click at all

`auto_masks.py` runs SAM 2's automatic mask generator on 8 photos (chosen by a fixed
rule) and draws every proposed mask (`assets/stage1_auto_gallery.png`). In 7 of the 8 one of the proposals is
the animal (IoU of the best proposal against the manual mask 0.84–0.96); in the remaining photo only the container
and background are segmented (best IoU 0.00). Per-photo numbers: `auto_gallery.csv`. Gallery only: these 8 photos are a picture of what the model
proposes, not an evaluation.

## Limits

- The click is simulated from the manual mask, so it is always well placed. A real user would
  sometimes click less centrally.
- 89 animals of one dataset; same cameras and containers throughout.
- SAM 2's optional CUDA extension for mask post-processing (filling small holes and removing small
  islands) was not compiled; SAM 2 warns and skips that step. Its documentation says this rarely changes
  results, but the masks here are without it.
