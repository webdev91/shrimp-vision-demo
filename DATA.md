# Data

The images and masks are **not** stored in this repository. They come from a public dataset on
Mendeley Data:

- **Dataset:** *Litopenaeus vannamei anatomical segmentation subset: 148 curated top-view images
  with four manual masks per specimen and verified weight and size measurements.*
  Mendeley Data, Version 1. DOI: [10.17632/n244f3kyd3](https://doi.org/10.17632/n244f3kyd3)
- **Parent dataset** (the images are byte-exact copies of its frames): Mendeley Data,
  DOI [10.17632/h8tcn6ykky.1](https://doi.org/10.17632/h8tcn6ykky.1), described in
  *Data in Brief* (2024), DOI [10.1016/j.dib.2024.110964](https://doi.org/10.1016/j.dib.2024.110964).
- **License:** CC BY 4.0 (as stated in the dataset's README). Cite both datasets when you reuse them.

Please also cite the published articles:

- Ramírez-Coronel, F. J., Esquer-Miranda, E., Rodríguez-Elias, O. M., García-Hinostro, P., &
  Parra-Salazar, G. C. (2024). A *Litopenaeus vannamei* shrimp dataset for artificial intelligence-based
  biomass estimation and organism detection algorithms. *Data in Brief*, 57, 110964.
  DOI [10.1016/j.dib.2024.110964](https://doi.org/10.1016/j.dib.2024.110964).
- Ramírez-Coronel, F. J., Rodríguez-Elías, O. M., Esquer-Miranda, E., Pérez-Patricio, M.,
  Pérez-Báez, A. J., & Hinojosa-Palafox, E. A. (2024). Non-Invasive Fish Biometrics for Enhancing
  Precision and Understanding of Aquaculture Farming through Statistical Morphology Analysis and
  Machine Learning. *Animals*, 14(13), 1850.
  DOI [10.3390/ani14131850](https://doi.org/10.3390/ani14131850).

## What the release contains (from its README)

One 640×480 top-view image per specimen (148 *L. vannamei*) and four binary masks per specimen (PNG, one
channel, 255 = annotated region, 0 = background); the full-body mask is `Mk_sNN_mask_full.png`. The
release README describes the other three.

`labels.csv` gives, per specimen, the scale weight (`peso_g`), vernier length (`longitud_cm`),
size group (`cohorte_peso`: adult 17–41 g, juvenile 6–12 g) and a scale in px/cm
(`px_por_cm_base`), which the release derives from its own measurements (not a camera calibration).

**This demo uses only the full-body mask**, on a subset of 89 animals of the public dataset
(`splits/animals_89.csv`).

## Getting it

```bash
python scripts/get_data.py                      # downloads from Mendeley Data (see note)
python scripts/get_data.py --zip release.zip    # or use a copy you already downloaded
```

The script checks every file against the release's own `checksums.sha256` and stops on any mismatch.
Note: the direct-download URL used when no `--zip` is given has not been tested; if it fails,
download the zip by hand from the DOI page and pass it with `--zip`.

## Sample images in `assets/`

The figures in `assets/` (and the videos written to `media/`) show images and masks from this dataset, under CC BY 4.0,
with attribution to the dataset above. `assets/samples/` holds 6 unmodified dataset images for the
local web demo.
