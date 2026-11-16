# Accuracy Detection with NDSI, ANDSI, and AGEI

This branch evaluates snow/glacier masks derived from spectral indices against hand-drawn binary ground truth. The analysis compares individual thresholds and logical combinations of NDSI, ANDSI, and AGEI, then creates visual confusion maps and summary collages.

## Branch contents

- `Accuracy_Detection_ANDSI_codes.ipynb` — complete analysis notebook.
- `data/` — placeholder for local inputs; data files are not committed.

## Method

The notebook reads multispectral NetCDF/GeoTIFF inputs with Rasterio and expects blue, green, red, and SWIR information. Its configured baseline thresholds are:

| Index | Threshold |
|---|---:|
| NDSI | 0.4 |
| ANDSI | 0.7 |
| AGEI | 1.2 |

Each generated binary mask is compared pixel-by-pixel with a manual PNG mask. The notebook reports true positives, true negatives, false positives, false negatives, precision, recall, and F1 score. Accuracy maps use green for correct glacier/snow detections, red for false positives, blue for false negatives, and black for true negatives.

## Requirements

```bash
pip install jupyter rasterio numpy matplotlib pillow
```

## Input data

The first workflow is configured for four scenes:

- `DEBRIS_20231006.nc` with `DEBRIS_GROUNDTRUTH.png`
- `SNOW_20230822.nc` with `SNOW_GROUNDTRUTH.png`
- `MIXED_20230824.nc` with `MIXED_GROUNDTRUTH.png`
- `SHADOW_20230916.nc` with `SHADOW_GROUNDTRUTH.png`

Place the files in the notebook working directory or update `FILE_CONFIG`. Other cells reference Svalbard `.tif` files and previously generated RGB/mask folders; update those paths to match your environment.

## Run

```bash
jupyter notebook "analysis/ANDSI detection accuracy/Accuracy_Detection_ANDSI_codes.ipynb"
```

Run cells in order after checking the configuration variables near the top of each workflow.

## Generated outputs

Depending on which notebook sections are run, outputs include:

- `output_manual_truth_analysis/*_MANUAL_ACCURACY.png`
- threshold comparison panels under `output_images_andsi/`
- per-index masks under `output_combinations_single_file/`
- site comparison images under `final_collages/`

No generated images or source datasets are committed on this branch, so this README does not embed a representative result.

## Notes

- Ground-truth PNGs are resized with nearest-neighbour interpolation when their dimensions differ from the source raster.
- The code assumes a compatible band order and, for 12-band inputs, selects indices 1, 2, 3, and 11 as blue, green, red, and SWIR.
- Several notebook cells silently skip missing files; verify the output folders before interpreting results.
