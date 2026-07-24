# Glacier detection and tracking

This repository explores glacier and snow segmentation from Landsat 8 imagery,
spectral indices, ERA5 climate variables, and a SegFormer-style model. Work is
currently distributed across feature branches. This README is the project-wide
index: it records what is implemented, what was reported in the Phase 1 working
document, what has produced committed results, and what remains a placeholder.

> [!IMPORTANT]
> A branch name is not evidence that its planned task was completed. The status
> table below is based on the files and commit history actually present on each
> branch as audited on 23 July 2026.

## Project at a glance

The Phase 1 investigation combines:

- Landsat 8 Collection 2, Tier 1, Level 2 optical imagery;
- ERA5 or ERA5-Land atmospheric variables;
- the Normalized Difference Snow Index (NDSI);
- the Automated Normalized Difference Snow Index (ANDSI);
- the Automated Glacier Extraction Index (AGEI);
- manually drawn binary masks for pixel-level evaluation; and
- a SegFormer-style binary segmentation pipeline for six-channel NetCDF
  patches.

The working document studies western Greenland and Svalbard scenes, with
additional validation scenes in the European Alps. The branch implementations
cover data generation, ERA5 enrichment, interactive visualization,
index-accuracy analysis, and model training/evaluation.

## Branch audit

| Branch | Verified repository state | Evidence |
|---|---|---|
| [`develop`](https://github.com/zahsa/Glacier/tree/develop) | Project scaffold, earlier 10-patch SegFormer smoke-test artifacts, and this consolidated README. | Tracked files on `develop` |
| [`feature/generate-geotiff-data`](https://github.com/zahsa/Glacier/tree/feature/generate-geotiff-data) | Two Earth Engine Python scripts build Landsat/ERA5 analytical stacks and start GeoTIFF exports to Google Drive. No exported GeoTIFF is committed. | [`create_geotiff_data.py`](https://github.com/zahsa/Glacier/blob/feature/generate-geotiff-data/method/create_geotiff_data.py), [`create_geotiff_data_sigmoid_added.py`](https://github.com/zahsa/Glacier/blob/feature/generate-geotiff-data/method/create_geotiff_data_sigmoid_added.py) |
| [`adding-ERA5-variables`](https://github.com/zahsa/Glacier/tree/adding-ERA5-variables) | Three scripts scan NetCDF patches, download and aggregate matching ERA5 data, then add the variables to copied patches. No downloaded ERA5 files or enriched patches are committed. | [`Era5_step_1_scan.py`](https://github.com/zahsa/Glacier/blob/adding-ERA5-variables/method/Era5_step_1_scan.py), [`Era5_step_2_download.py`](https://github.com/zahsa/Glacier/blob/adding-ERA5-variables/method/Era5_step_2_download.py), [`Era5_step_3_add_to_nc.py`](https://github.com/zahsa/Glacier/blob/adding-ERA5-variables/method/Era5_step_3_add_to_nc.py) |
| [`feature/Interactive-Visualization`](https://github.com/zahsa/Glacier/tree/feature/Interactive-Visualization) | A Jupyter/Colab notebook compares Landsat imagery, spectral-index change, and ERA5 climate series using widgets and interactive maps. It contains widget state but no portable static result image. | [`Landsat_8nERA5.ipynb`](https://github.com/zahsa/Glacier/blob/feature/Interactive-Visualization/method/Landsat_8nERA5.ipynb) |
| [`accuracy-detection-andsi`](https://github.com/zahsa/Glacier/tree/accuracy-detection-andsi) | A notebook evaluates NDSI, ANDSI, AGEI, and logical combinations against manual masks and generates confusion maps/collages. Inputs and generated outputs are not committed. | [`Accuracy_Detection_ANDSI_codes.ipynb`](https://github.com/zahsa/Glacier/blob/accuracy-detection-andsi/analysis/Accuracy_Detection_ANDSI_codes.ipynb) |
| [`feature/segFormer`](https://github.com/zahsa/Glacier/tree/feature/segFormer) | Training/evaluation code, tests, a paper-output generator, four reported 50-epoch result sets, charts, metrics, and representative predictions are committed. | [`segformer_greenland.py`](https://github.com/zahsa/Glacier/blob/feature/segFormer/method/segformer_greenland.py), [`test_segformer_greenland.py`](https://github.com/zahsa/Glacier/blob/feature/segFormer/test/test_segformer_greenland.py), [`test_metrics.csv`](https://github.com/zahsa/Glacier/blob/feature/segFormer/analysis/segformer_full_results/test_metrics.csv) |
| [`adding-binary-masks`](https://github.com/zahsa/Glacier/tree/adding-binary-masks) | Placeholder only; no mask implementation, test, dataset, or generated result is committed. | Branch tree |
| [`feature/method`](https://github.com/zahsa/Glacier/tree/feature/method) | Placeholder only; no core method implementation is committed on this branch. | Branch tree |
| [`feature/apply-method-to-our-data`](https://github.com/zahsa/Glacier/tree/feature/apply-method-to-our-data) | Placeholder only; no application code, data, test, or output is committed. | Branch tree |
| [`feature/test-method-external-data`](https://github.com/zahsa/Glacier/tree/feature/test-method-external-data) | Placeholder only; no external-data adapter, evaluation code, metrics, or output is committed. | Branch tree |

The three placeholder branches are listed for completeness, but this README
does not count planned work as completed work.

## Data and study areas

### Data sources

The Phase 1 working document identifies the following primary inputs:

| Source | Project use |
|---|---|
| Landsat 8 Collection 2, Tier 1, Level 2 | Surface-reflectance bands and the `QA_PIXEL` quality band |
| ERA5 / ERA5-Land | Temperature, snow, precipitation, radiation, pressure, wind, and related climate variables, depending on the branch |
| Manual PNG masks | Pixel-level reference labels in the accuracy notebook |
| Six-channel NetCDF patches | `band_data` inputs and `mask_combined_binary` targets for SegFormer |

The committed Earth Engine export scripts use
`LANDSAT/LC08/C02/T1_L2` and `ECMWF/ERA5_LAND/HOURLY`. The interactive notebook
instead uses `ECMWF/ERA5/DAILY`. These are different collections and should not
be treated as interchangeable without checking their variables, resolution, and
aggregation conventions.

### Phase 1 geographic and temporal scope

These values are transcribed from the supplied Phase 1 document:

| Region | Bounding description | Years | Seasonal window |
|---|---|---|---|
| Western Greenland coast | 64–66° N, 51–56° W | 2015 and 2023 | June–September |
| Svalbard archipelago | 74–81° N, 10–35° E | 2015 and 2020 | June–September |

The document also records five 20 km × 20 km visual test sites per region:

<details>
<summary>Greenland test-site coordinates</summary>

| Site label in Phase 1 | Latitude | Longitude |
|---|---:|---:|
| Glacier water | 65.78727 | -52.61169 |
| Shadowy mountain | 65.79305 | -53.00378 |
| Snowy mountain | 65.96991 | -53.34310 |
| Nearly bare / low-snow terrain | 65.59643 | -51.36454 |
| Mixed snow and terrain | 65.45001 | -51.26034 |

</details>

<details>
<summary>Svalbard test-site coordinates</summary>

| Site label in Phase 1 | Latitude | Longitude |
|---|---:|---:|
| Glacier water | 79.10434 | 23.62952 |
| Shadowy hill | 78.06121 | 16.77255 |
| Snow | 79.87355 | 26.47497 |
| Low snow | 77.83298 | 16.48779 |
| Mixed snow and ground | 79.21233 | 20.01205 |

</details>

These coordinates document the Phase 1 investigation; they are not all
hard-coded as defaults in every branch.

## Implemented workflows

### 1. Generate Landsat and ERA5 GeoTIFF stacks

The `feature/generate-geotiff-data` scripts:

1. select and quality-mask Landsat 8 surface-reflectance imagery;
2. create a summer composite for the configured point, year, and extent;
3. derive NDSI and AGEI products;
4. aggregate selected ERA5-Land variables;
5. add longitude and latitude bands; and
6. create an asynchronous Earth Engine `Export.image.toDrive` task.

The extended script additionally creates normalized indices, a combined score,
a sigmoid snow probability, confidence, and high/medium/low pseudo-label masks.
Because Earth Engine performs the export remotely, running the script does not
prove that the GeoTIFF finished successfully; the task must be checked in Earth
Engine and the downloaded raster must be inspected.

### 2. Add ERA5 variables to NetCDF patches

The `adding-ERA5-variables` branch implements a separate three-step local
pipeline:

1. scan `.nc` files and write a manifest of dates, tile IDs, bounds, and CRS;
2. request hourly ERA5 single-level data through the Copernicus CDS API and
   aggregate daily values; and
3. copy matching patches and write ERA5 variables into them.

State variables are aggregated with a daily mean, while precipitation,
snowfall, and radiation accumulations use daily sums. Paths and year-specific
output names are configuration values and must be reviewed before a run.

### 3. Explore imagery and climate interactively

The interactive notebook provides:

- eight predefined glacier regions plus a custom bounding box;
- year, season, and Landsat cloud-cover controls;
- NDSI, NDVI, NDWI, and NDMI views;
- optional Landsat cloud/shadow masking;
- a split-map comparison and change layers; and
- ERA5 temperature, precipitation, snow depth, surface pressure, and wind
  plots.

It requires Google Earth Engine authentication. Its default output directory is
Colab-specific (`/content/interactive_analysis`) and should be changed for local
execution.

### 4. Evaluate spectral-index masks

The accuracy notebook reads raster inputs and manual PNG masks, creates masks
for individual indices and logical combinations, and reports:

- true positives, true negatives, false positives, and false negatives;
- precision, recall, and F1 score; and
- color-coded accuracy maps and comparison collages.

Its committed baseline constants are:

| Index | Notebook baseline |
|---|---:|
| NDSI | 0.4 |
| ANDSI | 0.7 |
| AGEI | 1.2 |

The Phase 1 document separately evaluates AGEI thresholds from 1.5 to 2.0 and
discusses 1.8–2.0 as the useful range for its Greenland/Svalbard scenes. This is
not a contradiction to hide: the notebook default and the Phase 1 experiments
represent different configurations. Thresholds are dataset-dependent and must
be recorded with each result.

### 5. Train and evaluate SegFormer

The `feature/segFormer` implementation expects each NetCDF file to contain:

- `band_data`: a six-channel tensor shaped `(6, H, W)`; and
- `mask_combined_binary`: a binary target shaped `(H, W)`.

It implements four hierarchical overlap-patch embedding stages,
spatial-reduction self-attention, Mix-FFN blocks, an MLP decoder, and a combined
binary-cross-entropy plus soft-Dice loss. The best checkpoint is selected using
validation Dice, then evaluated on the held-out test split.

Example:

```bash
git switch feature/segFormer
pip install -r requirements.txt
python method/segformer_greenland.py \
  --data-dir /absolute/path/to/netcdf_patches \
  --output-dir runs/segformer_greenland \
  --epochs 50 \
  --batch-size 8 \
  --lr 1e-4
pytest -q
```

Do not run the training command on `develop` until the feature is merged or
checked out: the implementation currently lives on `feature/segFormer`.

## Results and evidence

### Phase 1 index comparison

The supplied Phase 1 document reports two hand-drawn Greenland truth-mask
experiments. The values below are copied from its tables, not recomputed from
committed source data because those raster inputs and truth masks are absent
from the repository.

| Region | Method | Precision-like “inside” rate | Recall | F1 |
|---|---|---:|---:|---:|
| Region 1, truth pixels = 307 | Fmask | 31.9% | 15.0% | 0.20 |
|  | NDSI 0.4 | 6.9% | 94.8% | 0.13 |
|  | AGEI 2.0 | **80.7%** | 65.5% | 0.72 |
|  | AGEI 1.8 | 72.4% | 83.1% | **0.77** |
| Region 2, truth pixels = 752 | Fmask | 66.3% | 88.6% | 0.76 |
|  | NDSI 0.4 | 51.5% | 99.6% | 0.68 |
|  | AGEI 2.0 | **76.6%** | 96.8% | **0.86** |
|  | AGEI 1.8 | 65.6% | 98.7% | 0.79 |

This supports a narrower claim than “2.0 is always best”: AGEI 2.0 had the
highest reported inside rate in both tests and the highest F1 in Region 2,
whereas AGEI 1.8 had the highest F1 in Region 1.

The same document reports validation against snow, debris, low-snow/mixed, and
shadow scenes. Its tables identify `ANDSI + AGEI` as the best low-snow F1
(0.43) and shadow F1 (0.30), while all listed methods reach 0.97 F1 in the
clean-snow scene. These are document-reported values; the underlying validation
rasters are not committed.

### Phase 1 visual comparisons

The Phase 1 document contains RGB/index panels, threshold comparisons, confusion
maps, IoU/F1 charts, and ROC plots. They remain in the source document rather
than this repository, so they are not embedded here as independently
reproducible artifacts. The committed accuracy notebook contains the code paths
that generate the corresponding classes of output, but not the input data or
rendered files.

### SegFormer full-run metrics

The `feature/segFormer` branch contains this machine-readable result table:

| Run | Test patches | Dice | IoU | Precision | Recall | Specificity | Accuracy | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Summer 2015 | 439 | 0.896 | 0.811 | 0.893 | 0.899 | 0.970 | 0.954 | 0.390 |
| Winter 2015 | 605 | 0.882 | 0.788 | 0.876 | 0.887 | 0.973 | 0.958 | 0.512 |
| Summer 2020 | 1,624 | 0.819 | 0.693 | 0.794 | 0.846 | 0.972 | 0.958 | 0.500 |
| Winter 2020 | 498 | **0.973** | **0.948** | **0.969** | **0.978** | 0.942 | **0.965** | **0.184** |

Winter 2020 is the strongest of these four reported runs by Dice and IoU;
summer 2020 is the weakest. This is a comparison among the four committed
result rows, not a claim about performance on other regions, sensors, or
datasets.

![Test-set Dice and IoU across four SegFormer runs](https://raw.githubusercontent.com/zahsa/Glacier/feature/segFormer/analysis/segformer_full_results/test_dice_iou_by_run.svg)

![Validation Dice across 50 epochs](https://raw.githubusercontent.com/zahsa/Glacier/feature/segFormer/analysis/segformer_full_results/validation_dice_by_epoch.svg)

#### Representative held-out predictions

Each panel contains an RGB rendering, target mask, predicted probability, and
thresholded prediction.

| Summer 2015 | Winter 2015 |
|---|---|
| ![Summer 2015 SegFormer prediction](https://raw.githubusercontent.com/zahsa/Glacier/feature/segFormer/analysis/segformer_full_results/prediction_summer_2015.jpg) | ![Winter 2015 SegFormer prediction](https://raw.githubusercontent.com/zahsa/Glacier/feature/segFormer/analysis/segformer_full_results/prediction_winter_2015.jpg) |

| Summer 2020 | Winter 2020 |
|---|---|
| ![Summer 2020 SegFormer prediction](https://raw.githubusercontent.com/zahsa/Glacier/feature/segFormer/analysis/segformer_full_results/prediction_summer_2020.jpg) | ![Winter 2020 SegFormer prediction](https://raw.githubusercontent.com/zahsa/Glacier/feature/segFormer/analysis/segformer_full_results/prediction_winter_2020.jpg) |

### Dataset-count discrepancy

The SegFormer result summary records a source-report header of 21,115 total
patches, but its combined split counts are 17,783 training + 3,166 validation +
3,166 test = 24,115. This README does not choose one total. The four original
run `splits.json` files should be used to resolve the discrepancy before
publication.

## Reproducibility and QA status

The README was checked against repository state and the supplied Phase 1
document using the following rules:

- every completed-work statement points to a committed branch artifact;
- placeholder branches are explicitly marked as placeholders;
- metrics are transcribed from committed CSV/Markdown artifacts or labeled as
  Phase 1 document-reported;
- no uncommitted dataset, model run, or image is described as repository
  evidence;
- all committed Python files on the implementation branches parse successfully;
- both notebooks parse as valid notebook JSON;
- the four SegFormer unit tests pass in an isolated archive of
  `feature/segFormer`;
- Earth Engine, CDS, notebook, and training workflows were not re-run because
  they require external credentials, source datasets, substantial compute, or a
  combination of these; and
- the 21,115 versus 24,115 patch-count conflict is disclosed, not silently
  corrected.

This is a provenance audit, not a guarantee that every remote workflow will
still execute without environment or API updates.

## Requirements by workflow

| Workflow | Main dependencies | External access |
|---|---|---|
| Earth Engine GeoTIFF generation | `earthengine-api` | Earth Engine project and Google Drive |
| ERA5 NetCDF enrichment | `xarray`, `numpy`, `netcdf4`, `h5netcdf`, `pyproj`, `tqdm`, `cdsapi` | Copernicus CDS credentials |
| Interactive visualization | `earthengine-api`, `geemap`, `folium`, `matplotlib`, `pandas`, `ipywidgets`, Jupyter | Earth Engine |
| Index accuracy notebook | `rasterio`, `numpy`, `matplotlib`, `Pillow`, Jupyter | Local rasters and truth masks |
| SegFormer | See [`requirements.txt`](https://github.com/zahsa/Glacier/blob/feature/segFormer/requirements.txt) | Local NetCDF patches; GPU recommended for full training |

Dependencies are not yet consolidated or pinned on `develop`.

## Repository workflow

Create work on a focused branch, commit the code and evidence needed to
reproduce it, and open a pull request into `develop`. Before merging a result:

1. add or update tests;
2. record input schema, configuration, random seed, and environment;
3. commit small machine-readable metrics and representative figures;
4. keep large datasets and checkpoints in documented external storage;
5. state whether numbers are validation, held-out test, smoke-test, or visual
   inspection results; and
6. update the branch-audit table above.

## References

### Data and platform documentation

- [USGS Landsat 8 Level 2, Collection 2, Tier 1 — Earth Engine Data Catalog](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2)
- [ERA5-Land Hourly — Earth Engine Data Catalog](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY)
- [ERA5 Daily Aggregates — Earth Engine Data Catalog](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_DAILY)
- [Exporting images from Google Earth Engine](https://developers.google.com/earth-engine/guides/exporting_images)

### Research cited in the Phase 1 document

- Zhang, M., Wang, X., Shi, C., & Yan, D. (2019).
  [Automated Glacier Extraction Index by Optimization of Red/SWIR and NIR/SWIR
  Ratio Index for Glacier Mapping Using Landsat Imagery](https://doi.org/10.3390/w11061223).
- Aberle, R. et al. (2025).
  [Automated snow cover detection on mountain glaciers using spaceborne imagery
  and machine learning](https://doi.org/10.5194/tc-19-1675-2025).
- Maslov, A. et al. (2024).
  [Globally scalable glacier mapping by deep learning matches expert delineation
  accuracy](https://doi.org/10.1038/s41467-024-54956-x).

The Phase 1 document contains additional related-work citations. Only references
that were independently resolved to a stable publication or official dataset
page are linked here; unresolved titles were not converted into guessed URLs.

## Evidence boundary

This README draws from three evidence classes:

1. **Repository-verified:** tracked code, tests, metrics, and images on the named
   branches.
2. **Phase 1 reported:** text, tables, coordinates, and analyses in the supplied
   `Phase 1.docx`; these are clearly attributed and are not presented as
   independently recomputed.
3. **Official external references:** dataset/platform documentation and
   published papers linked above.

If a statement cannot be traced to one of those classes, it should not be added
as a project result.
