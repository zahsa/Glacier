# Interactive Landsat 8 and ERA5 Glacier Visualization

This branch provides a Jupyter/Colab workflow for interactively comparing Landsat 8 imagery and spectral-index change with ERA5 climate trends.

## Branch contents

- `method/Landsat_8nERA5.ipynb` — Earth Engine analysis, widgets, maps, plots, statistics, and optional exports.

## Features

- Eight predefined glacier regions plus a custom bounding box.
- Configurable start/end years, season, and maximum Landsat cloud cover.
- NDSI, NDVI, NDWI, and NDMI spectral indices.
- ERA5 temperature, precipitation, snow depth, surface pressure, and 10 m wind components.
- Optional Landsat QA cloud/shadow masking.
- Side-by-side interactive RGB comparison, change layers, summary statistics, and annual climate trend plots.

## Requirements

The notebook is designed for Google Colab but can run in a configured local Jupyter environment.

```bash
pip install earthengine-api geemap folium matplotlib pandas ipywidgets jupyter
```

You need access to Google Earth Engine. The notebook initializes the project `glacier-change-detection`; replace that project ID if necessary.

## Run

```bash
jupyter notebook method/Landsat_8nERA5.ipynb
```

Authenticate when prompted, choose parameters in the widget panel, and run the analysis. The default local output path in the notebook is `/content/interactive_analysis`, which is suitable for Colab; change it for local use.

## Data products

The workflow uses Earth Engine collections `LANDSAT/LC08/C02/T1_L2` and `ECMWF/ERA5/DAILY`. It can display an interactive split map and create a climate time-series plot. Optional exports write analysis results from the notebook.

The committed notebook contains a live widget-view output but no portable PNG/JPEG result. Because widget state depends on Jupyter and Earth Engine, there is no static data image to embed in this README.

## Limitations

- The workflow selects the least-cloudy single Landsat scene in each comparison period rather than a seasonal composite.
- Earth Engine collection names and band availability should be rechecked if the service changes.
- Winter spans calendar years; inspect the selected dates when interpreting year-to-year results.
