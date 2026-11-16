# Add ERA5 Climate Variables to Glacier NetCDF Patches

This branch implements a three-step pipeline that scans geospatial NetCDF patches, downloads matching ERA5 reanalysis data, and writes daily climate variables back into each patch.

## Pipeline

1. `Era5_step_1_scan.py` scans `.nc` files, extracts dates, Sentinel tile identifiers, coordinate bounds, and CRS information, and writes `era5_download_manifest_2015.json`.
2. `Era5_step_2_download.py` derives the geographic request area, downloads hourly ERA5 single-level data through the Copernicus Climate Data Store API, aggregates it to daily values, and writes JSON lookup files.
3. `Era5_step_3_add_to_nc.py` matches each source patch by date/tile and adds the ERA5 variables to copied NetCDF files using four worker processes.

## Climate variables

The download includes daily temperature, dewpoint, skin temperature, precipitation, snowfall, shortwave and longwave radiation terms, surface pressure, 10 m wind components, snow depth, and total cloud cover. Mean aggregation is used for state variables; accumulated precipitation, snowfall, and radiation use daily sums.

## Requirements

```bash
pip install xarray numpy netcdf4 h5netcdf pyproj tqdm cdsapi
```

Configure CDS credentials before Step 2. See the Copernicus CDS API setup instructions for the required API key file.

## Configuration

All three scripts currently use:

```python
DATASET_ROOT = Path("inv_r_128_s_64")
```

Change this path and the year-specific output names if processing another dataset or year. Step 1 expects `x` and `y` coordinates plus an `fn` attribute containing a date and, when available, a tile code such as `T12ABC`.

## Run

From the repository root:

```bash
python "method/ERA5 variables/Era5_step_1_scan.py"
python "method/ERA5 variables/Era5_step_2_download.py"
python "method/ERA5 variables/Era5_step_3_add_to_nc.py"
```

Review each step's summary before continuing. In particular, confirm that dates, latitude/longitude values, and the ERA5 bounding box are reasonable before downloading data.

## Outputs

- `era5_download_manifest_2015.json` — grouped source-file inventory.
- `era5_downloads_2015/` — downloaded and extracted ERA5 files.
- `era5_daily_values_2015.json` and `era5_group_values_2015.json` — daily/location lookups used by Step 3.
- the Step 3 output directory — NetCDF patches enriched with ERA5 variables.

The branch contains code only; no source data, completed NetCDF outputs, or data images are committed.

## Operational notes

- Step 1 is intentionally single-process to avoid Windows HDF5/IPC deadlocks.
- Downloads require network access and may consume CDS quota and local storage.
- Keep an untouched copy of the original dataset and validate a small subset before a full run.
