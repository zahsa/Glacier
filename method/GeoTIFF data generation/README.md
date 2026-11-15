# Generate Landsat and ERA5 GeoTIFF Training Data

This branch uses Google Earth Engine to build geospatial image stacks around a configured study point and export them as GeoTIFF files to Google Drive.

## Scripts

- `create_geotiff_data.py` — exports RGB, NDSI, FMASK snow, AGEI binary/continuous/sigmoid masks, ERA5 climate aggregates, longitude, and latitude.
- `create_geotiff_data_sigmoid_added.py` — extends the stack with normalized NDSI/AGEI, a combined score, sigmoid snow probability, confidence, and high/medium/low pseudo-label masks.
- `readme.txt` — original execution notes.

## Requirements

```bash
pip install earthengine-api
earthengine authenticate
```

The scripts require access to Google Earth Engine and permission to export to Google Drive.

## Configuration

Edit the constants at the top of the chosen script, including:

- `RUN_NAME` / Drive folder name
- Earth Engine project ID
- study longitude and latitude
- analysis year and spatial extent
- NDSI and AGEI thresholds

The current workflow builds a Landsat 8 Collection 2 Level 2 summer composite, applies QA masking/scaling, and joins mean/summed ERA5-Land hourly climate variables for the same season.

## Run

```bash
python "method/GeoTIFF data generation/create_geotiff_data.py"
```

or:

```bash
python "method/GeoTIFF data generation/create_geotiff_data_sigmoid_added.py"
```

The script starts an asynchronous `ee.batch.Export.image.toDrive` task. Monitor it in the Earth Engine Tasks interface and wait for completion before looking in Drive.

## Exported bands

The extended script exports RGB reflectance; NDSI, normalized NDSI, AGEI, normalized AGEI, and their combined index; snow probability and confidence; pseudo-label masks; NDSI, FMASK, and AGEI masks; ERA5 2 m temperature, snow depth, snowfall, and total precipitation; and pixel longitude/latitude.

## Data images

No exported GeoTIFF or rendered preview is committed on this branch. After export, inspect the band names and projection, then render representative RGB, probability, and mask panels before using the files for training.

## Notes

- Earth Engine exports are remote and may take time or fail because of quota, region size, or pixel limits.
- The output is a multi-band analytical raster; GIS software may not automatically display it as a natural-colour image.
- Validate threshold direction and the sigmoid response against known snow/non-snow samples before treating pseudo-labels as ground truth.
