"""
=============================================================================
Create Patches from Earth Engine GeoTIFFs — WINTER 2020 re-export
=============================================================================
Derived from patch_gee_data.py (now patch_gee_data_summer_2020.py). Differences, all deliberate:

  1. INPUT_DIR / OUTPUT_DIR are ABSOLUTE. The original used relative paths and
     had to be run from the right cwd.
  2. COMPOSITE_DATE = "20200315T000000" — matches the attrs['fn'] already on the
     existing winter-2020 patches, so the downstream ERA5 (CDS) scripts see the
     same date they always have. THIS CONSTANT IS A HARDCODED LABEL WITH NO
     CONNECTION TO THE IMAGERY. Getting it wrong is what produced the
     summer/winter hybrid folder. Verified against the existing set before use.
  3. Output is written with zlib compression (complevel=4). The original wrote
     uncompressed NetCDF, which is why the archive reached 408 GB and had to be
     recompressed later. complevel=4 is what recompress_netcdf.py produced and
     what the _newmask folders already use, so this matches the rest of the
     archive. Readers are unaffected.

Everything else — patch geometry, the >10% nodata rule on band 0, band indices
(0-5 optical, 24 lon, 25 lat), filename convention — is unchanged.
=============================================================================
"""

import rioxarray
import xarray as xr
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count
import time

BASE = Path.home() / "Courses/MLDEV Research/data/0410__greenland_winter_2020"
INPUT_DIR  = BASE / "tiffs"
OUTPUT_DIR = BASE / "patched_tiffs_winter_2020_r_128_s_64"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATCH_RADIUS = 128
PATCH_SIZE = PATCH_RADIUS * 2
STRIDE = 64
NO_DATA_VAL = -9999

# Winter 2020 composite: Landsat + ERA5 window Feb 15 - Apr 15 2020.
# Tag matches the existing winter-2020 set (checked 2026-09-09).
COMPOSITE_DATE = "20200315T000000"

COMP = dict(zlib=True, complevel=4)


def patch_single_tiff(tiff_path):
    print(f"Processing {tiff_path.name}...")
    try:
        da = rioxarray.open_rasterio(tiff_path)
        ny, nx = da.shape[1], da.shape[2]
        file_id = tiff_path.stem
        patch_files = []
        patch_idx = 0

        for cy in range(PATCH_RADIUS, ny - PATCH_RADIUS + 1, STRIDE):
            for cx in range(PATCH_RADIUS, nx - PATCH_RADIUS + 1, STRIDE):
                y_start = cy - PATCH_RADIUS
                x_start = cx - PATCH_RADIUS

                patch_da = da.isel(x=slice(x_start, x_start + PATCH_SIZE), y=slice(y_start, y_start + PATCH_SIZE))

                # Skip empty patches.
                # The original only tested == -9999. This export writes nodata as
                # NaN (despite declaring -9999 in the TIFF tag), so that test never
                # fired and 21.7% of patches came out fully empty. Reject on either
                # representation.
                b0 = patch_da[0].values
                invalid = (b0 == NO_DATA_VAL) | ~np.isfinite(b0)
                if invalid.mean() > 0.1:
                    continue

                ds_patch = xr.Dataset()

                # Extract only the 6 optical bands
                optical_data = patch_da.values[0:6].astype(np.float32)
                optical_data[optical_data == NO_DATA_VAL] = np.nan
                ds_patch['band_data'] = (('band', 'y', 'x'), optical_data)

                # Add Lon / Lat
                ds_patch['lon'] = (('y', 'x'), patch_da.values[24].astype(np.float32))
                ds_patch['lat'] = (('y', 'x'), patch_da.values[25].astype(np.float32))

                # Add the Date Attribute for the ERA5 Scanner!
                ds_patch.attrs['fn'] = COMPOSITE_DATE

                patch_name = f"{file_id}_patch_{patch_idx}_xc_{cx}_yc_{cy}.nc"
                patch_path = OUTPUT_DIR / patch_name
                enc = {v: COMP for v in ds_patch.data_vars}
                ds_patch.to_netcdf(patch_path, encoding=enc)

                patch_files.append(patch_name)
                patch_idx += 1

        da.close()
        return f"OK: {tiff_path.name} -> {len(patch_files)} patches"
    except Exception as e:
        return f"ERROR processing {tiff_path.name}: {e}"


def main():
    if not INPUT_DIR.exists():
        print(f"ERROR: The input folder '{INPUT_DIR}' does not exist!")
        return

    tiff_files = sorted(INPUT_DIR.glob("*.tif*"))
    if not tiff_files:
        print(f"ERROR: '{INPUT_DIR}' exists, but there are no .tif files inside it!")
        return

    if len(tiff_files) != 4:
        print(f"WARNING: expected 4 tiles, found {len(tiff_files)}. "
              f"A partial set is what broke winter 2020 the first time.")

    t0 = time.time()
    print(f"Found {len(tiff_files)} TIFF files. COMPOSITE_DATE={COMPOSITE_DATE}")
    print(f"Output -> {OUTPUT_DIR}")
    with Pool(processes=min(len(tiff_files), cpu_count())) as pool:
        results = pool.map(patch_single_tiff, tiff_files)
    for r in results:
        print(r)
    print(f"Finished in {time.time() - t0:.1f} seconds.")


if __name__ == "__main__":
    main()
