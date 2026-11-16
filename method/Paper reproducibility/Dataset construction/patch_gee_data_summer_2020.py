"""
=============================================================================
Create Patches from Earth Engine GeoTIFFs — SUMMER 2020
(produced Greenland_data_v2/2020/summer)
=============================================================================
Slices the 26-band TIFFs from "GEE export script - summer 2020.py" into 256x256
patches and attaches a date attribute so the CDS API scripts can fetch ERA5.

Values set to match the run that produced the v2 set, verified against its data:
  INPUT_DIR       0410__greenland_2020  (the 4 TIFFs)
  OUTPUT_DIR      0410__greenland_2020/summer_patched_tiffs_r_128_s_64
  COMPOSITE_DATE  20200801T000000  == attrs['fn'] on the v2 patches
  Nodata test `== -9999` only and uncompressed output, as the v2 set shows.
  Both are deliberate: changing either changes which patches exist.

After patching, prunes any patch whose lat or lon median is NaN. This is the
rule from delete_nan_patches.py, which was run on this set after the patcher;
without it you get 952 patches instead of 757 on tile 6656-6656. Verified
2026-09-16: patcher + prune reproduces that tile's v2 filenames exactly, and 20
sampled patches match band_data/lon/lat/fn bit for bit.

Refuses to write into a non-empty OUTPUT_DIR — the local copy of this set has
since gained GIMP / ITS_LIVE / U-Net variables and must not be overwritten.
=============================================================================
"""

import rioxarray
import xarray as xr
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count
import time
import warnings

BASE = Path.home() / "Courses/MLDEV Research/data/0410__greenland_2020"
INPUT_DIR = BASE
OUTPUT_DIR = BASE / "summer_patched_tiffs_r_128_s_64"
OUTPUT_DIR.mkdir(exist_ok=True)

PATCH_RADIUS = 128       
PATCH_SIZE = PATCH_RADIUS * 2  
STRIDE = 64              
NO_DATA_VAL = -9999

# Tag for mid-summer 2020
COMPOSITE_DATE = "20200801T000000"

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
                
                # Skip empty patches
                if (patch_da[0].values == NO_DATA_VAL).mean() > 0.1:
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
                ds_patch.to_netcdf(patch_path)
                
                patch_files.append(patch_name)
                patch_idx += 1

        da.close()
        return f"OK: {tiff_path.name} -> {len(patch_files)} patches"
    except Exception as e:
        return f"ERROR processing {tiff_path.name}: {e}"

def is_nan_located(nc_path):
    """delete_nan_patches.py rule: NaN median lat or lon, or unreadable."""
    try:
        with xr.open_dataset(nc_path, decode_times=False) as ds:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                return bool(np.isnan(np.nanmedian(ds['lat'].values)) or
                            np.isnan(np.nanmedian(ds['lon'].values)))
    except Exception:
        return True

def prune_nan_patches():
    files = sorted(OUTPUT_DIR.glob("*.nc"))
    with Pool(processes=cpu_count()) as pool:
        flags = pool.map(is_nan_located, files)
    doomed = [f for f, bad in zip(files, flags) if bad]
    for f in doomed:
        f.unlink()
    print(f"Pruned {len(doomed)} NaN-located patches; {len(files) - len(doomed)} remain.")

def main():
    if any(OUTPUT_DIR.glob("*.nc")):
        print(f"ABORT: '{OUTPUT_DIR}' already holds patches. Move them or change OUTPUT_DIR.")
        return
    if not INPUT_DIR.exists():
        print(f"ERROR: The input folder '{INPUT_DIR}' does not exist! Did you create it?")
        return
        
    tiff_files = list(INPUT_DIR.glob("*.tif*"))
    if not tiff_files: 
        print(f"ERROR: The folder '{INPUT_DIR}' exists, but there are no .tif files inside it!")
        return
        
    t0 = time.time()
    print(f"Found {len(tiff_files)} TIFF files. Starting patching...")
    with Pool(processes=min(len(tiff_files), cpu_count())) as pool:
        results = pool.map(patch_single_tiff, tiff_files)
    for r in results: print(r)
    prune_nan_patches()
    print(f"Finished in {time.time() - t0:.1f} seconds.")

if __name__ == "__main__":
    main()