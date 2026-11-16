"""
=============================================================================
Re-patch the 2015 SLIM 11-BAND exports with the corrected nodata filter
=============================================================================
Copy of nn-NBSI_NS/patch_gee_data_slim.py (removed 2026-09-16). One behavioural change:

  THE NODATA FILTER. The original tested only `== -9999`. These exports write
  nodata as NaN while still declaring -9999 in the TIFF tag, so that test
  matched nothing and completely empty patches passed straight through. The
  2015 summer set carries 1,280 patches that are >10% empty, 72 of them
  entirely NaN — Sormeh found one independently (patch_18_xc_1280_yc_128).

  Now rejects on either representation:
      invalid = (b0 == NO_DATA_VAL) | ~np.isfinite(b0)

Also writes zlib complevel=4 (the original wrote uncompressed), matching the
rest of the archive. Everything else — geometry, band positions, filename
convention, the season guard, the NaN prune — is unchanged.

Outputs to *_fixed folders. Nothing existing is overwritten.

Set SEASON below and run. Verified against the deployed sets:
  summer -> fn 20150801T000000      winter -> fn 20150315T000000
=============================================================================
"""

import rioxarray
import xarray as xr
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count
import time, sys

# ============================== CONFIG ==============================
SEASON = "summer"          # "summer" or "winter"

_ROOT = Path.home() / "Courses/MLDEV Research/data"
_CFG = {
    "summer": dict(
        indir=_ROOT / "0410__greenland_summer_2015",
        out=_ROOT / "0410__greenland_summer_2015/patched_tiffs_summer_2015_r_128_s_64_fixed",
        date="20150801T000000",
    ),
    "winter": dict(
        indir=_ROOT / "0410__greenland_winter_2015",
        out=_ROOT / "0410__greenland_winter_2015/patched_tiffs_winter_2015_r_128_s_64_fixed",
        date="20150315T000000",
    ),
}
INPUT_DIR = _CFG[SEASON]["indir"]
OUTPUT_DIR = _CFG[SEASON]["out"]
COMPOSITE_DATE = _CFG[SEASON]["date"]

PATCH_RADIUS = 128
PATCH_SIZE = PATCH_RADIUS * 2
STRIDE = 64
NO_DATA_VAL = -9999

LON_BAND, LAT_BAND = 9, 10       # slim export: ERA5 removed upstream
EXPECTED_BANDS = 11

PRUNE_NAN = True                 # same rule as delete_nan_patches.py
COMP = dict(zlib=True, complevel=4)
# ====================================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def patch_single_tiff(tiff_path):
    print(f"Processing {tiff_path.name}...")
    try:
        da = rioxarray.open_rasterio(tiff_path)
        nb, ny, nx = da.shape
        if nb != EXPECTED_BANDS:
            return (f"REFUSED {tiff_path.name}: has {nb} bands, expected {EXPECTED_BANDS}. "
                    f"If this is a 26-band export, use patch_gee_data_summer_2020.py / patch_gee_data_winter_2020.py.")
        file_id = tiff_path.stem
        n = kept = skipped = 0
        for cy in range(PATCH_RADIUS, ny - PATCH_RADIUS + 1, STRIDE):
            for cx in range(PATCH_RADIUS, nx - PATCH_RADIUS + 1, STRIDE):
                y0, x0 = cy - PATCH_RADIUS, cx - PATCH_RADIUS
                patch_da = da.isel(x=slice(x0, x0 + PATCH_SIZE),
                                   y=slice(y0, y0 + PATCH_SIZE))

                # THE FIX: nodata arrives as NaN here, not -9999.
                b0 = patch_da[0].values
                invalid = (b0 == NO_DATA_VAL) | ~np.isfinite(b0)
                if invalid.mean() > 0.1:
                    skipped += 1
                    continue

                ds_patch = xr.Dataset()
                optical = patch_da.values[0:6].astype(np.float32)
                optical[optical == NO_DATA_VAL] = np.nan
                ds_patch['band_data'] = (('band', 'y', 'x'), optical)
                ds_patch['lon'] = (('y', 'x'), patch_da.values[LON_BAND].astype(np.float32))
                ds_patch['lat'] = (('y', 'x'), patch_da.values[LAT_BAND].astype(np.float32))
                ds_patch.attrs['fn'] = COMPOSITE_DATE

                name = f"{file_id}_patch_{n}_xc_{cx}_yc_{cy}.nc"
                enc = {v: COMP for v in ds_patch.data_vars}
                ds_patch.to_netcdf(OUTPUT_DIR / name, encoding=enc)
                n += 1
                kept += 1
        da.close()
        return f"OK: {tiff_path.name} -> {kept} patches kept, {skipped} rejected as empty"
    except Exception as e:
        return f"ERROR processing {tiff_path.name}: {e}"


def prune_nan():
    """Same criterion as delete_nan_patches.py: NaN median lat/lon => corrupt."""
    files = sorted(OUTPUT_DIR.glob("*.nc"))
    print(f"\nPruning {len(files)} patches (NaN lat/lon)...")
    removed = 0
    for i, f in enumerate(files, 1):
        bad = False
        try:
            with xr.open_dataset(f, decode_times=False) as ds:
                with np.errstate(all="ignore"):
                    if np.isnan(np.nanmedian(ds['lat'].values)) or \
                       np.isnan(np.nanmedian(ds['lon'].values)):
                        bad = True
        except Exception:
            bad = True
        if bad:
            f.unlink(); removed += 1
    print(f"Pruned {removed}; {len(files) - removed} patches remain.")


def main():
    # Guard: the date must match the season in the folder name. The hardcoded
    # date is how the 2015 seasons got crossed the first time.
    season = "winter" if "winter" in str(OUTPUT_DIR).lower() else \
             "summer" if "summer" in str(OUTPUT_DIR).lower() else None
    month = COMPOSITE_DATE[4:6]
    if season == "winter" and month not in ("02", "03", "04"):
        sys.exit(f"ABORT: OUTPUT_DIR says winter but COMPOSITE_DATE={COMPOSITE_DATE}")
    if season == "summer" and month not in ("06", "07", "08", "09"):
        sys.exit(f"ABORT: OUTPUT_DIR says summer but COMPOSITE_DATE={COMPOSITE_DATE}")

    if not INPUT_DIR.exists():
        print(f"ERROR: input folder '{INPUT_DIR}' does not exist!"); return
    tiffs = sorted(INPUT_DIR.glob("*.tif*"))
    if not tiffs:
        print(f"ERROR: no .tif files in '{INPUT_DIR}'!"); return

    t0 = time.time()
    print(f"SEASON={SEASON}  fn={COMPOSITE_DATE}")
    print(f"Found {len(tiffs)} TIFF(s). Output -> {OUTPUT_DIR}")
    with Pool(processes=min(len(tiffs), cpu_count())) as pool:
        for r in pool.map(patch_single_tiff, tiffs):
            print(" ", r)
    if PRUNE_NAN:
        prune_nan()
    print(f"Finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
