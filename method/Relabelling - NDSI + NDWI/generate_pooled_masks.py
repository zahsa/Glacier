"""
Generate Greenland glacier masks from the pooled NDSI + NDWI fusion.

Weights and threshold were fitted on pooled DL4GAM + GIMP pixels (source-
balanced, summer only), then the threshold was calibrated on the Greenland
validation split. See pooled_fitted_weights.csv, config "ndsi+ndwi".

    S = intercept + w_ndsi * z(NDSI) + w_ndwi * z(NDWI)
    mask = S >= threshold_greenland

Design decisions from the reflectance-filter ablation:
  * NO reflectance [0,1] filter is applied to the OUTPUT. Over land, excluding
    out-of-range reflectance pixels lowered F1 (0.39 vs 0.55); those pixels
    often still have computable, correct index values, so they are labelled.
    The filter mattered only for the FIT, which is already done.
  * A pixel is valid if its indices are computable: finite NDSI and NDWI and a
    non-degenerate NDSI denominator. That is all NDSI + NDWI require.

Writes the original 6 bands + the new mask + lat/lon, preserving folder and
file names, into DST_ROOT/<year>/<season>/.

Run for all four year-seasons in one pass.
"""

import os, glob
import numpy as np
import netCDF4 as nc

# ============================ CONFIG ============================
SRC_ROOT = "/home/rafat/Greenland_data_v2"
DST_ROOT = "/home/rafat/Greenland_data_pooled_mask"

# All four; the fit was summer-only, so winter masks are model transfer.
YEAR_SEASONS = [("2015", "summer"), ("2015", "winter"),
                ("2020", "summer"), ("2020", "winter")]

OVERWRITE = False     # skip files already present in DST_ROOT
DRY_RUN   = False      # True = report only, write nothing. Run this way first.

# Landsat band order in band_data (no long_name in these files; confirmed).
L8 = {"red": 0, "green": 1, "blue": 2, "nir": 3, "swir1": 4, "swir2": 5}
BAND_LONG_NAMES = ["SR_B4", "SR_B3", "SR_B2", "SR_B5", "SR_B6", "SR_B7"]
SR_SCALE, SR_OFFSET = 1.0, 0.0   # already reflectance 0-1

# ---- Fused mask parameters (pooled_fitted_weights_clamped.csv, ndsi+ndwi) ----
# Clamped fit-only run: NDSI/NDWI computed from non-negative-clamped bands with
# a floored denominator (matching this script's compute()), weights fitted on
# reflectance-filtered training rows, threshold calibrated on all valid
# Greenland validation pixels. Greenland test F1 0.709, precision 0.729,
# recall 0.689 at this threshold.
CONFIG_NAME = "ndsi+ndwi"
INTERCEPT_Z = 0.268783
THRESHOLD   = 0.824667            # Greenland threshold, NOT the DL4GAM 0.514264

WEIGHTS_Z = {"ndsi": 0.422993, "ndwi": -0.153760}
STATS = {"ndsi": (0.140497, 0.508135),
         "ndwi": (-0.002259, 0.266864)}
# ================================================================


def compute(arr):
    """NDSI and NDWI, plus the index-computability validity mask.

    NDSI and NDWI are unbounded when a band goes negative: green+swir1 or
    green+nir can straddle zero, sending a normalized difference to tens of
    thousands. LaSRC produces negative reflectance over snow/water at low sun
    angle, so this is common here. We therefore clamp negative reflectance to 0
    before forming the indices and floor the sum-denominators, which bounds both
    indices to [-1, 1] as a normalized difference must be. (Under the old [0,1]
    reflectance filter this could not happen; fit-only labelling removed that
    filter, so the clamp restores the bound explicitly.)
    """
    green = np.maximum(arr[L8["green"]], 0.0)
    nir   = np.maximum(arr[L8["nir"]],   0.0)
    swir1 = np.maximum(arr[L8["swir1"]], 0.0)

    DENOM_FLOOR = 0.01
    with np.errstate(divide="ignore", invalid="ignore"):
        ndsi = (green - swir1) / np.maximum(green + swir1, DENOM_FLOOR)
        ndwi = (green - nir)   / np.maximum(green + nir,   DENOM_FLOOR)

    valid = np.isfinite(ndsi) & np.isfinite(ndwi)

    idx = {"ndsi": ndsi, "ndwi": ndwi}
    return idx, valid


def fused_mask(idx, valid):
    S = np.full(idx["ndsi"].shape, INTERCEPT_Z, dtype=np.float64)
    for name, w in WEIGHTS_Z.items():
        mean, std = STATS[name]
        S += w * ((idx[name] - mean) / std)
    S = np.where(valid, S, np.nan)
    mask = (S >= THRESHOLD) & valid
    return S.astype(np.float32), mask.astype(np.int8)


def process_file(src_path, dst_path):
    src = nc.Dataset(src_path)
    bd = src.variables["band_data"]
    arr = np.asarray(bd[:], dtype=np.float64) * SR_SCALE + SR_OFFSET

    idx, valid = compute(arr)
    S, mask = fused_mask(idx, valid)

    if DRY_RUN:
        frac = mask.sum() / max(valid.sum(), 1)
        src.close()
        return frac

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    dst = nc.Dataset(dst_path, "w", format="NETCDF4")
    dst.setncatts({a: src.getncattr(a) for a in src.ncattrs()})
    for name, dim in src.dimensions.items():
        dst.createDimension(name, None if dim.isunlimited() else len(dim))

    # Original bands, unchanged
    nbd = dst.createVariable("band_data", bd.dtype, bd.dimensions,
                             zlib=True, complevel=4, fill_value=np.nan)
    nbd[:] = bd[:]
    for a in bd.ncattrs():
        if a != "_FillValue":
            nbd.setncattr(a, bd.getncattr(a))
    nbd.setncattr("long_name", BAND_LONG_NAMES)
    nbd.setncattr("band_order", "red, green, blue, nir, swir1, swir2")

    # lat / lon
    for name in ("lat", "lon"):
        if name not in src.variables:
            continue
        v = src.variables[name]
        nv = dst.createVariable(name, v.dtype, v.dimensions,
                                zlib=True, complevel=4, fill_value=np.nan)
        nv[:] = v[:]
        for a in v.ncattrs():
            if a != "_FillValue":
                nv.setncattr(a, v.getncattr(a))

    # New mask + score + valid
    d2 = ("y", "x")
    m = dst.createVariable("mask_glacier", "i1", d2, zlib=True, complevel=4)
    m[:] = mask
    m.long_name = f"Glacier pseudo-label ({CONFIG_NAME} pooled fusion)"
    m.flag_values = np.array([0, 1], dtype=np.int8)
    m.flag_meanings = "background glacier"
    m.config = CONFIG_NAME
    m.threshold = THRESHOLD
    m.intercept_z = INTERCEPT_Z
    m.weight_ndsi = WEIGHTS_Z["ndsi"]
    m.weight_ndwi = WEIGHTS_Z["ndwi"]
    m.mean_ndsi, m.std_ndsi = STATS["ndsi"]
    m.mean_ndwi, m.std_ndwi = STATS["ndwi"]
    m.source = "pooled_dl4gam_gimp"
    m.source_detail = ("Weights fitted on pooled DL4GAM + GIMP (source-balanced, "
                       "summer, fit-only reflectance filter)")
    m.note = ("Greenland-calibrated threshold. No reflectance filter applied at "
              "labelling; see reflectance ablation.")

    s = dst.createVariable("mask_score", "f4", d2, zlib=True, complevel=4)
    s[:] = S
    s.long_name = "Continuous fused score S (soft pseudo-label)"
    s.threshold = THRESHOLD

    v = dst.createVariable("mask_valid", "i1", d2, zlib=True, complevel=4)
    v[:] = valid.astype(np.int8)
    v.long_name = "1 = NDSI and NDWI both computable at this pixel"
    v.flag_values = np.array([0, 1], dtype=np.int8)
    v.flag_meanings = "invalid valid"

    dst.close()
    src.close()
    return mask.sum() / max(valid.sum(), 1)


def main():
    print(f"Config {CONFIG_NAME}  threshold {THRESHOLD}  (DRY_RUN={DRY_RUN})\n")
    grand = []
    for year, season in YEAR_SEASONS:
        sroot = os.path.join(SRC_ROOT, year, season)
        # Non-recursive: only .nc directly in the season folder.
        files = sorted(glob.glob(os.path.join(sroot, "*.nc")))
        if not files:
            print(f"!! no .nc directly under {sroot}")
            continue
        print(f"{year} {season}: {len(files)} patches")

        ok = skip = fail = 0
        fracs = []
        for i, sp in enumerate(files):
            dp = os.path.join(DST_ROOT, year, season, os.path.basename(sp))
            if not OVERWRITE and not DRY_RUN and os.path.exists(dp):
                skip += 1
                continue
            try:
                fr = process_file(sp, dp)
                fracs.append(fr); ok += 1
                if i < 2 or (i + 1) % 500 == 0:
                    print(f"    [{i+1}/{len(files)}] glacier={fr:.1%} of valid")
            except Exception as e:
                fail += 1
                print(f"    FAIL {os.path.basename(sp)}: {e}")

        if fracs:
            f = np.array(fracs)
            print(f"    -> {year} {season}: mean glacier {f.mean():.2%}  "
                  f"min {f.min():.2%}  max {f.max():.2%}  "
                  f"(ok {ok} skip {skip} fail {fail})")
            grand.append((f"{year} {season}", f.mean(), len(fracs)))
        print()

    if grand:
        print("=== summary (mean glacier fraction per set) ===")
        for name, mean, n in grand:
            print(f"  {name:14s} {mean:.2%}   ({n} patches)")
    if not DRY_RUN:
        print(f"\nOutput root: {DST_ROOT}")


if __name__ == "__main__":
    main()
