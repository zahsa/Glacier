"""
STEP 1 of 2 - Build a pooled pixel table from BOTH label sources.

    source A : DL4GAM (Sentinel-2, European Alps)      label = mask_all_g_id
    source B : Greenland (Landsat-8, our AOI)          label = GIMP ice mosaic

Summer only, per supervisor instruction. Writes one parquet with a `source`
column so the fitting step can balance and evaluate per source.

Two things this script is careful about:
  * Prevalence differs enormously between sources (DL4GAM ~32% ice, Greenland
    ~1-6%). Sampling is capped per patch so neither source can dominate purely
    by having more pixels; the actual source balancing happens in step 2.
  * Group keys are written per row so step 2 can split without leakage.
    DL4GAM groups by glacier ID. Greenland groups by coarse spatial block,
    because patches overlap at stride 64 and adjacent patches are near-copies.

Also applies the reflectance sanity filter (0 <= reflectance <= 1) that the
diagnostic showed is needed - physically impossible values were reaching the
indices.

Output: pooled_pixel_table.parquet
"""

import os, glob, re
import numpy as np
import pandas as pd
import xarray as xr
import netCDF4 as nc
import rasterio
from pyproj import Transformer

# ============================ CONFIG ============================
# --- source A: DL4GAM (Sentinel-2) ---
DL4GAM_DIR = "/home/rafat/DL4GAM"      # root containing g_XXXX folders
DL4GAM_SCALE = 10000.0                                     # S2 DN -> reflectance
DL4GAM_LABEL = "mask_all_g_id"

# --- source B: Greenland (Landsat-8) + GIMP ---
GREENLAND_DIRS = {                     # summer only
    "2015": "/home/rafat/Greenland_data_v2/2015/summer",
    "2020": "/home/rafat/Greenland_data_v2/2020/summer",
}
GIMP_DIR = "/home/rafat/gimp_nsidc_0714/aoi_mosaics"
GREENLAND_SCALE = 1.0                   # already reflectance 0-1
# Landsat band order in band_data (no long_name in these files)
L8_BANDS = {"red": 0, "green": 1, "blue": 2, "nir": 3, "swir1": 4, "swir2": 5}
GREENLAND_BLOCK = 1024                  # px; spatial block size for grouping

OUT_FILE = "pooled_pixel_table_clamped.parquet"

SAMPLE_PER_PATCH = 2000
MAX_PATCHES_PER_SOURCE = None           # e.g. 3000 to subsample while testing
RANDOM_SEED = 42

K_NBSI = 0.36        # Arreola-Esquivel et al. 2021, published value
INDEX_COLS = ["ndsi", "andsi", "agei", "ndvi", "ndwi", "swi", "nbsi_ms"]

APPLY_REFLECTANCE_FILTER = False  # OFF for the ablation: record refl_ok
                                  # per pixel instead of dropping
# ================================================================


def compute_indices(b2, b3, b4, b8, b11, b12):
    """All seven indices plus the validity mask. Formulas match build_data2.py
    for comparability, EXCEPT that NDSI and NDWI are computed from
    non-negative-clamped bands with a floored denominator, so both stay in
    [-1, 1] as a normalized difference must. Negative reflectance (common over
    snow/water at low sun angle) otherwise sends them to tens of thousands.
    Only NDSI/NDWI are clamped, since they are the selected config; the other
    indices keep their original definitions so earlier runs remain comparable.
    """
    DENOM_FLOOR = 0.01
    g_c  = np.maximum(b3,  0.0)   # clamped green
    n_c  = np.maximum(b8,  0.0)   # clamped NIR
    s1_c = np.maximum(b11, 0.0)   # clamped SWIR1

    with np.errstate(divide="ignore", invalid="ignore"):
        # NDSI, NDWI: clamped + denominator-floored (bounded to [-1, 1])
        ndsi = (g_c - s1_c) / np.maximum(g_c + s1_c, DENOM_FLOOR)
        ndwi = (g_c - n_c)  / np.maximum(g_c + n_c,  DENOM_FLOOR)

        # remaining indices: unchanged from build_data2.py
        csi = b8 / b12
        andsi_raw_ndsi = (b3 - b11) / (b3 + b11)   # ANDSI still uses raw NDSI
        andsi = (csi * andsi_raw_ndsi - 1.0) / (csi * andsi_raw_ndsi + 1.0)
        agei = (0.5 * b4 + 0.5 * b8) / b11
        ndvi = (b8 - b4) / (b8 + b4)
        swi = (b3 * (b8 - b11)) / ((b3 + b8) * (b8 + b11))
        nbsi_ms = K_NBSI * (b3 + b4 + b8) - ((b2 + b12) / b3 + b11)

    idx = {"ndsi": ndsi, "andsi": andsi, "agei": agei, "ndvi": ndvi,
           "ndwi": ndwi, "swi": swi, "nbsi_ms": nbsi_ms}

    denom = csi * andsi_raw_ndsi + 1.0
    valid = np.ones(ndsi.shape, dtype=bool)
    for a in idx.values():
        valid &= np.isfinite(a)
    valid &= (np.abs(denom) > 0.05)      # ANDSI singularity
    valid &= (agei < 50)                 # AGEI upper blow-up
    valid &= (agei > -50)                # AGEI lower blow-up (SWIR1 negative)
    valid &= (b3 > 0.001)                # NBSI-MS divides by green
    valid &= (np.abs(nbsi_ms) < 100)     # NBSI-MS unnormalised

    # Per-pixel reflectance-ok flag, recorded rather than applied so the
    # ablation can switch the filter on and off downstream.
    refl_ok = np.ones(ndsi.shape, dtype=bool)
    for b in (b2, b3, b4, b8, b11, b12):
        refl_ok &= (b >= 0.0) & (b <= 1.0)

    if APPLY_REFLECTANCE_FILTER:
        valid &= refl_ok

    return idx, valid, refl_ok


def sample_rows(idx, valid, label, group, source, rng, refl_ok, is_ocean):
    """Flatten the valid pixels of one patch into rows, capped per patch."""
    if not valid.any():
        return None
    data = {k: idx[k][valid].astype(np.float32) for k in INDEX_COLS}
    data["label"] = label[valid].astype(np.int8)
    data["refl_ok"] = refl_ok[valid].astype(bool)
    data["is_ocean"] = is_ocean[valid].astype(bool)
    df = pd.DataFrame(data)
    df["group"] = group
    df["source"] = source
    if SAMPLE_PER_PATCH and len(df) > SAMPLE_PER_PATCH:
        df = df.sample(n=SAMPLE_PER_PATCH, random_state=int(rng.integers(1 << 31)))
    return df


# ---------------- source A: DL4GAM ----------------
def read_dl4gam(path, rng):
    with xr.open_dataset(path) as ds:
        names = list(ds.band_data.attrs["long_name"])
        lookup = dict(zip(names, list(ds.band.values)))

        def band(n):
            return ds.band_data.sel(band=lookup[n]).values.astype(np.float64) / DL4GAM_SCALE

        idx, valid, refl_ok = compute_indices(band("B2"), band("B3"), band("B4"),
                                              band("B8"), band("B11"), band("B12"))
        if "FILL_MASK" in lookup:
            valid &= (ds.band_data.sel(band=lookup["FILL_MASK"]).values == 1)
        m = ds[DL4GAM_LABEL].values.astype(np.float64)

    # mask_all_g_id: glacier ID where ice, NaN = background
    label = (np.isfinite(m) & (m >= 0)).astype(np.int8)
    is_ocean = np.zeros(label.shape, dtype=bool)   # no ocean in DL4GAM frames
    group = "dl4gam_" + os.path.basename(os.path.dirname(path))   # glacier id
    return sample_rows(idx, valid, label, group, "dl4gam", rng, refl_ok, is_ocean)


# ---------------- source B: Greenland + GIMP ----------------
_GIMP = {}

def load_gimp(year):
    if year in _GIMP:
        return _GIMP[year]
    p = os.path.join(GIMP_DIR, f"gimp_ice_{year}_aoi_3413.tif")
    src = rasterio.open(p)
    tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    _GIMP[year] = (src.read(1), ~src.transform, tf, src.height, src.width)
    src.close()
    print(f"    loaded {os.path.basename(p)}")
    return _GIMP[year]


def read_greenland(path, year, rng):
    ds = nc.Dataset(path)
    arr = np.asarray(ds.variables["band_data"][:], dtype=np.float64) * GREENLAND_SCALE
    lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
    lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
    ds.close()

    idx, valid, refl_ok = compute_indices(arr[L8_BANDS["blue"]],  arr[L8_BANDS["green"]],
                                          arr[L8_BANDS["red"]],   arr[L8_BANDS["nir"]],
                                          arr[L8_BANDS["swir1"]], arr[L8_BANDS["swir2"]])

    # GIMP label by nearest-neighbour lookup; the export shares GIMP's
    # 30 m EPSG:3413 grid so this is an index lookup, not a resample.
    data, inv_tf, tf, H, W = load_gimp(year)
    x, y = tf.transform(lon.ravel(), lat.ravel())
    col, row = inv_tf * (np.asarray(x), np.asarray(y))
    col = np.round(col).astype(np.int64); row = np.round(row).astype(np.int64)
    inside = (row >= 0) & (row < H) & (col >= 0) & (col < W)
    label = np.zeros(row.shape, dtype=np.int8)
    label[inside] = (data[row[inside], col[inside]] > 0).astype(np.int8)
    label = label.reshape(lat.shape)
    valid &= inside.reshape(lat.shape)     # only score inside the mosaic

    # Spatial block grouping. Patch filenames carry xc_/yc_ pixel centres;
    # blocking on those keeps overlapping patches in the same split.
    mt = re.search(r"xc_(\d+)_yc_(\d+)", os.path.basename(path))
    if mt:
        bx = int(mt.group(1)) // GREENLAND_BLOCK
        by = int(mt.group(2)) // GREENLAND_BLOCK
        group = f"gl_{year}_b{bx}_{by}"
    else:
        group = f"gl_{year}_unknown"

    # Ocean flag from the GIMP OCEAN mosaic, same lat/lon lookup as the ice one.
    is_ocean = np.zeros(label.shape, dtype=bool)
    op = os.path.join(GIMP_DIR, f"gimp_ocean_{year}_aoi_3413.tif")
    if os.path.exists(op):
        import rasterio as _rio
        from pyproj import Transformer as _T
        with _rio.open(op) as osrc:
            odata = osrc.read(1); oinv = ~osrc.transform
            otf = _T.from_crs("EPSG:4326", osrc.crs, always_xy=True)
            oH, oW = osrc.height, osrc.width
        ox, oy = otf.transform(lon.ravel(), lat.ravel())
        oc, orow = oinv * (np.asarray(ox), np.asarray(oy))
        oc = np.round(oc).astype(np.int64); orow = np.round(orow).astype(np.int64)
        oin = (orow >= 0) & (orow < oH) & (oc >= 0) & (oc < oW)
        of = np.zeros(orow.shape, dtype=bool)
        of[oin] = odata[orow[oin], oc[oin]] > 0
        is_ocean = of.reshape(lat.shape)

    return sample_rows(idx, valid, label, group, "greenland", rng, refl_ok, is_ocean)


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    frames = []

    # --- DL4GAM ---
    # g_*/ prefix plus .nc suffix, so the inv_r_128_s_64.tar.gz at the top
    # level of DL4GAM_DIR is excluded automatically.
    paths = sorted(glob.glob(os.path.join(DL4GAM_DIR, "g_*", "*.nc")))
    if MAX_PATCHES_PER_SOURCE:
        paths = paths[:MAX_PATCHES_PER_SOURCE]
    print(f"DL4GAM: {len(paths)} patches")
    for i, p in enumerate(paths):
        try:
            df = read_dl4gam(p, rng)
        except Exception as e:
            print(f"  SKIP {os.path.basename(p)}: {e}"); continue
        if df is not None:
            frames.append(df)
        if (i + 1) % 250 == 0:
            print(f"  {i+1}/{len(paths)}")

    # --- Greenland (summer only) ---
    for year, root in GREENLAND_DIRS.items():
        # Non-recursive on purpose: only .nc sitting directly in the season
        # folder, ignoring any subfolders.
        gp = sorted(glob.glob(os.path.join(root, "*.nc")))
        if MAX_PATCHES_PER_SOURCE:
            gp = list(rng.choice(gp, min(MAX_PATCHES_PER_SOURCE, len(gp)), replace=False))
        print(f"Greenland {year} summer: {len(gp)} patches")
        for i, p in enumerate(gp):
            try:
                df = read_greenland(p, year, rng)
            except Exception as e:
                print(f"  SKIP {os.path.basename(p)}: {e}"); continue
            if df is not None:
                frames.append(df)
            if (i + 1) % 250 == 0:
                print(f"  {i+1}/{len(gp)}")

    table = pd.concat(frames, ignore_index=True)

    print(f"\nPooled table: {len(table):,} rows")
    print(table.groupby("source").agg(
        rows=("label", "size"), ice_share=("label", "mean"),
        groups=("group", "nunique")).round(4).to_string())
    print("\nIndex means per source and class:")
    print(table.groupby(["source", "label"])[INDEX_COLS].mean().round(4).to_string())

    table.to_parquet(OUT_FILE, index=False)
    print(f"\nSaved {OUT_FILE}")


if __name__ == "__main__":
    main()
