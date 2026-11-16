"""Pass 1 of 2: accumulate mask statistics over every patch, per year-season.

Separated from plotting so figures can be re-cut without re-reading 56 GB.
Writes one .npz per set into --outdir.

What it accumulates
    score_hist        histogram of mask_score over valid pixels (fixed bins)
    frac              per-patch glacier fraction of valid pixels -- the same
                      quantity generate_pooled_masks.py reports, so the means
                      reproduce 4.50 / 3.94 / 44.38 / 25.53
    valid_frac        per-patch valid fraction
    invalid_grid      invalid and total pixel counts binned by PATCH CENTRE, for
                      the spatial view of where invalid pixels fall. Binning the
                      pixels themselves does not work: a pixel is invalid because
                      a band is missing, and where a band is missing Earth Engine
                      usually wrote no lat/lon either, so 98.5% of invalid pixels
                      have no coordinates to place them at. The patch still has a
                      location, so each patch is placed at the median of its finite
                      lat/lon and contributes its own invalid and total counts
    gimp_frac         per-patch GIMP ice / ocean fraction, used to pick the
                      qualitative-panel patches (mosaic lookup, same index
                      method as 03_add_gimp_labels.py -- both grids are
                      EPSG:3413 at 30 m, so this is nearest-neighbour, not a
                      resample)

Note on overlap: patches are 256 px on a 64 px stride, so they overlap 16x, and
the overlap is NOT uniform -- interior pixels appear in up to 16 patches while
pixels near the AOI edge or near nodata appear in fewer. So pixel-level
statistics (the score histogram, the valid fraction, the spatial map) are
accumulated over the CENTRE 64x64 CROP ONLY, which tiles the AOI exactly once
at a 64 px stride. That is the same convention behind every GIMP number in
RESULTS.md. Per-patch statistics are a different case -- one patch is one
sample -- so the glacier fraction is reported over the FULL patch, matching the
means generate_pooled_masks.py prints (4.50 / 3.94 / 44.38 / 25.53). The
cropped per-patch fraction is saved alongside it as frac_crop for comparison.

    python3 collect_mask_stats.py --workers 32 -o stats/
"""
import argparse, glob, os
from functools import partial
from multiprocessing import Pool

import numpy as np
import netCDF4 as nc
import rasterio
from pyproj import Transformer

ROOT = os.path.expanduser("~/Greenland_data_pooled_mask")
GIMP = os.path.expanduser("~/gimp_nsidc_0714/aoi_mosaics")
SETS = [("2015", "summer"), ("2015", "winter"), ("2020", "summer"), ("2020", "winter")]

THRESHOLD = 0.824667
CROP = 64            # centre crop for pixel-level stats; 64 == the patch stride
# S is bounded: both indices are in [-1, 1] by construction (clamp + denominator
# floor), so S lies in about [-1.26, 1.56]. These bins cover it with headroom.
S_LO, S_HI, S_BINS = -1.6, 2.0, 720
LAT_BINS = np.arange(58.0, 84.01, 0.10)
LON_BINS = np.arange(-75.0, -10.0, 0.25)

_G = {}


def _init(epoch):
    with rasterio.open(f"{GIMP}/gimp_ice_{epoch}_aoi_3413.tif") as s:
        _G["ice"], tr = s.read(1), s.transform
    with rasterio.open(f"{GIMP}/gimp_ocean_{epoch}_aoi_3413.tif") as s:
        _G["ocean"] = s.read(1)
    _G["inv"] = ~tr
    _G["shape"] = _G["ice"].shape
    _G["tf"] = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)


def _gimp(lat, lon):
    ok = (np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180))
    ice = np.zeros(lat.shape, bool); oc = np.zeros(lat.shape, bool)
    if not ok.any():
        return ice, oc, ok
    x, y = _G["tf"].transform(lon[ok], lat[ok])
    col, row = _G["inv"] * (x, y)
    col = np.floor(col).astype(np.int64); row = np.floor(row).astype(np.int64)  # corners, not centres
    h, w = _G["shape"]
    inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    idx = np.where(ok)
    r, c = row[inside], col[inside]
    sel = (idx[0][inside], idx[1][inside])
    ice[sel] = _G["ice"][r, c] == 1
    oc[sel] = _G["ocean"][r, c] == 1
    good = np.zeros(lat.shape, bool); good[sel] = True
    return ice, oc, good


def _crop(a):
    if not CROP:
        return a
    h, w = a.shape[-2:]
    i, j = (h - CROP) // 2, (w - CROP) // 2
    return a[..., i:i + CROP, j:j + CROP]


def _one(path):
    d = nc.Dataset(path)
    S = np.asarray(d["mask_score"][:], dtype=np.float32)
    m = np.asarray(d["mask_glacier"][:]).astype(bool)
    v = np.asarray(d["mask_valid"][:]).astype(bool)
    lat = np.asarray(d["lat"][:], dtype=np.float64)
    lon = np.asarray(d["lon"][:], dtype=np.float64)
    d.close()

    # Per-patch glacier fraction: FULL patch, to match the generator's numbers.
    nval = int(v.sum())
    frac = (m & v).sum() / nval if nval else np.nan

    # Everything pixel-level: centre crop, so the AOI is counted exactly once.
    Sc, mc, vc = _crop(S), _crop(m), _crop(v)
    latc, lonc = _crop(lat), _crop(lon)
    hist = np.histogram(np.clip(Sc[vc], S_LO, S_HI), bins=S_BINS, range=(S_LO, S_HI))[0]
    nvc = int(vc.sum())
    frac_crop = (mc & vc).sum() / nvc if nvc else np.nan

    # Locate the whole patch, then attribute all of its pixels to that cell.
    geo = np.isfinite(lat) & np.isfinite(lon)
    if geo.any():
        plat = np.array([np.median(lat[geo])]); plon = np.array([np.median(lon[geo])])
        inv_h = np.histogram2d(plat, plon, bins=[LAT_BINS, LON_BINS],
                               weights=np.array([float(vc.size - nvc)]))[0]
        tot_h = np.histogram2d(plat, plon, bins=[LAT_BINS, LON_BINS],
                               weights=np.array([float(vc.size)]))[0]
    else:
        inv_h = np.zeros((len(LAT_BINS) - 1, len(LON_BINS) - 1))
        tot_h = np.zeros_like(inv_h)

    ice, oc, good = _gimp(lat, lon)
    ng = max(int(good.sum()), 1)
    return (hist, frac, frac_crop, nvc / vc.size, inv_h, tot_h,
            float((ice & good).sum()) / ng, float((oc & good).sum()) / ng,
            os.path.basename(path))


def run(year, season, workers, outdir):
    files = sorted(glob.glob(os.path.join(ROOT, year, season, "*.nc")))
    print(f"{year} {season}: {len(files):,} patches", flush=True)
    hist = np.zeros(S_BINS, np.int64)
    inv = np.zeros((len(LAT_BINS) - 1, len(LON_BINS) - 1), np.int64)
    tot = np.zeros_like(inv)
    frac, fcrop, vfrac, gi, go, names = [], [], [], [], [], []

    with Pool(workers, initializer=_init, initargs=(year,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, files, chunksize=32), 1):
            h, f, fc, vf, ih, th, fi, fo, nm = r
            hist += h; inv += ih.astype(np.int64); tot += th.astype(np.int64)
            frac.append(f); fcrop.append(fc); vfrac.append(vf)
            gi.append(fi); go.append(fo); names.append(nm)
            if i % 2000 == 0:
                print(f"   {i:,}/{len(files):,}", flush=True)

    frac = np.array(frac, np.float64)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"stats_{year}_{season}.npz")
    np.savez_compressed(
        out, hist=hist, s_lo=S_LO, s_hi=S_HI, s_bins=S_BINS, threshold=THRESHOLD,
        frac=frac, frac_crop=np.array(fcrop), valid_frac=np.array(vfrac),
        crop=CROP, invalid=inv, total=tot,
        lat_bins=LAT_BINS, lon_bins=LON_BINS,
        gimp_ice=np.array(gi), gimp_ocean=np.array(go), names=np.array(names))
    fc = np.array(fcrop, np.float64)
    print(f"   -> mean glacier {np.nanmean(frac):.2%} (full patch, matches the generator)"
          f"   {np.nanmean(fc):.2%} (centre {CROP})"
          f"   fully negative {100*np.mean(frac[np.isfinite(frac)] <= 0):.1f}%"
          f"   valid {np.mean(vfrac):.2%}   [{out}]\n", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("-o", "--outdir", default="stats")
    ap.add_argument("--only", default=None, help="e.g. 2020_summer")
    ap.add_argument("--crop", type=int, default=CROP,
                    help="centre crop for pixel-level stats; 0 = whole patch")
    a = ap.parse_args()
    CROP = a.crop
    for y, s in SETS:
        if a.only and a.only != f"{y}_{s}":
            continue
        run(y, s, a.workers, a.outdir)
