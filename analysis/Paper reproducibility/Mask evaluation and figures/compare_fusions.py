"""Initial (ANDSI+AGEI) vs pooled (NDSI+NDWI) fusion, one scorer, one basis.

The comparison in the manuscript currently stitches together two measurements
made under different validity conventions, which is exactly what a reviewer
picks at. Both mask trees now cover the same 40,836 patches, so the comparison
can be made directly.

Basis. The primary numbers use a COMMON validity: a pixel counts only where
both rules could be computed and GIMP covers it. That is the only way the two
are scored on identical pixels -- their own validity masks differ (the initial
rule needs AGEI, which is undefined where SWIR1 goes to zero, i.e. over bright
ice). Each rule's own-validity numbers are also reported, since those describe
what each actually delivers.

Zones. GIMP carries an ocean mask, and open water is the dominant false
positive for the initial rule, so metrics are given over all pixels and over
land only.

Centre 64x64 crop, so the area of interest is counted exactly once at the
64 px patch stride.

Winter is computed but should not be read as accuracy: GIMP maps ice-sheet
extent while the indices respond to any snow signature, and in winter those
are different things.

    python3 compare_fusions.py --workers 32 -o fusion_comparison.csv
"""
import argparse, glob, os
from multiprocessing import Pool

import numpy as np
import netCDF4 as nc
import rasterio
from pyproj import Transformer

AA = os.path.expanduser("~/Greenland_data_andsi_agei_mask")
PL = os.path.expanduser("~/Greenland_data_pooled_mask")
GIMP = os.path.expanduser("~/gimp_nsidc_0714/aoi_mosaics")
SETS = [("2015", "summer"), ("2015", "winter"), ("2020", "summer"), ("2020", "winter")]
CROP = 64
_G = {}


def _init(epoch):
    with rasterio.open(f"{GIMP}/gimp_ice_{epoch}_aoi_3413.tif") as s:
        _G["ice"], tr = s.read(1), s.transform
    with rasterio.open(f"{GIMP}/gimp_ocean_{epoch}_aoi_3413.tif") as s:
        _G["ocean"] = s.read(1)
    _G["inv"] = ~tr
    _G["shape"] = _G["ice"].shape
    _G["tf"] = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)


def _crop(a):
    h, w = a.shape[-2:]
    i, j = (h - CROP) // 2, (w - CROP) // 2
    return a[..., i:i + CROP, j:j + CROP]


def _gimp(lat, lon):
    ice = np.zeros(lat.shape, bool); oc = np.zeros(lat.shape, bool)
    cov = np.zeros(lat.shape, bool)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    if not ok.any():
        return ice, oc, cov
    x, y = _G["tf"].transform(lon[ok], lat[ok])
    col, row = _G["inv"] * (x, y)
    col = np.floor(col).astype(np.int64); row = np.floor(row).astype(np.int64)  # corners, not centres
    h, w = _G["shape"]
    ins = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    idx = np.where(ok); sel = (idx[0][ins], idx[1][ins])
    ice[sel] = _G["ice"][row[ins], col[ins]] == 1
    oc[sel] = _G["ocean"][row[ins], col[ins]] == 1
    cov[sel] = True
    return ice, oc, cov


def _one(args):
    name, year, season = args
    a = nc.Dataset(f"{AA}/{year}/{season}/{name}")
    m_a = _crop(np.array(a["mask_andsi_agei"][:])).astype(bool)
    v_a = _crop(np.array(a["mask_andsi_agei_valid"][:])).astype(bool)
    lat = _crop(np.array(a["lat"][:], dtype=np.float64))
    lon = _crop(np.array(a["lon"][:], dtype=np.float64))
    a.close()
    p = nc.Dataset(f"{PL}/{year}/{season}/{name}")
    m_p = _crop(np.array(p["mask_glacier"][:])).astype(bool)
    v_p = _crop(np.array(p["mask_valid"][:])).astype(bool)
    p.close()

    ice, oc, cov = _gimp(lat, lon)
    common = v_a & v_p & cov
    out = {}
    for zone, zmask in (("all", cov), ("land", cov & ~oc)):
        for rule, m, own in (("initial", m_a, v_a), ("pooled", m_p, v_p)):
            for basis, b in (("common", common & zmask), ("own", own & cov & zmask)):
                y, pr = ice[b], m[b]
                out[(zone, rule, basis)] = np.array([
                    np.count_nonzero(pr & y), np.count_nonzero(pr & ~y),
                    np.count_nonzero(~pr & y), b.sum()], dtype=np.int64)
    return out


def metrics(tp, fp, fn, n):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    i = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return p, r, f, i, (tp + fp) / max(n, 1), (tp + fn) / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--sample", type=int, default=0, help="0 = every patch")
    ap.add_argument("-o", "--out", default="fusion_comparison.csv")
    a = ap.parse_args()

    rows = ["set,zone,rule,basis,precision,recall,f1,iou,positive_share,ice_share,pixels"]
    for year, season in SETS:
        names = [os.path.basename(f) for f in sorted(glob.glob(f"{AA}/{year}/{season}/*.nc"))]
        names = [n for n in names if os.path.exists(f"{PL}/{year}/{season}/{n}")]
        if a.sample:
            names = names[:a.sample]
        print(f"{year} {season}: {len(names):,} patches", flush=True)
        acc = {}
        with Pool(a.workers, initializer=_init, initargs=(year,)) as pool:
            for i, r in enumerate(pool.imap_unordered(
                    _one, [(n, year, season) for n in names], chunksize=32), 1):
                for k, v in r.items():
                    acc[k] = acc.get(k, 0) + v
                if i % 4000 == 0:
                    print(f"   {i:,}/{len(names):,}", flush=True)
        for (zone, rule, basis), v in sorted(acc.items()):
            p, rc, f1, iou, ps, ics = metrics(*v)
            rows.append(f"{year} {season},{zone},{rule},{basis},"
                        f"{p:.4f},{rc:.4f},{f1:.4f},{iou:.4f},{ps:.6f},{ics:.6f},{v[3]}")
            if basis == "common":
                print(f"   {zone:5s} {rule:8s} P {p:.3f}  R {rc:.3f}  F1 {f1:.3f}  "
                      f"IoU {iou:.3f}  ours {100*ps:.2f}%  GIMP {100*ics:.2f}%", flush=True)
        print(flush=True)
    open(a.out, "w").write("\n".join(rows) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
