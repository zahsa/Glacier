"""STEP 2 of 2 - ANDSI+AGEI vs pooled NDSI+NDWI, on held-out blocks only.

Both masks cover the same patches on the same grid (verified: identical filenames,
max|dlat| = max|dlon| = 0), so this is a like-for-like comparison of two labelling
rules on identical inputs.

Three things it is careful about:

  * LEAKAGE. The pooled fusion was fitted on Greenland blocks; ANDSI+AGEI never
    saw Greenland at all. Scoring over the whole collection would credit the
    pooled rule for blocks it trained on, so by default only the blocks held out
    by the pooled fit are scored (test_blocks.txt, from extract_test_blocks.py).
    The comparison is therefore fair, or if anything conservative toward the
    pooled rule.

  * DIFFERENT VALIDITY RULES. ANDSI+AGEI also invalidates where green + red <= 0;
    the pooled masks only require NDSI and NDWI to be finite. Every pixel-level
    number below uses the INTERSECTION of the two valid flags (and GIMP coverage),
    so both rules are scored on exactly the same pixels.

  * PATCH OVERLAP. Patches are 256 px on a 64 px stride, so they overlap 16x and
    not uniformly. Pixel-level statistics use the CENTRE 64x64 CROP, which tiles
    the AOI exactly once -- the same convention as every other GIMP number in this
    project. Per-patch statistics use the full patch, one patch being one sample.

Winter is skipped by default: the block keys carry no season (the pooled table is
summer-only), and GIMP maps ice-sheet extent rather than snow cover, so no winter
accuracy number is defensible. --include-winter gives coverage and agreement only.

Writes one .npz of PER-PATCH confusion counts per set, so any subset can be
re-scored later without re-reading the patches.

    python3 extract_test_blocks.py
    python3 compare_masks.py --workers 32 -o compare/
"""
import argparse, glob, os, re
from multiprocessing import Pool

import numpy as np
import netCDF4 as nc
import rasterio
from pyproj import Transformer

ANDSI = os.path.expanduser("~/Greenland_data_andsi_agei_mask")
POOLED = os.path.expanduser("~/Greenland_data_pooled_mask")
GIMP = os.path.expanduser("~/gimp_nsidc_0714/aoi_mosaics")
SETS = [("2015", "summer"), ("2015", "winter"), ("2020", "summer"), ("2020", "winter")]

CROP = 64       # centre crop == patch stride
BLOCK = 1024    # must match GREENLAND_BLOCK in build_pooled_table_ablation.py

_G = {}


def _init(year):
    with rasterio.open(f"{GIMP}/gimp_ice_{year}_aoi_3413.tif") as s:
        _G["ice"], tr = s.read(1), s.transform
    with rasterio.open(f"{GIMP}/gimp_ocean_{year}_aoi_3413.tif") as s:
        _G["ocean"] = s.read(1)
    _G["inv"] = ~tr
    _G["shape"] = _G["ice"].shape
    _G["tf"] = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)


def _gimp(lat, lon):
    """Nearest-neighbour lookup; both grids are EPSG:3413 at 30 m, so this is an
    index lookup rather than a resample."""
    ice = np.zeros(lat.shape, bool)
    oc = np.zeros(lat.shape, bool)
    inside = np.zeros(lat.shape, bool)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    if not ok.any():
        return ice, oc, inside
    x, y = _G["tf"].transform(lon[ok], lat[ok])
    col, row = _G["inv"] * (x, y)
    col = np.rint(col).astype(np.int64)
    row = np.rint(row).astype(np.int64)
    h, w = _G["shape"]
    ins = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    idx = np.where(ok)
    sel = (idx[0][ins], idx[1][ins])
    r, c = row[ins], col[ins]
    ice[sel] = _G["ice"][r, c] == 1
    oc[sel] = _G["ocean"][r, c] == 1
    inside[sel] = True
    return ice, oc, inside


def block_of(name, year):
    m = re.search(r"xc_(\d+)_yc_(\d+)", name)
    if not m:
        return "unknown"
    return f"gl_{year}_b{int(m.group(1))//BLOCK}_{int(m.group(2))//BLOCK}"


def _crop(a):
    if not CROP:
        return a
    h, w = a.shape[-2:]
    i, j = (h - CROP) // 2, (w - CROP) // 2
    return a[..., i:i + CROP, j:j + CROP]


def _counts(pred, truth):
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    tn = int(np.count_nonzero(~pred & ~truth))
    return tp, fp, fn, tn


def _one(job):
    name, adir, pdir, year = job

    d = nc.Dataset(os.path.join(adir, name))
    ma = np.asarray(d["mask_andsi_agei"][:]).astype(bool)
    va = np.asarray(d["mask_andsi_agei_valid"][:]).astype(bool)
    lat = np.asarray(d["lat"][:], np.float64)
    lon = np.asarray(d["lon"][:], np.float64)
    d.close()

    d = nc.Dataset(os.path.join(pdir, name))
    mp = np.asarray(d["mask_glacier"][:]).astype(bool)
    vp = np.asarray(d["mask_valid"][:]).astype(bool)
    d.close()

    ice, oc, inside = _gimp(lat, lon)

    # Per-patch label density over each mask's OWN valid pixels, full patch --
    # the quantity each export's own coverage numbers report.
    fa = (ma & va).sum() / va.sum() if va.any() else np.nan
    fpo = (mp & vp).sum() / vp.sum() if vp.any() else np.nan
    n_va, n_vp, n_px = int(va.sum()), int(vp.sum()), int(va.size)

    # Pixel level: centre crop, common valid pixels only.
    ma, va = _crop(ma), _crop(va)
    mp, vp = _crop(mp), _crop(vp)
    ice, oc, inside = _crop(ice), _crop(oc), _crop(inside)

    common = va & vp & inside
    ma = ma & common
    mp = mp & common
    ice = ice & common
    oc = oc & common

    a_tp, a_fp, a_fn, a_tn = _counts(ma, ice)
    p_tp, p_fp, p_fn, p_tn = _counts(mp, ice)

    return (name, block_of(name, year), fa, fpo, int(common.sum()),
            a_tp, a_fp, a_fn, a_tn,
            p_tp, p_fp, p_fn, p_tn,
            int(np.count_nonzero(ma & mp)),
            int(np.count_nonzero(ma & ~mp)),
            int(np.count_nonzero(mp & ~ma)),
            int(oc.sum()), int(np.count_nonzero(ma & oc)), int(np.count_nonzero(mp & oc)),
            n_va, n_vp, n_px)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    i = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return p, r, f, i


def run(year, season, workers, outdir, limit, blocks):
    adir = os.path.join(ANDSI, year, season)
    pdir = os.path.join(POOLED, year, season)
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(adir, "*.nc")))
    missing = [n for n in names if not os.path.exists(os.path.join(pdir, n))]
    names = [n for n in names if os.path.exists(os.path.join(pdir, n))]

    print("=" * 78)
    print(f"{year} {season}: {len(names):,} patches in both exports"
          + (f"   ({len(missing):,} missing from pooled)" if missing else ""))

    if blocks:
        before = len(names)
        names = [n for n in names if block_of(n, year) in blocks]
        print(f"  held-out blocks only: {before:,} -> {len(names):,} patches")
        if not names:
            print("  !! no patches matched the block keys -- check BLOCK and the "
                  "filename xc_/yc_ convention\n")
            return
    if limit:
        names = names[:limit]
        print(f"  limited to {len(names):,} patches (trial run)")

    rows = []
    with Pool(workers, initializer=_init, initargs=(year,)) as pool:
        jobs = [(n, adir, pdir, year) for n in names]
        for i, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=32), 1):
            rows.append(r)
            if i % 2000 == 0:
                print(f"   {i:,}/{len(names):,}", flush=True)

    col = lambda k, dt=np.int64: np.array([r[k] for r in rows], dtype=dt)
    out = dict(
        names=np.array([r[0] for r in rows]), group=np.array([r[1] for r in rows]),
        frac_andsi=col(2, np.float64), frac_pooled=col(3, np.float64),
        n_common=col(4),
        a_tp=col(5), a_fp=col(6), a_fn=col(7), a_tn=col(8),
        p_tp=col(9), p_fp=col(10), p_fn=col(11), p_tn=col(12),
        both=col(13), a_only=col(14), p_only=col(15),
        n_ocean=col(16), a_ocean=col(17), p_ocean=col(18),
        n_valid_andsi=col(19), n_valid_pooled=col(20), n_px=col(21),
        crop=CROP, held_out_only=bool(blocks))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"cmp_{year}_{season}.npz")
    np.savez_compressed(path, **out)

    S = lambda k: int(out[k].sum())
    n = S("n_common")
    if n == 0:
        print("  !! no common valid pixels\n")
        return
    n_ice = S("a_tp") + S("a_fn")
    ap_, ar_, af_, ai_ = prf(S("a_tp"), S("a_fp"), S("a_fn"))
    pp_, pr_, pf_, pi_ = prf(S("p_tp"), S("p_fp"), S("p_fn"))
    fa, fp_ = out["frac_andsi"], out["frac_pooled"]
    fa_f, fp_f = fa[np.isfinite(fa)], fp_[np.isfinite(fp_)]

    print(f"\n  blocks {len(set(out['group'].tolist()))}   patches {len(rows):,}   "
          f"common valid pixels (centre {CROP}) {n:,}")
    print(f"  own-rule validity: ANDSI+AGEI {S('n_valid_andsi')/S('n_px'):.2%}   "
          f"pooled {S('n_valid_pooled')/S('n_px'):.2%}")

    print(f"\n  positive share    ANDSI+AGEI {(S('a_tp')+S('a_fp'))/n:.4%}"
          f"   NDSI+NDWI {(S('p_tp')+S('p_fp'))/n:.4%}"
          f"   GIMP {n_ice/n:.4%}")

    print(f"\n  against GIMP        precision   recall       F1      IoU")
    print(f"    ANDSI+AGEI          {ap_:8.4f} {ar_:8.4f} {af_:8.4f} {ai_:8.4f}")
    print(f"    NDSI+NDWI           {pp_:8.4f} {pr_:8.4f} {pf_:8.4f} {pi_:8.4f}")

    if S("n_ocean"):
        print(f"\n  false positives over GIMP ocean ({S('n_ocean'):,} px)"
              f"   ANDSI+AGEI {S('a_ocean')/S('n_ocean'):.4%}"
              f"   NDSI+NDWI {S('p_ocean')/S('n_ocean'):.4%}")

    inter = S("both")
    union = inter + S("a_only") + S("p_only")
    print(f"\n  agreement   both {inter/n:.4%}   ANDSI+AGEI only {S('a_only')/n:.4%}"
          f"   NDSI+NDWI only {S('p_only')/n:.4%}   IoU(A,P) {inter/max(union,1):.4f}")

    print(f"\n  per-patch mean    ANDSI+AGEI {np.nanmean(fa):.2%}   "
          f"NDSI+NDWI {np.nanmean(fp_):.2%}")
    print(f"  no positive pixel ANDSI+AGEI {np.mean(fa_f <= 0):.1%}   "
          f"NDSI+NDWI {np.mean(fp_f <= 0):.1%}")

    if season == "winter":
        print("\n  ! winter: GIMP maps ice-sheet extent, not snow cover, and these")
        print("    blocks were held out on summer data. Treat the GIMP rows as")
        print("    descriptive coverage only, never as accuracy.")
    print(f"\n  wrote {path}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("-o", "--outdir", default="compare")
    ap.add_argument("--only", default=None, help="e.g. 2020_summer")
    ap.add_argument("--max-patches", type=int, default=None, help="trial run")
    ap.add_argument("--blocks", default="test_blocks.txt",
                    help="held-out block keys; pass '' to score every patch")
    ap.add_argument("--include-winter", action="store_true",
                    help="also run winter (descriptive only)")
    a = ap.parse_args()

    blocks = set()
    if a.blocks:
        if not os.path.exists(a.blocks):
            raise SystemExit(f"{a.blocks} not found -- run extract_test_blocks.py first, "
                             f"or pass --blocks '' to score every patch (leaky).")
        blocks = {l.strip() for l in open(a.blocks) if l.strip()}
        print(f"Held-out Greenland blocks: {len(blocks)}\n")
    else:
        print("!! scoring ALL patches: the pooled fusion trained on some of these.\n")

    for y, s in SETS:
        if a.only and a.only != f"{y}_{s}":
            continue
        if s == "winter" and not a.include_winter:
            print(f"{y} winter: skipped (pass --include-winter for coverage stats)\n")
            continue
        run(y, s, a.workers, a.outdir, a.max_patches, blocks)