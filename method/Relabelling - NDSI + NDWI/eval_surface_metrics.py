"""STEP 1 of 2 - per-surface metrics for the pooled NDSI+NDWI labels.

Replaces the DL4GAM terrain breakdown behind the old Fig. 4 / Fig. 5 with the
equivalent for the new Greenland labels: the same four representative surfaces
used in the qualitative figure (ice sheet interior, ice margin, open water,
tundra), scored against the GIMP ice mosaic.

Two formulations are scored on identical pixels:

  initial   ANDSI + AGEI, hand-set weights 0.4 / 0.6, threshold 0.5.
            The delivered export stores only the binary mask, so the CONTINUOUS
            score is recomputed here from band_data with the documented formula
            (Greenland_data_andsi_agei_mask/README.md).  The recomputed binary
            mask is checked against the stored one and the disagreement rate is
            printed -- if it is not ~0, stop and fix it before using the ROC.
  pooled    NDSI + NDWI, fitted weights, Greenland threshold 0.824667.
            mask_score is the stored continuous score S.

Two modes:

  patches   (default) the four patches selected by make_mask_figures.py, using
            that script's own selection rule, so the metrics describe exactly
            the patches shown in the qualitative figure.
  --strata  every patch whose GIMP ice/ocean fractions satisfy the same surface
            definition, restricted to the blocks held out by the pooled fit.
            One patch is a thin basis for an AUC; this is the defensible one.

Three things it is careful about, all inherited from the earlier scripts:

  * COMMON VALID PIXELS.  The two rules use different validity criteria (the
    initial one also rejects green + red <= 0), so only pixels valid under both,
    and covered by the GIMP mosaic, are counted.
  * CENTRE CROP.  Patches are 256 px on a 64 px stride and overlap 16x, so in
    --strata mode pixel statistics use the centre 64x64, which tiles the AOI
    exactly once.  In patches mode the full patch is used, because the figure
    shows the full patch.
  * UNDEFINED METRICS.  Ocean and tundra contain no GIMP ice, so precision,
    recall, F1, IoU and AUC do not exist there.  Those surfaces get a
    false-positive rate and nothing else; the flag is written into the output.

    python3 eval_surface_metrics.py                 # the four figure patches
    python3 eval_surface_metrics.py --strata        # all matching held-out patches
"""
import argparse, glob, os, re

import numpy as np
import netCDF4 as nc
import rasterio
from pyproj import Transformer

POOLED = os.path.expanduser("~/Greenland_data_pooled_mask")
ANDSI = os.path.expanduser("~/Greenland_data_andsi_agei_mask")
GIMP = os.path.expanduser("~/gimp_nsidc_0714/aoi_mosaics")
STATS = "stats"                      # from collect_mask_stats.py
BLOCKS_FILE = "test_blocks.txt"      # from extract_test_blocks.py

YEAR, SEASON = "2020", "summer"      # the set the qualitative figure was cut from
CROP = 64
BLOCK = 1024
MIN_VALID = 0.98                     # same as make_mask_figures.py

# A surface counts as carrying reference ice only above BOTH floors.  Without
# them a stratum with a handful of ice pixels (tundra: ~78 in 1.57M) produces an
# F1 and an AUC that are noise but look like measurements.
MIN_ICE_PX = 500
MIN_ICE_SHARE = 0.002
# Below this, precision and the false-positive rate rest on too few negatives to
# be stable; the figure annotates the panel rather than dropping it.
MIN_NEG_PX = 2000

# ---- pooled NDSI + NDWI, from pooled_fitted_weights_clamped.csv -------------
P_THRESHOLD = 0.824667
# ---- initial ANDSI + AGEI, from the export's README ------------------------
AGEI_LO, AGEI_HI = 1.6, 2.2
ANDSI_LO, ANDSI_HI = 0.2, 0.8
W_AGEI, W_ANDSI = 0.6, 0.4
A_THRESHOLD = 0.5

L8 = {"red": 0, "green": 1, "blue": 2, "nir": 3, "swir1": 4, "swir2": 5}

# Identical to make_mask_figures.py, so the same patches come back.
SURFACES = [
    ("ice sheet interior", lambda ice, oc: (ice > 0.95) & (oc < 0.01)),
    ("ice margin",         lambda ice, oc: (ice > 0.25) & (ice < 0.70) & (oc < 0.10)),
    ("ocean",              lambda ice, oc: (oc > 0.90) & (ice < 0.02)),
    ("tundra",             lambda ice, oc: (ice < 0.02) & (oc < 0.02)),
]

_G = {}


# ---------------------------------------------------------------- GIMP lookup
def load_gimp(year):
    if _G:
        return
    with rasterio.open(f"{GIMP}/gimp_ice_{year}_aoi_3413.tif") as s:
        _G["ice"], tr = s.read(1), s.transform
    _G["inv"] = ~tr
    _G["shape"] = _G["ice"].shape
    _G["tf"] = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)


def gimp_ice(lat, lon):
    """Nearest-neighbour lookup; both grids are EPSG:3413 at 30 m, so this is an
    index lookup rather than a resample.  Returns (ice, inside_mosaic)."""
    ice = np.zeros(lat.shape, bool)
    inside = np.zeros(lat.shape, bool)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    if not ok.any():
        return ice, inside
    x, y = _G["tf"].transform(lon[ok], lat[ok])
    col, row = _G["inv"] * (x, y)
    col = np.rint(col).astype(np.int64)
    row = np.rint(row).astype(np.int64)
    h, w = _G["shape"]
    ins = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    idx = np.where(ok)
    sel = (idx[0][ins], idx[1][ins])
    ice[sel] = _G["ice"][row[ins], col[ins]] == 1
    inside[sel] = True
    return ice, inside


# ------------------------------------------------- initial ANDSI+AGEI score
def andsi_agei_score(arr):
    """Continuous ANDSI+AGEI score S and its validity mask, recomputed from the
    bands exactly as Greenland_data_andsi_agei_mask/README.md documents."""
    red, green = arr[L8["red"]], arr[L8["green"]]
    nir, swir1, swir2 = arr[L8["nir"]], arr[L8["swir1"]], arr[L8["swir2"]]

    with np.errstate(divide="ignore", invalid="ignore"):
        ndsi = (green - swir1) / (green + swir1)
        csi = nir / swir2
        andsi = (csi * ndsi - 1.0) / (csi * ndsi + 1.0)
        agei = (0.5 * red + 0.5 * nir) / swir1

    n_agei = np.clip((agei - AGEI_LO) / (AGEI_HI - AGEI_LO), 0.0, 1.0)
    n_andsi = np.clip((andsi - ANDSI_LO) / (ANDSI_HI - ANDSI_LO), 0.0, 1.0)
    S = W_AGEI * n_agei + W_ANDSI * n_andsi

    valid = np.isfinite(S)
    for b in (red, green, arr[L8["blue"]], nir, swir1, swir2):
        valid &= np.isfinite(b)
    valid &= (green + red) > 0
    return S, valid


# ---------------------------------------------------------------- one patch
def crop(a, do):
    if not do:
        return a
    h, w = a.shape[-2:]
    i, j = (h - CROP) // 2, (w - CROP) // 2
    return a[..., i:i + CROP, j:j + CROP]


def read_patch(name, do_crop):
    d = nc.Dataset(os.path.join(POOLED, YEAR, SEASON, name))
    arr = np.asarray(d["band_data"][:], dtype=np.float64)
    Sp = np.asarray(d["mask_score"][:], dtype=np.float64)
    mp = np.asarray(d["mask_glacier"][:]).astype(bool)
    vp = np.asarray(d["mask_valid"][:]).astype(bool)
    lat = np.asarray(d["lat"][:], np.float64)
    lon = np.asarray(d["lon"][:], np.float64)
    d.close()

    d = nc.Dataset(os.path.join(ANDSI, YEAR, SEASON, name))
    ma_stored = np.asarray(d["mask_andsi_agei"][:]).astype(bool)
    va = np.asarray(d["mask_andsi_agei_valid"][:]).astype(bool)
    d.close()

    Sa, va_recomputed = andsi_agei_score(arr)
    ma = (Sa >= A_THRESHOLD) & va_recomputed

    ice, inside = gimp_ice(lat, lon)
    common = vp & va & va_recomputed & inside

    # How faithfully the recomputed score reproduces the delivered mask.
    chk = common & va
    mismatch = int(np.count_nonzero(ma[chk] != ma_stored[chk])), int(chk.sum())

    out = dict(Sa=Sa, Sp=Sp, ma=ma, mp=mp, ice=ice, common=common)
    if do_crop:
        out = {k: crop(v, True) for k, v in out.items()}
    out["mismatch"] = mismatch
    return out


# ---------------------------------------------------------------- metrics
def counts(pred, truth):
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    tn = int(np.count_nonzero(~pred & ~truth))
    return tp, fp, fn, tn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    i = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return p, r, f, i


def roc(S, y, n_points=512):
    """ROC and AUC by a single sort, so every cut point costs one pass.
    Returns (fpr, tpr, auc) or None when one class is absent."""
    y = y.astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return None
    S = np.asarray(S, dtype=np.float64)
    ok = np.isfinite(S)
    S, y = S[ok], y[ok]
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(-S, kind="mergesort")
    ys = y[order]
    tp = np.concatenate([[0], np.cumsum(ys)])
    fp = np.concatenate([[0], np.cumsum(~ys)])
    tpr, fpr = tp / npos, fp / nneg
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") \
        else float(np.trapz(tpr, fpr))
    pick = np.unique(np.linspace(0, len(tpr) - 1, n_points).astype(np.int64))
    return fpr[pick], tpr[pick], auc


def score_surface(acc):
    """acc holds pooled arrays for one surface.  Returns a dict of metrics, with
    has_positives False where the reference contains no ice."""
    ice = acc["ice"]
    npos = int(ice.sum())
    n = int(ice.size)
    nneg = n - npos
    share = npos / max(n, 1)
    has = (npos >= MIN_ICE_PX) and (share >= MIN_ICE_SHARE)
    out = dict(n_pixels=n, n_ice=npos, n_neg=nneg, ice_share=share,
               has_positives=has, few_negatives=nneg < MIN_NEG_PX)
    if npos and not has:
        out["degenerate"] = (f"only {npos:,} reference ice pixels "
                             f"({share:.4%}); too few to score")
    elif not npos:
        out["degenerate"] = "no reference ice on this surface"

    for tag, pred, S in (("initial", acc["ma"], acc["Sa"]),
                         ("pooled", acc["mp"], acc["Sp"])):
        tp, fp, fn, tn = counts(pred, ice)
        out[f"{tag}_tp"], out[f"{tag}_fp"] = tp, fp
        out[f"{tag}_fn"], out[f"{tag}_tn"] = fn, tn
        out[f"{tag}_positive_share"] = (tp + fp) / max(n, 1)
        # FPR is defined whether or not positives exist; it is the only thing
        # that is, on an ice-free surface.
        out[f"{tag}_fpr"] = fp / max(fp + tn, 1)
        if has:
            p, r, f, i = prf(tp, fp, fn)
            out[f"{tag}_precision"], out[f"{tag}_recall"] = p, r
            out[f"{tag}_f1"], out[f"{tag}_iou"] = f, i
            rc = roc(S, ice)
            if rc is not None:
                out[f"{tag}_fpr_curve"], out[f"{tag}_tpr_curve"], out[f"{tag}_auc"] = rc
            # operating point of the binary rule, for the ROC marker
            out[f"{tag}_op"] = (fp / max(fp + tn, 1), r)
    return out


# ---------------------------------------------------------------- selection
def block_of(name, year):
    m = re.search(r"xc_(\d+)_yc_(\d+)", name)
    if not m:
        return "unknown"
    return f"gl_{year}_b{int(m.group(1))//BLOCK}_{int(m.group(2))//BLOCK}"


def select(strata, blocks):
    """Return {surface: [patch names]}.  Without --strata this reproduces
    make_mask_figures.py's pick exactly: among patches passing the surface test
    and the validity floor, the one closest to that group's median ice fraction."""
    z = np.load(os.path.join(STATS, f"stats_{YEAR}_{SEASON}.npz"), allow_pickle=True)
    ice, oc = z["gimp_ice"].astype(float), z["gimp_ocean"].astype(float)
    names = z["names"]
    usable = np.isfinite(z["frac"].astype(float)) & (z["valid_frac"].astype(float) >= MIN_VALID)

    chosen = {}
    for label, test in SURFACES:
        sel = np.where(test(ice, oc) & usable)[0]
        if strata and blocks:
            sel = np.array([i for i in sel if block_of(str(names[i]), YEAR) in blocks])
        if len(sel) == 0:
            print(f"   ! no patch matched '{label}'")
            chosen[label] = []
            continue
        if strata:
            chosen[label] = [str(names[i]) for i in sel]
        else:
            pick = sel[np.argmin(np.abs(ice[sel] - np.median(ice[sel])))]
            chosen[label] = [str(names[pick])]
    return chosen


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata", action="store_true",
                    help="all held-out patches matching each surface, not just "
                         "the one shown in the qualitative figure")
    ap.add_argument("--blocks", default=BLOCKS_FILE,
                    help="held-out block keys, used only with --strata; "
                         "'' to use every matching patch")
    ap.add_argument("-o", "--out", default="surface_metrics.npz")
    ap.add_argument("--max-per-surface", type=int, default=None,
                    help="cap patches per surface in --strata mode (trial runs)")
    a = ap.parse_args()

    blocks = set()
    if a.strata and a.blocks:
        if not os.path.exists(a.blocks):
            raise SystemExit(f"{a.blocks} not found -- run extract_test_blocks.py, "
                             f"or pass --blocks '' to use every matching patch.")
        blocks = {l.strip() for l in open(a.blocks) if l.strip()}
        print(f"held-out blocks: {len(blocks)}")

    load_gimp(YEAR)
    chosen = select(a.strata, blocks)
    do_crop = a.strata          # overlapping patches only matter when pooling many

    results, mism_bad, mism_tot = {}, 0, 0
    for label, names in chosen.items():
        if not names:
            continue
        if a.max_per_surface:
            names = names[:a.max_per_surface]
        parts = {k: [] for k in ("Sa", "Sp", "ma", "mp", "ice")}
        for nm in names:
            r = read_patch(nm, do_crop)
            c = r["common"]
            for k in parts:
                parts[k].append(r[k][c])
            mism_bad += r["mismatch"][0]
            mism_tot += r["mismatch"][1]
        acc = {k: np.concatenate(v) for k, v in parts.items()}
        m = score_surface(acc)
        m["patches"] = np.array(names)
        results[label] = m

        print(f"\n{label}  ({len(names)} patch{'es' if len(names) > 1 else ''}, "
              f"{m['n_pixels']:,} common valid px, GIMP ice {m['ice_share']:.4%} "
              f"= {m['n_ice']:,} px, background {m['n_neg']:,} px)")
        if m["has_positives"]:
            if m["few_negatives"]:
                print(f"  ! only {m['n_neg']:,} background pixels: precision and "
                      f"FPR rest on a small denominator.")
            print(f"{'':>14}{'prec':>8}{'rec':>8}{'F1':>8}{'IoU':>8}{'AUC':>8}"
                  f"{'pos %':>9}{'FPR %':>11}")
            for tag, nice in (("initial", "ANDSI+AGEI"), ("pooled", "NDSI+NDWI")):
                auc = m.get(f"{tag}_auc")
                print(f"  {nice:<12}{m[f'{tag}_precision']:8.3f}"
                      f"{m[f'{tag}_recall']:8.3f}{m[f'{tag}_f1']:8.3f}"
                      f"{m[f'{tag}_iou']:8.3f}"
                      f"{(f'{auc:8.3f}' if auc is not None else '      --')}"
                      f"{100*m[f'{tag}_positive_share']:9.3f}"
                      f"{100*m[f'{tag}_fpr']:11.4f}")
        else:
            print(f"  {m['degenerate']}: precision, recall, F1, IoU and AUC are "
                  f"not reported.")
            print(f"{'':>14}{'pos %':>9}{'FPR %':>11}{'FP px':>12}")
            for tag, nice in (("initial", "ANDSI+AGEI"), ("pooled", "NDSI+NDWI")):
                print(f"  {nice:<12}{100*m[f'{tag}_positive_share']:9.3f}"
                      f"{100*m[f'{tag}_fpr']:11.4f}{m[f'{tag}_fp']:12,}")

    if mism_tot:
        print(f"\nrecomputed vs stored ANDSI+AGEI mask: "
              f"{mism_bad:,}/{mism_tot:,} pixels differ ({mism_bad/mism_tot:.4%})")
        if mism_bad / mism_tot > 0.01:
            print("  !! over 1% disagreement -- the recomputed continuous score does "
                  "not reproduce the delivered mask, so do NOT use its ROC curve "
                  "until this is resolved.")

    flat = {}
    for label, m in results.items():
        key = label.replace(" ", "_")
        for k, v in m.items():
            flat[f"{key}__{k}"] = v
    flat["surfaces"] = np.array([l for l, _ in SURFACES if l in results])
    flat["mode"] = "strata" if a.strata else "patches"
    flat["year"], flat["season"] = YEAR, SEASON
    np.savez_compressed(a.out, **flat)
    print(f"\nwrote {a.out}  (mode: {flat['mode']})")


if __name__ == "__main__":
    main()
