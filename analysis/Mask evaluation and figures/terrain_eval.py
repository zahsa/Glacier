"""Per-terrain evaluation on DL4GAM, for the regenerated Figs. 4 and 5.

The originals compared seven ANDSI/AGEI/NDSI configurations on ONE hand-picked
patch per terrain, and no script for them survives. This rebuilds the evaluation
over the whole of DL4GAM with terrain classes taken from the dataset's own
layers, and adds the pooled NDSI+NDWI fusion so both stages sit on the same axes.

TERRAIN CLASSES are evaluated over a NEIGHBOURHOOD, not over the class pixels
themselves. Defining "snow" as glacier-and-clean makes the zone 100% glacier, so
there are no negatives, precision is 1 by construction and F1 collapses to recall.
The original figure avoided this by using a whole representative patch per
terrain; dilating each class by a square 100 m neighbourhood (10 px at Sentinel-2
10 m) reproduces that
-- the surface plus the context it has to be told apart from.
    snow    dilate(glacier and not debris and not shadowed, 100 m)
    debris  dilate(glacier and mask_debris, 100 m)       (expert-derived)
    shadow  visible mean reflectance < 0.10 (18.7% of pixels; the 5th-25th
            percentiles run 0.058-0.113, well below any sunlit surface)
    mixed   the +/-20 m band around the outline, from mask_crt_g_b-20/b20
Zones are not disjoint; each is evaluated on its own population.

mask_all_g_id holds glacier IDs with -1 off-glacier, so the label is `> 0`.
Casting it to bool instead makes every pixel glacier.

ROC is accumulated as a score histogram per class rather than by keeping pixels,
so it runs over the full dataset in bounded memory.

    python3 terrain_eval.py --workers 32 -o terrain_eval.npz
"""
import argparse, glob, os
from multiprocessing import Pool

import numpy as np
import netCDF4 as nc

DL4GAM = os.path.expanduser("~/DL4GAM")
SCALE = 10000.0
K_NBSI = 0.36
SHADOW_VIS = 0.10
DILATE_PX = 10          # 100 m at Sentinel-2 10 m
CLASSES = ("all", "snow", "debris", "shadow", "mixed")
# "all" is a control: the pooled rule should reproduce F1 ~0.881 on DL4GAM overall.

# Stage 1, as the paper defines it
THR = {"ndsi": 0.4, "andsi": 0.7, "agei": 2.0}
CONFIGS = [
    ("NDSI", ("ndsi",)), ("ANDSI", ("andsi",)), ("AGEI", ("agei",)),
    ("NDSI+ANDSI", ("ndsi", "andsi")), ("NDSI+AGEI", ("ndsi", "agei")),
    ("ANDSI+AGEI", ("andsi", "agei")),
    ("NDSI+ANDSI+AGEI", ("ndsi", "andsi", "agei")),
]
# Stage 1 weighted fusion (the rule that produced the first labels)
W_A, W_G, FUSE_THR = 0.4, 0.6, 0.5
# Stage 2 pooled fit; on DL4GAM its OWN threshold applies, not the Greenland one
P_INT, P_NDSI, P_NDWI = 0.268783, 0.422993, -0.153760
P_MU_NDSI, P_SD_NDSI = 0.140497, 0.508135
P_MU_NDWI, P_SD_NDWI = -0.002259, 0.266864
P_THR_DL4GAM = 0.514264

SBINS, SLO, SHI = 2000, -2.0, 3.0      # ROC accumulator


def dilate(m, r):
    """Square binary dilation, radius r, separable. numpy only.

    scipy.ndimage will not import in the diagnostics venv (numpy/scipy ABI
    mismatch), and this is faster than iterating a cross element r times.
    """
    if r <= 0 or not m.any():
        return m
    a = m
    for axis in (1, 0):
        out = a.copy()
        for k in range(1, r + 1):
            if axis == 1:
                out[:, k:] |= a[:, :-k]
                out[:, :-k] |= a[:, k:]
            else:
                out[k:, :] |= a[:-k, :]
                out[:-k, :] |= a[k:, :]
        a = out
    return a


def _m(d, name):
    if name not in d.variables:
        return None
    a = np.array(d[name][:], dtype=np.float64)
    return np.nan_to_num(a, nan=-1.0) > 0


def _one(path):
    d = nc.Dataset(path)
    names = list(d["band_data"].getncattr("long_name"))
    ix = {n: i for i, n in enumerate(names)}
    bd = d["band_data"][:]
    g = lambda n: np.array(bd[ix[n]], dtype=np.float64) / SCALE
    b2, b3, b4, b8, b11, b12 = (g("B2"), g("B3"), g("B4"),
                                g("B8"), g("B11"), g("B12"))
    fill = (np.array(bd[ix["FILL_MASK"]], dtype=np.float64) > 0
            if "FILL_MASK" in ix else np.ones(b3.shape, bool))
    lab = _m(d, "mask_all_g_id")
    debris = _m(d, "mask_debris")
    inner, outer = _m(d, "mask_crt_g_b-20"), _m(d, "mask_crt_g_b20")
    d.close()
    if lab is None:
        return None
    if debris is None:
        debris = np.zeros(lab.shape, bool)

    with np.errstate(divide="ignore", invalid="ignore"):
        ndsi = (b3 - b11) / (b3 + b11)
        csi = b8 / b12
        andsi = (csi * ndsi - 1.0) / (csi * ndsi + 1.0)
        agei = (0.5 * b4 + 0.5 * b8) / b11
        ndwi_raw = (b3 - b8) / (b3 + b8)
        # pooled rule: clamp + floored denominators, exactly as deployed
        gc, nc_, sc = np.maximum(b3, 0), np.maximum(b8, 0), np.maximum(b11, 0)
        ndsi_c = (gc - sc) / np.maximum(gc + sc, 0.01)
        ndwi_c = (gc - nc_) / np.maximum(gc + nc_, 0.01)

    idx = {"ndsi": ndsi, "andsi": andsi, "agei": agei}
    valid = fill & np.isfinite(ndsi) & np.isfinite(andsi) & np.isfinite(agei) \
        & np.isfinite(ndwi_raw) & np.isfinite(ndsi_c) & np.isfinite(ndwi_c)

    vis = (b2 + b3 + b4) / 3.0
    shadow = np.isfinite(vis) & (vis < SHADOW_VIS)
    def zone(m):
        return dilate(m, DILATE_PX)

    masks = {
        "all":    np.ones(lab.shape, bool),
        "snow":   zone(lab & ~debris & ~shadow),
        "debris": zone(lab & debris),
        "shadow": shadow,
        "mixed":  (outer & ~inner) if (inner is not None and outer is not None)
                  else np.zeros(lab.shape, bool),
    }

    # binary predictions
    preds = {}
    for name, parts in CONFIGS:
        p = np.ones(lab.shape, bool)
        for k in parts:
            p &= idx[k] > THR[k]
        preds[name] = p
    an = np.clip((andsi - 0.2) / 0.6, 0, 1)
    ag = np.clip((agei - 1.6) / 0.6, 0, 1)
    s_initial = W_A * an + W_G * ag
    preds["ANDSI+AGEI (weighted)"] = s_initial >= FUSE_THR
    s_pooled = (P_INT + P_NDSI * (ndsi_c - P_MU_NDSI) / P_SD_NDSI
                + P_NDWI * (ndwi_c - P_MU_NDWI) / P_SD_NDWI)
    preds["NDSI+NDWI (pooled)"] = s_pooled >= P_THR_DL4GAM

    out = {}
    for cls, m in masks.items():
        sel = m & valid
        y = lab[sel]
        out[("n", cls)] = np.array([sel.sum(), y.sum()], dtype=np.int64)
        for name, p in preds.items():
            pp = p[sel]
            out[("cm", cls, name)] = np.array(
                [np.count_nonzero(pp & y), np.count_nonzero(pp & ~y),
                 np.count_nonzero(~pp & y)], dtype=np.int64)
        for sname, sarr in (("NDSI", ndsi), ("AGEI", agei),
                            ("ANDSI+AGEI (weighted)", s_initial),
                            ("NDSI+NDWI (pooled)", s_pooled)):
            s = np.clip(sarr[sel], SLO, SHI)
            for lb, tag in ((y, 1), (~y, 0)):
                h, _ = np.histogram(s[lb], bins=SBINS, range=(SLO, SHI))
                out[("roc", cls, sname, tag)] = h.astype(np.int64)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("-o", "--out", default="terrain_eval.npz")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(DL4GAM, "g_*", "*.nc")))
    if a.limit:
        # random, not the first N: the directory order is by glacier id and is
        # spatially clustered, which skews ice prevalence badly.
        import random as _r
        _r.Random(a.seed).shuffle(files)
        files = files[:a.limit]
    print(f"{len(files):,} DL4GAM patches", flush=True)

    acc = {}
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, files, chunksize=8), 1):
            if r is None:
                continue
            for k, v in r.items():
                acc[k] = acc.get(k, 0) + v
            if i % 250 == 0:
                print(f"   {i:,}/{len(files):,}", flush=True)

    np.savez_compressed(a.out, sbins=SBINS, slo=SLO, shi=SHI,
                        **{"|".join(map(str, k)): v for k, v in acc.items()})
    print("wrote", a.out)
    for cls in CLASSES:
        n, pos = acc[("n", cls)]
        print(f"\n{cls}: {n:,} px, {100*pos/max(n,1):.1f}% glacier")
        for name in list(dict(CONFIGS)) + ["ANDSI+AGEI (weighted)", "NDSI+NDWI (pooled)"]:
            tp, fp, fn = acc[("cm", cls, name)]
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
            print(f"   {name:24s} F1 {f1:.3f}  IoU {iou:.3f}")


if __name__ == "__main__":
    main()
