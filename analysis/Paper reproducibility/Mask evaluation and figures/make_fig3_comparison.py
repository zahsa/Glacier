"""Fig. 3: both fusion stages on the same Greenland patches, against GIMP.

Replaces the original Fig. 3, which showed only ANDSI+AGEI. Regenerating it for
NDSI+NDWI alone would have duplicated Fig. 6; showing the two stages side by side
instead makes it the qualitative counterpart to the quantitative comparison.

    True colour | EAL ANDSI+AGEI | ASFS NDSI+NDWI      one row per surface
    green correct, red false alarm, blue missed, dark background

    python3 make_fig3_comparison.py -o figures/
"""
import argparse, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import netCDF4 as nc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gimp_lookup import load_epoch, gimp_at

POOLED = os.path.expanduser("~/Greenland_data_pooled_mask")
INITIAL = os.path.expanduser("~/Greenland_data_andsi_agei_mask")
V2 = os.path.expanduser("~/Greenland_data_v2")
YEAR, SEASON = "2020", "summer"
MIN_VALID = 0.98
NODATA_GREY = 0.45

SURFACES = [
    ("Ice-sheet interior", lambda i, o: (i > 0.95) & (o < 0.01)),
    ("Ice margin",         lambda i, o: (i > 0.25) & (i < 0.70) & (o < 0.10)),
    ("Open water",         lambda i, o: (o > 0.90) & (i < 0.02)),
    ("Tundra",             lambda i, o: (i < 0.02) & (o < 0.02)),
]
# TN, FN(missed), FP(false alarm), TP(correct)
CM = ListedColormap(["#17171f", "#3b6fd4", "#d43b3b", "#35a95c"])
NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4)
DPI = 600
plt.rcParams.update({"font.size": 8, "savefig.dpi": DPI, "figure.dpi": DPI,
                     "savefig.bbox": "tight"})


def rgb(bands):
    im = np.dstack([bands[0], bands[1], bands[2]]).astype(np.float64)
    bad = ~np.isfinite(im).all(axis=2)
    im = np.clip(np.nan_to_num(im), 0, None)
    hi = np.nanpercentile(im[~bad] if (~bad).any() else im, 98) or 1.0
    im = np.clip(im / hi, 0, 1)
    im[bad] = NODATA_GREY
    return im


def code(pred, truth):
    """0 TN, 1 missed, 2 false alarm, 3 correct."""
    return (pred & truth) * 3 + (pred & ~truth) * 2 + (~pred & truth) * 1


def scores(pred, truth, ok):
    """F1/P/R, or the false-alarm rate where the surface carries no reference ice.

    On open water and tundra GIMP has no ice at all, so recall and F1 are
    undefined and printing them as nan just looks broken. The quantity that
    actually matters there is how much of the surface each rule wrongly calls
    glacier."""
    tp = int((pred & truth & ok).sum()); fp = int((pred & ~truth & ok).sum())
    fn = int((~pred & truth & ok).sum()); n = int(ok.sum())
    if tp + fn == 0:
        return f"false alarms {100.0 * fp / max(n, 1):.2f}%"
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return f"F1 {f:.2f} P {p:.2f} R {r:.2f}"


def pick():
    load_epoch(YEAR)
    files = sorted(glob.glob(f"{POOLED}/{YEAR}/{SEASON}/*.nc"))
    stats = []
    for f in files[::7]:                       # stride: enough candidates, quick
        base = os.path.basename(f)
        if not os.path.exists(f"{INITIAL}/{YEAR}/{SEASON}/{base}"):
            continue
        d = nc.Dataset(f)
        v = np.array(d["mask_valid"][:]).astype(bool)
        lat = np.array(d["lat"][:], np.float64); lon = np.array(d["lon"][:], np.float64)
        d.close()
        if v.mean() < MIN_VALID:
            continue
        ice, oc, good = gimp_at(lat, lon)
        n = max(int(good.sum()), 1)
        stats.append((base, float((ice & good).sum()) / n,
                      float((oc & good).sum()) / n))
    out = []
    for label, test in SURFACES:
        cand = [s for s in stats if test(s[1], s[2])]
        if not cand:
            print(f"   ! nothing matched {label}"); continue
        med = np.median([c[1] for c in cand])
        out.append((label, min(cand, key=lambda c: abs(c[1] - med))[0]))
    return out


def main(outdir):
    chosen = pick()
    fig, axes = plt.subplots(len(chosen), 3,
                             figsize=(3.5, 1.2 * len(chosen)))  # drawn at printed column width
    axes = np.atleast_2d(axes)
    for r, (label, base) in enumerate(chosen):
        d = nc.Dataset(f"{V2}/{YEAR}/{SEASON}/{base}")
        bands = np.array(d["band_data"][:], np.float64)
        lat = np.array(d["lat"][:], np.float64); lon = np.array(d["lon"][:], np.float64)
        d.close()
        p = nc.Dataset(f"{POOLED}/{YEAR}/{SEASON}/{base}")
        m_p = np.array(p["mask_glacier"][:]).astype(bool)
        v_p = np.array(p["mask_valid"][:]).astype(bool)
        p.close()
        a = nc.Dataset(f"{INITIAL}/{YEAR}/{SEASON}/{base}")
        m_a = np.array(a["mask_andsi_agei"][:]).astype(bool)
        v_a = np.array(a["mask_andsi_agei_valid"][:]).astype(bool)
        a.close()
        ice, _, good = gimp_at(lat, lon, bands)
        ok = good & v_p & v_a            # identical pixels for both rules

        axes[r, 0].imshow(rgb(bands))
        for c, (m, nm) in enumerate(((m_a, "eal"), (m_p, "anns")), start=1):
            axes[r, c].imshow(np.where(ok, code(m & ok, ice), 0),
                              cmap=CM, norm=NORM, interpolation="nearest")
            axes[r, c].annotate(scores(m, ice, ok),
                                xy=(0.5, -0.02), xycoords="axes fraction",
                                ha="center", va="top", fontsize=5.5)
        for c in range(3):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(label, fontsize=7)
    for c, t in enumerate(("True colour", "EAL: ANDSI+AGEI",
                           "ASFS: NDSI+NDWI")):
        axes[0, c].annotate(t, xy=(0.5, 1.03), xycoords="axes fraction",
                            ha="center", va="bottom", fontsize=7)
    fig.legend(handles=[Patch(color="#35a95c", label="correct"),
                        Patch(color="#d43b3b", label="false alarm"),
                        Patch(color="#3b6fd4", label="missed"),
                        Patch(color="#17171f", label="background")],
               loc="lower center", ncols=4, fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "fig3_stage_comparison.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)
    print("patches:", "; ".join(f"{l} = {b}" for l, b in chosen))
    print("""
Fig. 3  Both labelling stages on identical Greenland patches, scored against the
        GIMP ice mask: true-colour Landsat 8 composite, EAL (ANDSI+AGEI), and ASFS
        (NDSI+NDWI). Green marks correct detections, red false
        alarms, blue missed ice. Only pixels valid under both rules and covered by
        GIMP are scored, so the two columns are directly comparable. Open water and
        tundra carry no reference ice, so the false-alarm rate is given instead of
        F1, which is undefined there.""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--outdir", default="figures")
    main(ap.parse_args().outdir)
