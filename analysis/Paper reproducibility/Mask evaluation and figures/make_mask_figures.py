"""Pass 2 of 2: the four mask-characterisation figures, 300 DPI, no titles.

Per Zahra's standing rule, nothing carries a title inside the image: panels are
labelled (a), (b), ... and the caption does the explaining. Suggested captions
are printed at the end for pasting into the manuscript.

    fig1_score_hist.png      mask_score distribution per set, threshold marked
    fig2_patch_fraction.png  per-patch glacier fraction per set, empty share
    fig3_valid_coverage.png  invalid-pixel fraction per set + where they fall
    fig4_qualitative.png     True colour / score / mask / GIMP for four surface types

    python3 make_mask_figures.py -s stats/ -o figures/
"""
import argparse, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import netCDF4 as nc
import rasterio
from pyproj import Transformer

ROOT = os.path.expanduser("~/Greenland_data_pooled_mask")
GIMP = os.path.expanduser("~/gimp_nsidc_0714/aoi_mosaics")
SETS = [("2015", "summer"), ("2015", "winter"), ("2020", "summer"), ("2020", "winter")]
LABEL = {("2015", "summer"): "2015 summer", ("2015", "winter"): "2015 winter",
         ("2020", "summer"): "2020 summer", ("2020", "winter"): "2020 winter"}
DPI = 600
plt.rcParams.update({"font.size": 8, "savefig.dpi": DPI, "figure.dpi": DPI,
                     "savefig.bbox": "tight", "axes.titlesize": 8})
PANEL = "abcdefghijklmnop"


def panel(ax, i):
    ax.text(0.015, 0.975, f"({PANEL[i]})", transform=ax.transAxes,
            va="top", ha="left", fontweight="bold")


def load(statsdir):
    out = {}
    for y, s in SETS:
        p = os.path.join(statsdir, f"stats_{y}_{s}.npz")
        if os.path.exists(p):
            out[(y, s)] = np.load(p, allow_pickle=True)
    if not out:
        raise SystemExit(f"no stats_*.npz in {statsdir} -- run collect_mask_stats.py first")
    return out


# ---------------------------------------------------------------- figure 1
def fig_score(D, outdir):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True)
    for i, (k, ax) in enumerate(zip(SETS, axes.ravel())):
        if k not in D:
            ax.axis("off"); continue
        z = D[k]
        lo, hi, nb = float(z["s_lo"]), float(z["s_hi"]), int(z["s_bins"])
        edges = np.linspace(lo, hi, nb + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        h = z["hist"].astype(float)
        h /= max(h.sum(), 1)
        thr = float(z["threshold"])
        ax.fill_between(centres, h, step="mid", alpha=0.85, linewidth=0)
        ax.axvline(thr, color="crimson", lw=1.1)
        above = h[centres >= thr].sum()
        ax.annotate(f"{LABEL[k]}\n{above*100:.2f}% $\\geq$ {thr:.3f}",
                    xy=(0.97, 0.9), xycoords="axes fraction", ha="right", va="top")
        ax.set_yscale("log"); ax.set_xlim(-1.3, 1.7)
        ax.set_ylabel("fraction of valid pixels")
        if i >= 2:
            ax.set_xlabel("fused score $S$")
        panel(ax, i)
    fig.tight_layout()
    p = os.path.join(outdir, "fig1_score_hist.png")
    fig.savefig(p); plt.close(fig); return p


# ---------------------------------------------------------------- figure 2
def fig_fraction(D, outdir):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4))
    for i, (k, ax) in enumerate(zip(SETS, axes.ravel())):
        if k not in D:
            ax.axis("off"); continue
        f = D[k]["frac"].astype(float)
        f = f[np.isfinite(f)]
        empty = 100.0 * np.mean(f <= 0)
        ax.hist(100.0 * f, bins=np.linspace(0, 100, 101), log=True, linewidth=0)
        ax.axvline(100.0 * f.mean(), color="crimson", lw=1.1)
        ax.annotate(f"{LABEL[k]}\nmean {100*f.mean():.2f}%\nno positive pixel {empty:.1f}%",
                    xy=(0.97, 0.92), xycoords="axes fraction", ha="right", va="top")
        ax.set_xlim(0, 100); ax.set_ylabel("patches")
        if i >= 2:
            ax.set_xlabel("glacier fraction of valid pixels per patch (%)")
        panel(ax, i)
    fig.tight_layout()
    p = os.path.join(outdir, "fig2_patch_fraction.png")
    fig.savefig(p); plt.close(fig); return p


# ---------------------------------------------------------------- figure 3
def fig_valid(D, outdir):
    ks = [k for k in SETS if k in D]
    fig = plt.figure(figsize=(7.0, 2.6 + 2.3 * ((len(ks) + 1) // 2)))
    gs = fig.add_gridspec((len(ks) + 1) // 2 + 1, 2, height_ratios=[1.0] + [1.3] * ((len(ks) + 1) // 2))

    ax = fig.add_subplot(gs[0, :])
    inv = [100.0 * (1.0 - D[k]["valid_frac"].astype(float).mean()) for k in ks]
    ax.bar([LABEL[k] for k in ks], inv, width=0.55)
    for x, v in enumerate(inv):
        ax.annotate(f"{v:.2f}%", (x, v), ha="center", va="bottom")
    ax.set_ylabel("invalid pixels (%)"); ax.set_ylim(0, max(inv) * 1.35 + 0.2)
    panel(ax, 0)

    for i, k in enumerate(ks):
        a = fig.add_subplot(gs[1 + i // 2, i % 2])
        z = D[k]
        tot = z["total"].astype(float); invg = z["invalid"].astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(tot > 0, invg / tot, np.nan)
        lat, lon = z["lat_bins"], z["lon_bins"]
        # Invalid fractions are a few percent, so a 0-1 scale renders every cell
        # black. Stretch each panel to its own 98th percentile and say so.
        top = float(np.nanpercentile(r, 98)) if np.isfinite(r).any() else 0.05
        top = max(top, 0.02)
        im = a.pcolormesh(lon, lat, r, shading="auto", vmin=0, vmax=top, cmap="magma")
        # The bin grid deliberately spans more than the AOI; show only the part
        # that has data, or the map is mostly blank.
        rows_, cols_ = np.where(tot > 0)
        if len(rows_):
            a.set_ylim(lat[rows_.min()] - 0.1, lat[rows_.max() + 1] + 0.1)
            a.set_xlim(lon[cols_.min()] - 0.25, lon[cols_.max() + 1] + 0.25)
        a.set_xlabel("longitude"); a.set_ylabel("latitude")
        a.annotate(LABEL[k], xy=(0.5, 1.01), xycoords="axes fraction", ha="center",
                   va="bottom", fontsize=7)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.03,
                     label=f"invalid fraction (0 to {top:.3f})")
        panel(a, i + 1)
    fig.tight_layout()
    p = os.path.join(outdir, "fig3_valid_coverage.png")
    fig.savefig(p); plt.close(fig); return p


# ---------------------------------------------------------------- figure 4
MIN_VALID = 0.98     # a representative patch must actually contain data

SURFACES = [
    ("ice sheet interior", lambda ice, oc: (ice > 0.95) & (oc < 0.01)),
    ("ice margin",         lambda ice, oc: (ice > 0.25) & (ice < 0.70) & (oc < 0.10)),
    ("ocean",              lambda ice, oc: (oc > 0.90) & (ice < 0.02)),
    ("tundra",             lambda ice, oc: (ice < 0.02) & (oc < 0.02)),
]


def _gimp_for(lat, lon, epoch):
    with rasterio.open(f"{GIMP}/gimp_ice_{epoch}_aoi_3413.tif") as s:
        ice, tr = s.read(1), s.transform
    inv = ~tr
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)
    out = np.zeros(lat.shape, np.int8)
    ok = np.isfinite(lat) & np.isfinite(lon)
    x, y = tf.transform(lon[ok], lat[ok])
    col, row = inv * (x, y)
    col = np.floor(col).astype(np.int64); row = np.floor(row).astype(np.int64)  # corners, not centres
    h, w = ice.shape
    ins = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    idx = np.where(ok)
    out[(idx[0][ins], idx[1][ins])] = (ice[row[ins], col[ins]] == 1)
    return out.astype(bool)


NODATA_GREY = 0.45


def _rgb(bands):
    r, g, b = bands[0], bands[1], bands[2]
    im = np.dstack([r, g, b]).astype(np.float64)
    bad = ~np.isfinite(im).all(axis=2)
    im = np.clip(np.nan_to_num(im), 0, None)
    hi = np.nanpercentile(im[~bad] if (~bad).any() else im, 98) or 1.0
    im = np.clip(im / hi, 0, 1)
    im[bad] = NODATA_GREY        # nodata must not read as bright snow
    return im


def fig_qualitative(D, outdir, year="2020", season="summer"):
    k = (year, season)
    if k not in D:
        return None
    z = D[k]
    ice, oc, names = z["gimp_ice"].astype(float), z["gimp_ocean"].astype(float), z["names"]
    frac = z["frac"].astype(float)
    vf = z["valid_frac"].astype(float)
    # Without this, "tundra" (little ice, little ocean) is satisfied trivially by a
    # patch that is almost entirely nodata.
    usable = np.isfinite(frac) & (vf >= MIN_VALID)

    chosen = []
    for label, test in SURFACES:
        sel = np.where(test(ice, oc) & usable)[0]
        if len(sel) == 0:
            print(f"   ! no patch matched '{label}'"); continue
        # the most typical example: closest to that group's median ice fraction
        pick = sel[np.argmin(np.abs(ice[sel] - np.median(ice[sel])))]
        chosen.append((label, str(names[pick])))
    if not chosen:
        return None

    binary = ListedColormap(["#20202a", "#e8e8f0"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], 2)
    fig, axes = plt.subplots(len(chosen), 4, figsize=(3.5, 0.93 * len(chosen)))  # printed column width
    axes = np.atleast_2d(axes)
    for r, (label, name) in enumerate(chosen):
        d = nc.Dataset(os.path.join(ROOT, year, season, name))
        bands = np.asarray(d["band_data"][:], dtype=np.float64)
        S = np.asarray(d["mask_score"][:], dtype=np.float32)
        m = np.asarray(d["mask_glacier"][:]).astype(np.int8)
        lat = np.asarray(d["lat"][:], np.float64); lon = np.asarray(d["lon"][:], np.float64)
        d.close()
        g = _gimp_for(lat, lon, year).astype(np.int8)

        score_cmap = plt.get_cmap("viridis").copy()
        score_cmap.set_bad(str(NODATA_GREY))
        for c, (img, kw) in enumerate((
                (_rgb(bands), {}),
                (np.ma.masked_invalid(S), dict(cmap=score_cmap, vmin=-1.0, vmax=1.5)),
                (m, dict(cmap=binary, norm=norm)),
                (g, dict(cmap=binary, norm=norm)))):
            ax = axes[r, c]
            im = ax.imshow(img, **kw)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 1:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            if c == 0:
                ax.set_ylabel(label, fontsize=6.5)
            panel(ax, r * 4 + c)
    for c, name in enumerate(("True colour", "$S$", "mask_glacier", "GIMP ice")):
        axes[0, c].annotate(name, xy=(0.5, 1.04), xycoords="axes fraction",
                            ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    p = os.path.join(outdir, "fig4_qualitative.png")
    fig.savefig(p); plt.close(fig)
    print("   qualitative patches: " + "; ".join(f"{l} = {n}" for l, n in chosen))
    return p


CAPTIONS = """
Fig. 1  Distribution of the fused score S over the valid pixels of each year-season,
        normalised per set, log vertical scale. The vertical line is the Greenland
        threshold 0.824667; the annotation gives the share of valid pixels above it.
        Accumulated over the centre 64x64 of each patch, which tiles the area of
        interest exactly once at the 64 px patch stride, so no pixel is counted twice.
Fig. 2  Per-patch glacier fraction of valid pixels, one histogram per year-season,
        log vertical scale, computed over the full 256x256 patch. The vertical line
        is the set mean; the annotation gives the mean and the share of patches
        containing no positive pixel.
Fig. 3  (a) Share of pixels marked invalid per year-season. Remaining panels: the
        same quantity on a 0.10 deg by 0.25 deg grid, each patch placed at the
        median of its finite coordinates. Pixels cannot be binned individually: a
        pixel is invalid because a reflectance band is missing, and where a band is
        missing the exported coordinates are usually missing too, so 98.5% of
        invalid pixels have no position of their own. Each map is stretched to its
        own 98th percentile, given in its colour bar, because the sets differ by two
        orders of magnitude; white cells contain no patch centres. A pixel is invalid only where a reflectance band
        is absent, so this is a data-coverage map rather than a quality map. Centre
        crop as in Fig. 1.
Fig. 4  Four representative surfaces, one per row: true-colour composite, fused score S,
        the binary pseudo-label, and the GIMP ice mask sampled onto the same grid by
        nearest-neighbour index lookup. Patches were selected by their GIMP ice and
        ocean fractions, requiring at least 98% valid pixels; grey marks nodata.
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--statsdir", default="stats")
    ap.add_argument("-o", "--outdir", default="figures")
    ap.add_argument("--qual-set", default="2020_summer")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    D = load(a.statsdir)
    for k in SETS:
        if k in D and "frac_crop" in D[k]:
            f, fc = D[k]["frac"].astype(float), D[k]["frac_crop"].astype(float)
            print(f"{LABEL[k]:12s} mean glacier  full patch {np.nanmean(f):.2%}   "
                  f"centre {int(D[k]['crop'])} {np.nanmean(fc):.2%}   "
                  f"no positive pixel {100*np.mean(f <= 0):.1f}%")
    print()
    y, s = a.qual_set.split("_")
    for f in (fig_score(D, a.outdir), fig_fraction(D, a.outdir), fig_valid(D, a.outdir),
              fig_qualitative(D, a.outdir, y, s)):
        if f:
            print("wrote", f)
    print(CAPTIONS)
