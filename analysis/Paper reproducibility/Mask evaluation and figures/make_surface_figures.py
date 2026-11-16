"""STEP 2 of 2 - the two surface-comparison figures for the paper.

Draws the per-surface comparison of the two labelling stages against the GIMP
ice mosaic, from the .npz written by eval_surface_metrics.py.

    fig_surface_metrics.png   per-surface metric bars, both stages
    fig_surface_roc.png       per-surface ROC of the two continuous scores

Print size.  Both figures are drawn at exactly 3.5 in wide (one IEEE column)
and saved at 600 dpi WITHOUT bbox_inches="tight", so the PNG is exactly
2100 px wide.  Included at width=\\columnwidth in LaTeX they are therefore not
rescaled, and every font prints at the size set here (7 pt text, 6-6.5 pt
value labels).  Do not add bbox_inches="tight": it changes the saved width
and LaTeX then rescales the text.

Per the standing rule, nothing carries a title inside the image: panels are
labelled (a), (b), ... and the caption does the explaining.  Draft captions are
printed at the end.

    python3 make_surface_figures.py -i surface_metrics_strata.npz -o figures_strata/

STAGE NAMES: see LABELS below.  They are the only strings in either figure that
name the two stages, so a rename is one line here, or two command-line flags:

    python3 make_surface_figures.py -i ... --label-initial EAL --label-pooled ASFS
"""
import argparse, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

# ---------------------------------------------------------------------------
# Stage names drawn into the figures (legend entries).  Current terminology:
#   EAL   Empirical ANDSI-AGEI Labeling   - the initial formulation
#   ASFS  (pooled NDSI+NDWI stage)        - the pooled fusion
# Override per run with --label-initial / --label-pooled.
LABELS = {"initial": "EAL", "pooled": "ASFS"}
# Long forms, used only in the draft captions printed to stdout.
LONG = {"initial": "ANDSI\\,+\\,AGEI", "pooled": "NDSI\\,+\\,NDWI"}
# ---------------------------------------------------------------------------

DPI = 600
WIDTH_IN = 3.5          # one IEEE column; keeps text at its real printed size

FS = 7                  # body text: axis labels, ticks, legend, panel labels
FS_SMALL = 6.5          # value labels and in-panel notes

plt.rcParams.update({
    "font.family": "DejaVu Sans",   # matplotlib default; pinned so output is identical everywhere
    "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "savefig.dpi": DPI, "figure.dpi": 100,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4,
    "legend.frameon": False,
})
PANEL = "abcdefghijklmnop"

# Two categorical hues, validated for protan/deutan/tritan separation and for
# greyscale print; every bar also carries its value, so identity is never
# colour-alone.
C_INITIAL, C_POOLED = "#0072B2", "#E69F00"

METRICS = [("precision", "Precision"), ("recall", "Recall"),
           ("f1", "F1"), ("iou", "IoU")]

# Decision thresholds of the two stages, marked on the ROC curves and quoted in
# the draft caption.  These must match eval_surface_metrics.py.
TAU = {"initial": 0.5, "pooled": 0.824667}

PRETTY = {"ice sheet interior": "ice-sheet interior", "ice margin": "ice margin",
          "ocean": "open water", "tundra": "tundra"}


def load(path):
    z = np.load(path, allow_pickle=True)
    surfaces = [str(s) for s in z["surfaces"]]
    out = {}
    for s in surfaces:
        key = s.replace(" ", "_")
        d = {}
        for k in z.files:
            if k.startswith(key + "__"):
                d[k[len(key) + 2:]] = z[k]
        out[s] = d
    return out, str(z["mode"]), surfaces


def _f(d, k, default=None):
    """Scalars come back from npz as 0-d arrays."""
    if k not in d:
        return default
    v = d[k]
    return float(v) if np.ndim(v) == 0 else v


def _save(fig, path):
    # No bbox_inches="tight": the saved width must stay exactly WIDTH_IN.
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ figure A
def fig_metrics(D, surfaces, outdir):
    """One full-width panel per surface, stacked. Bar panels are taller than
    the single-group false-positive panels."""
    has = [bool(_f(D[s], "has_positives", 0)) for s in surfaces]
    ratios = [1.35 if h else 1.0 for h in has]
    height = 0.5 + 1.02 * sum(ratios)
    fig, axes = plt.subplots(len(surfaces), 1, figsize=(WIDTH_IN, height),
                             gridspec_kw={"height_ratios": ratios},
                             layout="constrained")
    axes = np.atleast_1d(axes)

    FLOOR = 1e-4          # log-axis floor, so a zero rate still draws a stub

    for i, s in enumerate(surfaces):
        ax, d = axes[i], D[s]
        h = has[i]
        ice = _f(d, "ice_share", 0.0)
        n_ice, n_neg = int(_f(d, "n_ice", 0)), int(_f(d, "n_neg", 0))

        # Right-hand note: reference ice, and any caveat.
        if h:
            note = [f"GIMP ice {100*ice:.2f}% ({n_ice:,} px)"]
            if bool(_f(d, "few_negatives", 0)):
                note.append(f"only {n_neg:,} background px: "
                            "precision, FPR unstable")
        else:
            note = ([f"only {n_ice:,} reference ice px ({100*ice:.4f}%)"]
                    if n_ice else ["no reference ice"])
            note.append("F1, IoU and AUC not reported")

        if h:
            labels = [lab for _, lab in METRICS]
            vals = {t: [_f(d, f"{t}_{k}", 0.0) for k, _ in METRICS]
                    for t in ("initial", "pooled")}
            ax.set_ylabel("score")
            ax.set_ylim(0, 1.0 + 0.36 + 0.13 * (len(note) - 1))
            ax.yaxis.set_major_locator(FixedLocator([0, 0.5, 1.0]))
        else:
            labels = [""]
            vals = {t: [100.0 * _f(d, f"{t}_fpr", 0.0)] for t in ("initial", "pooled")}
            ax.set_ylabel("FPR (%)")
            ax.set_yscale("log")
            ax.set_ylim(FLOOR, 1e4)
            ax.yaxis.set_major_locator(FixedLocator([1e-4, 1e-2, 1e0, 1e2]))
            ax.yaxis.set_minor_locator(NullLocator())

        def label_of(val, fp_px=None):
            if h:
                return f"{val:.2f}"
            if val <= 0:
                return "0" if fp_px == 0 else "<0.0001%"
            if val < 0.01:
                return f"{val:.4f}%"
            return f"{val:.2f}%"

        x = np.arange(len(labels), dtype=float)
        w = 0.36 if h else 0.16
        for off, tag, colour in ((-w / 2, "initial", C_INITIAL),
                                 (+w / 2, "pooled", C_POOLED)):
            v = np.array(vals[tag], dtype=float)
            heights = v if h else np.maximum(v, FLOOR)
            bars = ax.bar(x + off, heights, width=w * 0.94, color=colour,
                          linewidth=0, label=LABELS[tag] if i == 0 else None)
            fp_px = None if h else int(_f(d, f"{tag}_fp", -1))
            for b, val in zip(bars, v):
                ax.annotate(label_of(val, fp_px),
                            (b.get_x() + b.get_width() / 2, b.get_height()),
                            ha="center", va="bottom", fontsize=FS_SMALL,
                            xytext=(0, 1), textcoords="offset points")

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.55, len(labels) - 0.45)
        if not h:
            ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)

        # Panel letter and surface name, top-left; the note, top-right.
        ax.text(0.01, 0.97, f"({PANEL[i]})", transform=ax.transAxes,
                ha="left", va="top", fontweight="bold")
        ax.text(0.075, 0.97, PRETTY.get(s, s), transform=ax.transAxes,
                ha="left", va="top")
        ax.text(0.99, 0.97, "\n".join(note), transform=ax.transAxes,
                ha="right", va="top", fontsize=FS_SMALL, linespacing=1.2)

    handles, lab = axes[0].get_legend_handles_labels()
    fig.legend(handles, lab, loc="outside lower center", ncol=2,
               handlelength=1.2, columnspacing=1.5)
    return _save(fig, os.path.join(outdir, "fig_surface_metrics.png"))


# ------------------------------------------------------------------ figure B
def fig_roc(D, surfaces, outdir):
    usable = [s for s in surfaces
              if bool(_f(D[s], "has_positives", 0))
              and "initial_fpr_curve" in D[s] and "pooled_fpr_curve" in D[s]]
    if not usable:
        print("   ! no surface has both classes present; ROC figure skipped")
        return None

    n = len(usable)
    fig, axes = plt.subplots(1, n, figsize=(WIDTH_IN, 2.05), sharey=True,
                             squeeze=False, layout="constrained")
    axes = axes.ravel()

    for i, s in enumerate(usable):
        ax, d = axes[i], D[s]
        ax.plot([0, 1], [0, 1], ls=(0, (2.5, 2.5)), lw=0.6, color="0.6", zorder=1)
        for tag, colour, marker in (("initial", C_INITIAL, "o"),
                                    ("pooled", C_POOLED, "s")):
            fpr, tpr = d[f"{tag}_fpr_curve"], d[f"{tag}_tpr_curve"]
            auc = _f(d, f"{tag}_auc", float("nan"))
            ax.plot(fpr, tpr, lw=1.3, color=colour, zorder=3,
                    label=f"{LABELS[tag]} (AUC {auc:.3f})")
            # Operating point of that stage's own decision threshold.
            op = d.get(f"{tag}_op")
            if op is not None:
                ox, oy = np.asarray(op, dtype=float).ravel()[:2]
                ax.plot([ox], [oy], marker=marker, ms=4.5, color=colour,
                        markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal", adjustable="box")
        ticks = [0, 0.5, 1.0]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xlabel("false-positive rate")
        if i == 0:
            ax.set_ylabel("true-positive rate")
        # The ASFS curve climbs the left edge, so the panel letter sits just
        # outside the axes rather than over the curve.
        ax.text(0.0, 1.03, f"({PANEL[i]})", transform=ax.transAxes,
                ha="left", va="bottom", fontweight="bold")
        ax.legend(loc="lower right", title=PRETTY.get(s, s),
                  fontsize=FS_SMALL, title_fontsize=FS_SMALL,
                  handlelength=1.2, borderaxespad=0.2, labelspacing=0.3)

    return _save(fig, os.path.join(outdir, "fig_surface_roc.png"))


def captions():
    ini, poo = LABELS["initial"], LABELS["pooled"]
    return f"""
Fig. A  {ini} ({LONG['initial']}) and {poo} ({LONG['pooled']}) scored against the
        GIMP ice mosaic on identical pixels, by surface, over the held-out
        Greenland blocks: (a) ice-sheet interior, (b) ice margin, (c) open
        water, (d) tundra.  Where the reference carries no ice, or too little
        to support a rate, only the false-positive rate is shown, on a
        logarithmic scale.  In (a) the background class is small, so precision
        and the false-positive rate there rest on few pixels.
Fig. B  Receiver operating characteristics of the two continuous fused scores
        against GIMP on the held-out blocks, for the surfaces carrying both
        classes: (a) ice-sheet interior, (b) ice margin.  Markers give each
        stage's own operating point, at thresholds {TAU['initial']} for {ini} and
        {TAU['pooled']:.6f} for {poo}; the diagonal is the no-skill reference.
"""


def _report_size(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
        print(f"   {os.path.basename(path)}: {w} x {h} px = "
              f"{w/DPI:.2f} x {h/DPI:.2f} in at {DPI} dpi")
    except Exception:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", default="surface_metrics.npz")
    ap.add_argument("-o", "--outdir", default="figures")
    ap.add_argument("--label-initial", default=LABELS["initial"],
                    help="legend name for the initial stage (default: %(default)s)")
    ap.add_argument("--label-pooled", default=LABELS["pooled"],
                    help="legend name for the pooled stage (default: %(default)s)")
    a = ap.parse_args()

    LABELS["initial"] = a.label_initial
    LABELS["pooled"] = a.label_pooled

    D, mode, surfaces = load(a.input)
    print(f"mode: {mode}   surfaces: {', '.join(surfaces)}")
    print(f"stage labels: initial -> {LABELS['initial']}   "
          f"pooled -> {LABELS['pooled']}\n")
    for s in surfaces:
        d = D[s]
        npatch = len(d["patches"]) if "patches" in d else 0
        if bool(_f(d, "has_positives", 0)):
            print(f"  {s:<20} {npatch:>5} patch(es)  "
                  f"F1 {_f(d,'initial_f1',0):.3f} -> {_f(d,'pooled_f1',0):.3f}   "
                  f"AUC {_f(d,'initial_auc',float('nan')):.3f} -> "
                  f"{_f(d,'pooled_auc',float('nan')):.3f}")
        else:
            print(f"  {s:<20} {npatch:>5} patch(es)  "
                  f"FPR {100*_f(d,'initial_fpr',0):.4f}% -> "
                  f"{100*_f(d,'pooled_fpr',0):.4f}%")
    print()
    os.makedirs(a.outdir, exist_ok=True)
    for f in (fig_metrics(D, surfaces, a.outdir), fig_roc(D, surfaces, a.outdir)):
        if f:
            print("wrote", f)
            _report_size(f)
    print(captions())
