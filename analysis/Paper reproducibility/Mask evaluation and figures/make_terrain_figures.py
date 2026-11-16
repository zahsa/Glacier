"""Figs. 4 and 5 from terrain_eval.npz. 300 DPI, no titles.

Fig. 4  IoU and F1 per configuration, one panel per terrain class.
Fig. 5  ROC with AUC for the continuous scores, one panel per terrain class.
        The two fused scores are continuous, so unlike the original -- which
        could only mark seven discrete operating points -- these are real curves
        with each rule's own threshold marked.

    python3 make_terrain_figures.py -s terrain_eval.npz -o figures/
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["snow", "debris", "shadow", "mixed"]
LABEL = {"snow": "Snow and clean ice", "debris": "Debris-covered ice",
         "shadow": "Shadowed terrain", "mixed": "Boundary (mixed) pixels"}
ORDER = ["NDSI", "ANDSI", "AGEI", "NDSI+ANDSI", "NDSI+AGEI", "ANDSI+AGEI",
         "NDSI+ANDSI+AGEI", "ANDSI+AGEI (weighted)", "NDSI+NDWI (pooled)"]
SHORT = {"NDSI+ANDSI+AGEI": "N+A+G", "ANDSI+AGEI (weighted)": "EAL",
         "NDSI+NDWI (pooled)": "ASFS", "NDSI+ANDSI": "N+A",
         "NDSI+AGEI": "N+G", "ANDSI+AGEI": "A+G"}
DISPLAY = {"ANDSI+AGEI (weighted)": "EAL (ANDSI+AGEI)", "NDSI+NDWI (pooled)": "ASFS (NDSI+NDWI)"}
SCORES = ["NDSI", "AGEI", "ANDSI+AGEI (weighted)", "NDSI+NDWI (pooled)"]
SCORE_THR = {"ANDSI+AGEI (weighted)": 0.5, "NDSI+NDWI (pooled)": 0.514264,
             "NDSI": 0.4, "AGEI": 2.0}
DPI = 600
plt.rcParams.update({"font.size": 10, "savefig.dpi": DPI, "figure.dpi": DPI,
                     "savefig.bbox": "tight"})
PANEL = "abcdefgh"


def load(path):
    z = np.load(path)
    d = {}
    for k in z.files:
        if k in ("sbins", "slo", "shi"):
            d[k] = z[k]
            continue
        d[tuple(k.split("|"))] = z[k]
    return d


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0,
            tp / (tp + fp + fn) if tp + fp + fn else 0.0)


def fig_bars(D, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    for i, (cls, ax) in enumerate(zip(CLASSES, axes.ravel())):
        f1s, ious = [], []
        for name in ORDER:
            tp, fp, fn = D[("cm", cls, name)]
            f, u = prf(int(tp), int(fp), int(fn))
            f1s.append(f); ious.append(u)
        x = np.arange(len(ORDER)); w = 0.4
        ax.bar(x - w/2, ious, w, label="IoU")
        ax.bar(x + w/2, f1s, w, label="F1")
        for j, (u, f) in enumerate(zip(ious, f1s)):
            ax.annotate(f"{f:.2f}", (j + w/2, f), ha="center", va="bottom",
                        fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT.get(n, n) for n in ORDER], rotation=45,
                           ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.15); ax.set_ylabel("score")
        n, pos = D[("n", cls)]
        ax.annotate(f"{LABEL[cls]} — {int(n):,} px, {100*int(pos)/max(int(n),1):.0f}% glacier",
                    xy=(0.5, 1.01), xycoords="axes fraction", ha="center",
                    va="bottom", fontsize=9)
        ax.text(0.015, 0.03, f"({PANEL[i]})", transform=ax.transAxes,
                fontweight="bold", va="bottom")
        if i == 0:
            h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncols=2, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(out, "fig4_terrain_iou_f1.png")
    fig.savefig(p); plt.close(fig); return p


def roc_from_hist(pos, neg):
    """ROC by descending score. Histograms are low->high, so reverse."""
    p = pos[::-1].astype(float); n = neg[::-1].astype(float)
    tp = np.cumsum(p); fp = np.cumsum(n)
    P, N = tp[-1], fp[-1]
    if P == 0 or N == 0:
        return None, None, np.nan
    tpr = np.concatenate([[0], tp / P]); fpr = np.concatenate([[0], fp / N])
    return fpr, tpr, float(getattr(np, "trapezoid", getattr(np, "trapz", None))(tpr, fpr))


def fig_roc(D, out):
    sbins = int(D["sbins"]); slo, shi = float(D["slo"]), float(D["shi"])
    edges = np.linspace(slo, shi, sbins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0))
    for i, (cls, ax) in enumerate(zip(CLASSES, axes.ravel())):
        for sname in SCORES:
            pos = D.get(("roc", cls, sname, "1"))
            neg = D.get(("roc", cls, sname, "0"))
            if pos is None:
                continue
            fpr, tpr, auc = roc_from_hist(pos, neg)
            if fpr is None:
                continue
            lw = 1.6 if "pooled" in sname else 1.0
            line, = ax.plot(fpr, tpr, lw=lw, label=f"{DISPLAY.get(sname, sname)} (AUC {auc:.3f})")
            thr = SCORE_THR.get(sname)
            if thr is not None:
                k = sbins - int(np.searchsorted(centres, thr))
                k = max(0, min(k, len(fpr) - 1))
                ax.plot(fpr[k], tpr[k], "o", ms=4, color=line.get_color())
        ax.plot([0, 1], [0, 1], "--", lw=0.6, color="0.6")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate")
        ax.annotate(LABEL[cls], xy=(0.5, 1.01), xycoords="axes fraction",
                    ha="center", va="bottom", fontsize=10)
        ax.text(0.015, 0.97, f"({PANEL[i]})", transform=ax.transAxes,
                fontweight="bold", va="top")
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)
    fig.tight_layout()
    p = os.path.join(out, "fig5_terrain_roc.png")
    fig.savefig(p); plt.close(fig); return p


CAPTIONS = """
Fig. 4  IoU and F1 for each index configuration, by terrain class, computed over
        all DL4GAM patches. Terrain classes come from the dataset's own layers:
        debris from mask_debris, boundary pixels from the +/-20 m buffered
        outlines, shadow from a visible-mean reflectance below 0.10, and snow as
        glacier that is neither. The classes are not disjoint; each is evaluated
        on its own population. Markers give F1.
Fig. 5  Receiver operating characteristics with AUC for the continuous scores,
        by terrain class. Circles mark each rule's own operating threshold
        (NDSI 0.4, AGEI 2.0, initial fusion 0.5, pooled fusion 0.514264, the
        DL4GAM-calibrated cut). The initial fusion min-max clips both indices to
        [0, 1] before weighting, so a large share of pixels saturate at the same
        score; the resulting ties appear as the straight segment in its curve and
        depress its AUC relative to the unclipped scores. Its operating point,
        not its AUC, is the fair comparison.
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--stats", default="terrain_eval.npz")
    ap.add_argument("-o", "--outdir", default="figures")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    D = load(a.stats)
    print("wrote", fig_bars(D, a.outdir))
    print("wrote", fig_roc(D, a.outdir))
    print(CAPTIONS)
