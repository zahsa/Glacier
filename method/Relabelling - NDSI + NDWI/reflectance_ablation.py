"""
Reflectance-filter ablation: does the precision gain come from a better fit,
or from open water leaving the denominator?

Rafat's point: the [0,1] reflectance filter is applied to `valid`, so pixels
with impossible reflectance leave the EVALUATION, not just the fit. The negative
tail is ~50% of pixels and almost all open water, so a strict cut removes most
of the ocean - and ocean is where the false positives live. Some of the
precision jump (0.19 -> 0.52) could therefore be water leaving the denominator
rather than the model separating classes better.

This script fits ONCE (weights do not depend on the evaluation mask) and then
scores the SAME model three ways on the test split:

    off        no reflectance filter        (ocean stays in the denominator)
    fit_only   filter the training rows,     evaluate on ALL test pixels
               but score every test pixel     (isolates the fit effect)
    valid      filter train AND test          (current behaviour)

It also splits the test pixels into ocean / non-ocean using the GIMP ocean
mosaic, so we can report precision separately over land. If precision over
non-ocean pixels is similar across the three modes, the gain is a real fit;
if it collapses once ocean is included, the gain was water removal.

Needs the pooled table built with APPLY_REFLECTANCE_FILTER = False and two
extra columns (refl_ok, is_ocean); see build_pooled_table_ablation.py or the
note at the bottom.

Outputs:
    reflectance_ablation.csv    precision/recall/F1/IoU per mode per source per zone
    reflectance_ablation.txt    printable summary
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit

# ============================ CONFIG ============================
TABLE = "pooled_pixel_table_ablation.parquet"   # built with filter OFF + refl_ok + is_ocean
CONFIG = ["ndsi", "ndwi"]        # the selected configuration
MODEL = "linear"
TEST_FRAC = 0.20
VAL_FRAC = 0.20
N_THRESHOLDS = 401
SEED = 42
BALANCE_SOURCES = True
# ================================================================


def grouped_split(groups, frac, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    return next(gss.split(np.zeros(len(groups)), groups=groups))


def best_f1_threshold(S, y, n):
    order = np.argsort(-S)
    ys = y[order]
    tp = np.cumsum(ys, dtype=np.int64)
    k = np.arange(1, len(ys) + 1, dtype=np.int64)
    total = int(ys.sum())
    prec = tp / k
    rec = tp / max(total, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    pick = np.unique(np.linspace(0, len(ys) - 1, n).astype(np.int64))
    j = pick[int(np.argmax(f1[pick]))]
    return float(np.sort(S)[::-1][j])


def metrics(pred, y):
    tp = int(np.count_nonzero(pred & (y == 1)))
    fp = int(np.count_nonzero(pred & (y == 0)))
    fn = int(np.count_nonzero(~pred & (y == 1)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    return dict(n=len(y), precision=prec, recall=rec, f1=f1, iou=iou,
                positive_share=(tp + fp) / max(len(y), 1),
                ice_share=(tp + fn) / max(len(y), 1))


def main():
    df = pd.read_parquet(TABLE)
    for need in ("refl_ok", "is_ocean", "source", "group", "label"):
        if need not in df.columns:
            raise SystemExit(f"column '{need}' missing - rebuild the table with "
                             "the filter OFF and refl_ok/is_ocean recorded.")
    print(f"Loaded {len(df):,} rows")

    # balance sources
    if BALANCE_SOURCES:
        n = df.groupby("source").size().min()
        df = pd.concat([g.sample(n, random_state=SEED)
                        for _, g in df.groupby("source")], ignore_index=True)

    groups = df["group"].values
    src = df["source"].values
    y = df["label"].values.astype(np.int8)
    refl_ok = df["refl_ok"].values.astype(bool)
    ocean = df["is_ocean"].values.astype(bool)

    dev_i, test_i = grouped_split(groups, TEST_FRAC, SEED)
    tr_rel, val_rel = grouped_split(groups[dev_i], VAL_FRAC, SEED)
    tr_i, val_i = dev_i[tr_rel], dev_i[val_rel]

    rows = []
    for mode in ("off", "fit_only", "valid"):
        # training rows: filtered in fit_only and valid, all in off
        tr = tr_i if mode == "off" else tr_i[refl_ok[tr_i]]
        va = val_i if mode == "off" else val_i[refl_ok[val_i]]

        # standardise on the (possibly filtered) training rows
        stats = {c: (df[c].values[tr].mean(), df[c].values[tr].std() + 1e-12)
                 for c in CONFIG}
        def Z(i):
            return np.stack([(df[c].values[i] - stats[c][0]) / stats[c][1]
                             for c in CONFIG], axis=1)

        mdl = LinearRegression().fit(Z(tr), y[tr])

        # threshold from validation, per source
        Sval = mdl.predict(Z(va))
        taus = {}
        for s in np.unique(src[va]):
            m = src[va] == s
            taus[s] = best_f1_threshold(Sval[m], y[va][m], N_THRESHOLDS)

        # evaluation rows: in 'valid' the filter also removes test pixels
        te = test_i if mode in ("off", "fit_only") else test_i[refl_ok[test_i]]
        Ste = mdl.predict(Z(te))

        for s in np.unique(src[te]):
            tau = taus.get(s, np.median(list(taus.values())))
            sm = src[te] == s
            pred = Ste[sm] >= tau
            yy = y[te][sm]
            oc = ocean[te][sm]
            # all pixels, and non-ocean only
            rows.append({"mode": mode, "source": s, "zone": "all", "threshold": tau,
                         **metrics(pred, yy)})
            if (~oc).any():
                rows.append({"mode": mode, "source": s, "zone": "non_ocean",
                             "threshold": tau, **metrics(pred[~oc], yy[~oc])})

    R = pd.DataFrame(rows)
    R.to_csv("reflectance_ablation.csv", index=False)

    L = ["=" * 78, "REFLECTANCE-FILTER ABLATION  (config: " + "+".join(CONFIG) + ")",
         "=" * 78, "",
         "off      = no reflectance filter (ocean kept)",
         "fit_only = filter training rows, evaluate on all test pixels",
         "valid    = filter train and test (current behaviour)",
         "",
         "If precision over non-ocean pixels is stable across modes, the gain is",
         "a real fit. If 'all' precision tracks how much ocean each mode removes,",
         "the gain was water leaving the denominator.",
         ""]
    for s in sorted(R.source.unique()):
        L.append(f"--- {s} ---")
        sub = R[R.source == s].pivot_table(
            index=["zone"], columns="mode",
            values=["precision", "recall", "f1", "positive_share"])
        L.append(sub.round(4).to_string())
        L.append("")
    rep = "\n".join(L)
    print("\n" + rep)
    open("reflectance_ablation.txt", "w").write(rep)
    print("Wrote reflectance_ablation.csv, reflectance_ablation.txt")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# To build pooled_pixel_table_ablation.parquet, take build_pooled_table.py and:
#   1. set APPLY_REFLECTANCE_FILTER = False   (so no pixels are pre-dropped)
#   2. in compute_indices, also return a per-pixel refl_ok mask:
#          refl_ok = np.ones(ndsi.shape, bool)
#          for b in (b2, b3, b4, b8, b11, b12):
#              refl_ok &= (b >= 0.0) & (b <= 1.0)
#      and carry it through sample_rows into a 'refl_ok' column.
#   3. add an 'is_ocean' column: for Greenland, look up the GIMP OCEAN mosaic
#      (gimp_ocean_{year}_aoi_3413.tif) with the same lat/lon lookup used for
#      the ice mosaic; for DL4GAM set is_ocean = False (no ocean in frame).
# ---------------------------------------------------------------------------
