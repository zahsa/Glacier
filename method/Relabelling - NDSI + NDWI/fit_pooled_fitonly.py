"""
Fit fusion weights on the pooled DL4GAM + GIMP table, FIT-ONLY variant.

Same as fit_pooled.py, but the reflectance filter is applied to the TRAINING
rows only. Validation and test keep all pixels, so thresholds and reported
metrics reflect how the masks are actually produced (every computable pixel is
labelled). This is the configuration chosen from the reflectance ablation.

Requires the ablation table (built with the reflectance filter OFF, carrying a
per-pixel refl_ok column): pooled_pixel_table_ablation.parquet.

One fit on pooled data, evaluated separately on each source's held-out split.
That is the point of pooling: a single set of weights that works on both, with
the per-source numbers shown so it is clear whether Greenland actually improved
rather than being averaged away.

Handles the three things that make naive pooling fail:
  1. SOURCE BALANCE. DL4GAM is ~32% ice, Greenland ~1-6%. Left alone, DL4GAM
     dominates the least-squares fit and the result reproduces the current
     over-detection. Equal pixel counts are drawn from each source.
  2. GROUPED SPLITS. Splits are made on the `group` column (glacier id for
     DL4GAM, spatial block for Greenland) so overlapping or adjacent patches
     never straddle train and test.
  3. STANDARDISATION. Indices are z-scored before fitting, since AGEI and
     NBSI-MS are unbounded while the normalised-difference indices are in
     [-1, 1]. Without this the high-variance index dominates.

Outputs:
    pooled_fitted_weights.csv    weights, z-stats and threshold per config
    pooled_per_source_metrics.csv  precision/recall/F1/IoU per config per source
    pooled_report.txt            printable summary
"""

import itertools
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

# ============================ CONFIG ============================
TABLE = "pooled_pixel_table_clamped.parquet"    # clamped NDSI/NDWI + refl_ok

REFL_OK_COL = "refl_ok"  # boolean column: True where all bands are in [0, 1].
                         # Used to filter TRAINING rows only (fit_only rule).

INDEX_COLS = ["ndsi", "andsi", "agei", "ndvi", "ndwi", "swi", "nbsi_ms"]
MAX_INDICES = 4          # cap configs at 4 indices; None = all 127

MODEL = "linear"         # "linear" (matches earlier runs) or "logistic"
TEST_FRAC = 0.20         # fraction of GROUPS held out for test
VAL_FRAC = 0.20          # fraction of remaining groups used to pick threshold
N_THRESHOLDS = 401
SEED = 42

PRECISION_TARGET = 0.50  # also report the threshold reaching this precision
                         # per source, for a higher-precision pseudo-label
                         # variant. Set None to skip.

BALANCE_SOURCES = True   # equal pixel counts per source
BALANCE_CLASSES = False  # also equalise ice/non-ice within each source.
                         # Leave False to keep each source's real prevalence;
                         # set True if the fit still leans to over-detection.
# ================================================================


def configs(cols, max_n):
    out = []
    for n in range(1, (max_n or len(cols)) + 1):
        out.extend("+".join(c) for c in itertools.combinations(cols, n))
    return out


def grouped_split(groups, frac, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    return next(gss.split(np.zeros(len(groups)), groups=groups))


def metrics(pred, y):
    tp = int(np.count_nonzero(pred & (y == 1)))
    fp = int(np.count_nonzero(pred & (y == 0)))
    fn = int(np.count_nonzero(~pred & (y == 1)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    return dict(precision=prec, recall=rec, f1=f1, iou=iou,
                positive_share=(tp + fp) / max(len(y), 1),
                ice_share=(tp + fn) / max(len(y), 1))


def sweep_curve(S, y, n):
    """Return (thresholds, precision, recall, f1) over an n-point grid.

    Sorts once and uses cumulative counts, so every cut point is evaluated in a
    single pass instead of re-masking per threshold.
    """
    order = np.argsort(-S)
    Ss, ys = S[order], y[order]
    tp = np.cumsum(ys, dtype=np.int64)
    k = np.arange(1, len(ys) + 1, dtype=np.int64)
    fp = k - tp
    total = int(ys.sum())
    fn = total - tp
    prec = tp / k
    rec = tp / max(total, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    iou = tp / np.maximum(tp + fp + fn, 1)
    pick = np.unique(np.linspace(0, len(ys) - 1, n).astype(np.int64))
    return Ss[pick], prec[pick], rec[pick], f1[pick], iou[pick]


def best_f1_threshold(S, y, n):
    """Threshold maximising F1, plus that F1."""
    t, p, r, f, i = sweep_curve(S, y, n)
    j = int(np.argmax(f))
    return float(t[j]), float(f[j])


def threshold_for_precision(S, y, n, target):
    """Lowest threshold reaching `target` precision (highest recall among
    those), or None if the target is unreachable."""
    t, p, r, f, i = sweep_curve(S, y, n)
    ok = p >= target
    if not ok.any():
        return None
    j = int(np.argmax(np.where(ok, r, -1)))
    return float(t[j])


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(TABLE)
    print(f"Loaded {len(df):,} rows")
    print(df.groupby("source").agg(rows=("label", "size"),
                                   ice=("label", "mean")).round(4).to_string())

    # ---- 1. Balance the sources -------------------------------------------
    # Without this the higher-prevalence source drives the fit.
    if BALANCE_SOURCES:
        n = df.groupby("source").size().min()
        parts = []
        for s, g in df.groupby("source"):
            if BALANCE_CLASSES:
                half = n // 2
                pos = g[g.label == 1]; neg = g[g.label == 0]
                take = pd.concat([
                    pos.sample(min(half, len(pos)), random_state=SEED),
                    neg.sample(min(n - min(half, len(pos)), len(neg)), random_state=SEED)])
            else:
                take = g.sample(n, random_state=SEED)
            parts.append(take)
        df = pd.concat(parts, ignore_index=True)
        print(f"\nAfter source balancing: {len(df):,} rows")
        print(df.groupby("source").agg(rows=("label", "size"),
                                       ice=("label", "mean")).round(4).to_string())

    groups = df["group"].values
    src = df["source"].values
    y = df["label"].values.astype(np.int8)

    # ---- 2. Grouped three-way split ---------------------------------------
    dev_i, test_i = grouped_split(groups, TEST_FRAC, SEED)
    tr_rel, val_rel = grouped_split(groups[dev_i], VAL_FRAC, SEED)
    tr_i, val_i = dev_i[tr_rel], dev_i[val_rel]
    # ---- 2b. FIT-ONLY: restrict TRAINING rows to valid reflectance --------
    # Validation and test are left untouched, so the threshold is calibrated
    # and metrics are reported on all computable pixels - matching how the
    # masks are generated. The ablation showed this beats filtering everywhere.
    if REFL_OK_COL in df.columns:
        ok = df[REFL_OK_COL].values.astype(bool)
        before = len(tr_i)
        tr_i = tr_i[ok[tr_i]]
        print(f"\nFit-only: training rows {before:,} -> {len(tr_i):,} "
              f"(dropped {before - len(tr_i):,} out-of-range-reflectance)")
    else:
        print(f"\n! column '{REFL_OK_COL}' not found; training on all rows "
              "(this is NOT the fit_only rule)")

    print(f"Split: train {len(tr_i):,} | val {len(val_i):,} | test {len(test_i):,}")
    for name, i in (("train", tr_i), ("val", val_i), ("test", test_i)):
        c = pd.Series(src[i]).value_counts().to_dict()
        print(f"  {name}: {c}")

    # ---- 3. Standardise on the (filtered) TRAIN rows only ------------------
    stats = {c: (float(df[c].values[tr_i].mean()),
                 float(df[c].values[tr_i].std() + 1e-12)) for c in INDEX_COLS}
    Z = pd.DataFrame({c: (df[c].values - stats[c][0]) / stats[c][1]
                      for c in INDEX_COLS})

    cfgs = configs(INDEX_COLS, MAX_INDICES)
    print(f"\nFitting {len(cfgs)} configurations ({MODEL})...")

    wrows, mrows = [], []
    sources = sorted(set(src))

    for ci, name in enumerate(cfgs):
        cols = name.split("+")
        Xtr, Xval, Xte = Z.iloc[tr_i][cols], Z.iloc[val_i][cols], Z.iloc[test_i][cols]

        if MODEL == "logistic":
            mdl = LogisticRegression(max_iter=2000, class_weight="balanced")
            mdl.fit(Xtr, y[tr_i])
            f = lambda X: mdl.decision_function(X)
            coef, inter = mdl.coef_[0], float(mdl.intercept_[0])
        else:
            mdl = LinearRegression().fit(Xtr, y[tr_i])
            f = lambda X: mdl.predict(X)
            coef, inter = mdl.coef_, float(mdl.intercept_)

        Sval, Ste = f(Xval), f(Xte)
        sval, ste = src[val_i], src[test_i]
        yval, yte = y[val_i], y[test_i]

        # ---- THRESHOLDS -------------------------------------------------
        # One pooled threshold, plus one calibrated on EACH source's own
        # validation split. A single threshold cannot suit both domains:
        # the F1-optimal cut depends on prevalence, which is ~36% for DL4GAM
        # and ~1% for Greenland. All thresholds come from validation data and
        # are applied unchanged to test.
        tau_pooled, _ = best_f1_threshold(Sval, yval, N_THRESHOLDS)

        tau_src, tau_src_prec = {}, {}
        for s_ in sources:
            m = sval == s_
            if m.sum() == 0:
                tau_src[s_] = tau_pooled
                continue
            tau_src[s_], _ = best_f1_threshold(Sval[m], yval[m], N_THRESHOLDS)
            if PRECISION_TARGET:
                tau_src_prec[s_] = threshold_for_precision(
                    Sval[m], yval[m], N_THRESHOLDS, PRECISION_TARGET)

        row = {"config": name, "n_indices": len(cols),
               "intercept_z": inter, "threshold_pooled": tau_pooled}
        for s_ in sources:
            row[f"threshold_{s_}"] = tau_src[s_]
            if PRECISION_TARGET:
                row[f"threshold_{s_}_p{int(PRECISION_TARGET*100)}"] = tau_src_prec.get(s_)
        for c, w in zip(cols, coef):
            row[f"wz_{c}"] = float(w)
        for c in cols:
            row[f"mean_{c}"], row[f"std_{c}"] = stats[c]
        wrows.append(row)

        # ---- TEST METRICS, per source, under each threshold rule ---------
        for s_ in sources:
            m = ste == s_
            if m.sum() == 0:
                continue
            mrows.append({"config": name, "source": s_, "rule": "pooled_tau",
                          "threshold": tau_pooled,
                          **metrics(Ste[m] >= tau_pooled, yte[m])})
            mrows.append({"config": name, "source": s_, "rule": "own_tau",
                          "threshold": tau_src[s_],
                          **metrics(Ste[m] >= tau_src[s_], yte[m])})
            if PRECISION_TARGET and tau_src_prec.get(s_) is not None:
                t = tau_src_prec[s_]
                mrows.append({"config": name, "source": s_,
                              "rule": f"p{int(PRECISION_TARGET*100)}_tau",
                              "threshold": t,
                              **metrics(Ste[m] >= t, yte[m])})
        # pooled row under the pooled threshold, for reference
        mrows.append({"config": name, "source": "pooled", "rule": "pooled_tau",
                      "threshold": tau_pooled,
                      **metrics(Ste >= tau_pooled, yte)})

        if (ci + 1) % 20 == 0:
            print(f"  {ci+1}/{len(cfgs)}")

    W = pd.DataFrame(wrows)
    M = pd.DataFrame(mrows)
    W.to_csv("pooled_fitted_weights_clamped.csv", index=False)
    M.to_csv("pooled_per_source_metrics_clamped.csv", index=False)

    # ---- Report -----------------------------------------------------------
    # Rank on OWN-threshold results: each source judged at the cut point
    # calibrated for it, which is how the masks would actually be produced.
    own = M[M.rule == "own_tau"]
    piv = own.pivot_table(index="config", columns="source",
                          values=["f1", "precision", "recall"])
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    f1cols = [c for c in piv.columns if c.startswith("f1_")]
    piv["f1_worst_source"] = piv[f1cols].min(axis=1)
    piv = piv.sort_values("f1_worst_source", ascending=False)

    L = ["=" * 78,
         f"POOLED FIT, PER-SOURCE THRESHOLDS  |  model={MODEL}",
         f"balance_sources={BALANCE_SOURCES}  balance_classes={BALANCE_CLASSES}",
         "",
         "Weights are fitted once on the pooled training split. The decision",
         "threshold is then calibrated separately on each source's validation",
         "split, because the F1-optimal cut depends on prevalence and the two",
         "domains differ by more than an order of magnitude.",
         "Ranked by worst per-source F1.",
         "=" * 78, "",
         piv.head(15).round(4).to_string()]

    best = piv.index[0]
    bw = W[W.config == best].iloc[0]
    L += ["", "=" * 78, f"BEST CONFIG: {best}", "=" * 78,
          f"  intercept_z      {bw.intercept_z:+.6f}",
          f"  threshold pooled {bw.threshold_pooled:.6f}"]
    for s_ in sources:
        L.append(f"  threshold {s_:10s} {bw[f'threshold_{s_}']:.6f}")
        k = f"threshold_{s_}_p{int(PRECISION_TARGET*100)}" if PRECISION_TARGET else None
        if k and k in bw and pd.notna(bw[k]):
            L.append(f"    (precision>={PRECISION_TARGET:.2f} at {bw[k]:.6f})")
    L.append("  weights (on z-scored indices):")
    for c in best.split("+"):
        L.append(f"    {c:9s} w={bw[f'wz_{c}']:+.6f}   "
                 f"mean={bw[f'mean_{c}']:+.6f} std={bw[f'std_{c}']:.6f}")

    L += ["", "  test metrics for this config, by source and threshold rule:",
          M[M.config == best][["source", "rule", "threshold", "precision",
                               "recall", "f1", "iou", "positive_share",
                               "ice_share"]].round(4).to_string(index=False)]

    # Direct before/after on the pooled-vs-own threshold, mirroring the
    # handset sweep's "default vs best" comparison.
    cmp = (M[(M.config == best) & (M.rule.isin(["pooled_tau", "own_tau"]))]
           .pivot_table(index="source", columns="rule",
                        values=["threshold", "precision", "recall", "f1"]))
    cmp.columns = [f"{a}_{b}" for a, b in cmp.columns]
    if "f1_own_tau" in cmp and "f1_pooled_tau" in cmp:
        cmp["f1_gain"] = cmp["f1_own_tau"] - cmp["f1_pooled_tau"]
    L += ["", "  pooled threshold vs own-source threshold:",
          cmp.round(4).to_string()]

    rep = "\n".join(L)
    print("\n" + rep)
    open("pooled_report_clamped.txt", "w").write(rep)
    print("\nWrote pooled_fitted_weights_clamped.csv, "
          "pooled_per_source_metrics_clamped.csv, pooled_report_clamped.txt")


if __name__ == "__main__":
    main()
