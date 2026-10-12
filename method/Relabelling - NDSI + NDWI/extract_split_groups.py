"""Write out the train / validation / test group keys of the pooled fit.

Replays the balancing and the grouped split of fit_pooled_fitonly.py with the
same seed, so the result is the split that produced the reported weights,
thresholds and metrics -- not a fresh draw.

Which set is which:
    train  weights fitted here (least squares on the pooled training rows)
    val    decision thresholds calibrated here, per source
    test   used for neither; the reported per-source metrics come from here

DL4GAM group keys are "dl4gam_g_XXXX", where g_XXXX is the glacier folder name
in the DL4GAM archive (not an RGI identifier). Greenland keys are
"gl_<year>_b<bx>_<by>", the 1024 px spatial blocks.

With --patches, also lists every .nc patch file under each DL4GAM glacier in a
split, since a glacier's patches all land in the same split by construction.

    python3 extract_split_groups.py
    python3 extract_split_groups.py --patches
"""
import argparse, glob, os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# ---- must match fit_pooled_fitonly.py exactly ----
TABLE = "pooled_pixel_table_clamped.parquet"
SEED = 42
TEST_FRAC = 0.20
VAL_FRAC = 0.20
BALANCE_SOURCES = True
# --------------------------------------------------

DL4GAM_DIR = os.path.expanduser("~/DL4GAM")   # root holding the g_XXXX folders
OUTDIR = "splits"

# Sanity check against the figures in the report; a mismatch means the replay
# diverged and the output must not be circulated.
EXPECT = {"dl4gam_total": 1593, "dl4gam_test": 314,
          "greenland_total": 108, "greenland_test": 27}


def grouped_split(groups, frac, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    return next(gss.split(np.zeros(len(groups)), groups=groups))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", action="store_true",
                    help="also list the .nc files of each DL4GAM glacier")
    ap.add_argument("-o", "--outdir", default=OUTDIR)
    a = ap.parse_args()

    df = pd.read_parquet(TABLE, columns=["source", "group"])
    print(f"{len(df):,} rows")
    print(df.groupby("source").size().to_string())

    if BALANCE_SOURCES:
        n = df.groupby("source").size().min()
        df = pd.concat([g.sample(n, random_state=SEED) for _, g in df.groupby("source")],
                       ignore_index=True)
        print(f"\nafter source balancing: {len(df):,} rows")

    groups = df["group"].values

    # Same two-step split as the fit: test first, then val out of the remainder.
    dev_i, test_i = grouped_split(groups, TEST_FRAC, SEED)
    tr_rel, val_rel = grouped_split(groups[dev_i], VAL_FRAC, SEED)
    tr_i, val_i = dev_i[tr_rel], dev_i[val_rel]

    splits = {"train": np.unique(groups[tr_i]),
              "val": np.unique(groups[val_i]),
              "test": np.unique(groups[test_i])}
    all_g = np.unique(groups)

    os.makedirs(a.outdir, exist_ok=True)
    counts = {}
    for name, g in splits.items():
        for src, prefix in (("dl4gam", "dl4gam_"), ("greenland", "gl_")):
            keys = sorted(str(k) for k in g if str(k).startswith(prefix))
            counts[f"{src}_{name}"] = len(keys)
            path = os.path.join(a.outdir, f"{src}_{name}_groups.txt")
            with open(path, "w") as f:
                f.write("\n".join(keys) + "\n")

    for src in ("dl4gam", "greenland"):
        tot = sum(1 for k in all_g if str(k).startswith("dl4gam_" if src == "dl4gam" else "gl_"))
        counts[f"{src}_total"] = tot
        print(f"\n{src}: {tot} groups total")
        for name in ("train", "val", "test"):
            c = counts[f"{src}_{name}"]
            print(f"   {name:5s} {c:5d}  ({c/max(tot,1):.0%})")

    bad = {k: (counts[k], v) for k, v in EXPECT.items() if counts.get(k) != v}
    if bad:
        print("\n!! replay does NOT match the reported split:")
        for k, (got, want) in bad.items():
            print(f"   {k}: got {got}, expected {want}")
        raise SystemExit("do not circulate these files")
    print("\ncounts match the reported split")

    # DL4GAM glaciers all of whose patches sit in one split, so the folder
    # listing is the patch list.
    if a.patches:
        for name in ("train", "val", "test"):
            keys = [l.strip() for l in
                    open(os.path.join(a.outdir, f"dl4gam_{name}_groups.txt")) if l.strip()]
            out, missing = [], 0
            for k in keys:
                folder = k[len("dl4gam_"):]          # g_XXXX
                files = sorted(glob.glob(os.path.join(DL4GAM_DIR, folder, "*.nc")))
                if not files:
                    missing += 1
                out.extend(os.path.relpath(p, DL4GAM_DIR) for p in files)
            path = os.path.join(a.outdir, f"dl4gam_{name}_patches.txt")
            with open(path, "w") as f:
                f.write("\n".join(out) + "\n")
            note = f"   ! {missing} glacier folders not found under {DL4GAM_DIR}" if missing else ""
            print(f"dl4gam {name}: {len(out):,} patch files -> {path}{note}")

    print(f"\nwrote group lists to {a.outdir}/")


if __name__ == "__main__":
    main()
