"""STEP 1 of 2 - recover the exact Greenland blocks held out by the pooled fit.

fit_pooled_fitonly.py splits on GROUPS (glacier id for DL4GAM, spatial block for
Greenland) over the COMBINED group list, so the Greenland test blocks cannot be
derived from the Greenland data alone -- they depend on the DL4GAM groups sharing
the draw. This replays the balancing and the split with the same seed and writes
out the Greenland block keys that landed in test.

sklearn's GroupShuffleSplit shuffles the array of unique groups, so the result
depends only on that array and the seed, not on row order or on which rows the
balancing happened to sample.

    python3 extract_test_blocks.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# ---- must match fit_pooled_fitonly.py exactly ----
TABLE = "pooled_pixel_table_clamped.parquet"
SEED = 42
TEST_FRAC = 0.20
BALANCE_SOURCES = True
# --------------------------------------------------

OUT = "test_blocks.txt"


def main():
    df = pd.read_parquet(TABLE, columns=["source", "group"])
    print(f"Loaded {len(df):,} rows")
    print(df.groupby("source").size().to_string())

    if BALANCE_SOURCES:
        n = df.groupby("source").size().min()
        df = pd.concat([g.sample(n, random_state=SEED) for _, g in df.groupby("source")],
                       ignore_index=True)
        print(f"\nAfter source balancing: {len(df):,} rows")
        print(df.groupby("source").size().to_string())

    groups = df["group"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=SEED)
    _, test_i = next(gss.split(np.zeros(len(groups)), groups=groups))

    all_g = np.unique(groups)
    test_g = np.unique(groups[test_i])
    gl_all = sorted(str(g) for g in all_g if str(g).startswith("gl_"))
    gl_test = sorted(str(g) for g in test_g if str(g).startswith("gl_"))

    print(f"\nGroups: {len(all_g):,} total, {len(test_g):,} held out for test")
    print(f"  dl4gam    {len(all_g)-len(gl_all):,} total, "
          f"{len(test_g)-len(gl_test):,} in test")
    print(f"  greenland {len(gl_all)} total, {len(gl_test)} in test "
          f"({len(gl_test)/max(len(gl_all),1):.0%})")

    if not gl_test:
        raise SystemExit("\n!! no Greenland blocks in the test split -- the replay "
                         "diverged from the fit; do not use this output.")
    if len(gl_test) == len(gl_all):
        raise SystemExit("\n!! every Greenland block is in test -- the replay "
                         "diverged from the fit; do not use this output.")

    with open(OUT, "w") as f:
        f.write("\n".join(gl_test) + "\n")
    print(f"\nWrote {OUT}")
    for g in gl_test:
        print("  ", g)


if __name__ == "__main__":
    main()