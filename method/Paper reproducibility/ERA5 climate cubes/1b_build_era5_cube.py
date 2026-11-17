"""1b. Turn the 1a CSVs into one ERA5 cube per year-season, plus a loader.

Layout, following EarthNet2021: ERA5 is kept at its NATIVE resolution on its own
dimensions, never broadcast onto the 30 m image grid and never collapsed to a
scalar. It is stored once for the whole area of interest rather than copied into
each patch -- at 0.1 deg the AOI is ~1,000 cells, so a full daily series for a
season is a few MB, against ~8.5 GB if a 2x2 window were written into each of the
40,836 patches.

    era5_daily_<year>_<season>.nc
        dims       time (days), lat, lon
        variables  t2m d2m skt tp sf ssrd strd ssr str sp u10 v10 sd tcc
        each (time, lat, lon) float32, with units and the aggregation used

Patches reference it by coordinates, not by copy. `era5_window()` below pulls the
cells covering a patch and `summarise()` derives the per-patch features at load
time, which is where the summarising belongs -- storing derived summaries would
bake in one choice of feature.

    python3 1b_build_era5_cube.py --csv-dir ~/Downloads/era5_daily -o ~/era5
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import xarray as xr

VARS = ["t2m", "d2m", "skt", "tp", "sf", "ssrd", "strd", "ssr", "str",
        "sp", "u10", "v10", "sd", "tcc"]

META = {  # units, daily aggregation, matching Era5_step_2_download_gee.py
    "t2m":  ("K", "mean", "2m air temperature"),
    "d2m":  ("K", "mean", "2m dewpoint temperature"),
    "skt":  ("K", "mean", "skin (surface) temperature"),
    "tp":   ("m", "sum", "total precipitation"),
    "sf":   ("m of water equivalent", "sum", "snowfall"),
    "ssrd": ("J m-2", "sum", "incoming shortwave radiation"),
    "strd": ("J m-2", "sum", "incoming longwave radiation"),
    "ssr":  ("J m-2", "sum", "net shortwave radiation"),
    "str":  ("J m-2", "sum", "net longwave radiation"),
    "sp":   ("Pa", "mean", "surface pressure"),
    "u10":  ("m s-1", "mean", "10m eastward wind"),
    "v10":  ("m s-1", "mean", "10m northward wind"),
    "sd":   ("m", "mean", "snow depth water equivalent"),
    "tcc":  ("1", "mean", "total cloud cover"),
}


def build(csv_path, out_dir):
    name = os.path.basename(csv_path).replace(".csv", "")
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    # ERA5 cell centres come back as floats; round so they form an exact grid
    df["lat"] = df["lat"].round(4)
    df["lon"] = df["lon"].round(4)

    ds = (df.set_index(["date", "lat", "lon"])[VARS]
            .to_xarray()
            .rename({"date": "time"})
            .astype("float32"))

    # a 0.25 deg ERA5 cube (land AND ocean) is built from the era5_0p25_* CSVs
    # of 1a; everything else about the layout is identical.
    is_era5 = name.startswith("era5_0p25")
    for v in VARS:
        u, agg, desc = META[v]
        if is_era5:
            src = f"ECMWF/ERA5/HOURLY, daily {agg}"
        else:
            src = ("ECMWF/ERA5/HOURLY, daily mean" if v == "tcc"
                   else "ECMWF/ERA5_LAND/DAILY_AGGR")
        ds[v].attrs.update(units=u, long_name=f"ERA5 {desc} (daily {agg})",
                           cell_methods=f"time: {agg} (interval: 1 day)",
                           source=src)
    ds.lat.attrs.update(units="degrees_north", standard_name="latitude")
    ds.lon.attrs.update(units="degrees_east", standard_name="longitude")
    ds.attrs.update(
        title=f"Daily ERA5 over the Greenland AOI, {name}",
        Conventions="CF-1.10",
        grid=("ERA5 0.25 degree native, land and ocean" if is_era5 else
              "ERA5-Land 0.1 degree native; tcc resampled from ERA5 0.25 degree"),
        note=("Stored at native resolution on its own grid. Patches reference "
              "this by coordinate; nothing is broadcast to the 30 m image grid."),
    )

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, name + ".nc")
    enc = {v: {"zlib": True, "complevel": 4} for v in VARS}
    ds.to_netcdf(out, encoding=enc)
    mb = os.path.getsize(out) / 1e6
    print(f"{name}: {ds.sizes['time']} days x {ds.sizes['lat']}x{ds.sizes['lon']} "
          f"cells -> {mb:.1f} MB")
    return out


# ------------------------------------------------------------------ loader
def _slice(ds, lat, lon, pad):
    la0, la1 = float(np.nanmin(lat)), float(np.nanmax(lat))
    lo0, lo1 = float(np.nanmin(lon)), float(np.nanmax(lon))
    step_la = float(abs(ds.lat[1] - ds.lat[0])) if ds.sizes["lat"] > 1 else 0.1
    step_lo = float(abs(ds.lon[1] - ds.lon[0])) if ds.sizes["lon"] > 1 else 0.1
    return ds.sel(
        lat=slice(*sorted([la0 - pad * step_la, la1 + pad * step_la],
                          reverse=bool(ds.lat[0] > ds.lat[-1]))),
        lon=slice(lo0 - pad * step_lo, lo1 + pad * step_lo),
    )


def era5_window(ds, lat, lon, pad=1, max_pad=1):
    """The ERA5 cells covering a patch. `lat`/`lon` are the patch's own grids.

    ERA5-Land is land-masked, so a patch on the coast can sit inside the grid
    rectangle and still have no cell carrying data. The pad is therefore widened
    until the window holds at least one finite cell, up to `max_pad`. At 0.1 deg
    that reaches about 44 km, which covers the AOI's southern edge patches; a
    patch still empty at `max_pad` is open water and genuinely has no ERA5-Land
    value, which `summarise()` reports as NaN rather than inventing one.

    **Default is max_pad=1, i.e. no widening.** Measured on the pooled
    2020/summer tree: every patch that needs pad>=2 carries at most 0.03 % glacier
    and none above 1 %, so widening only reaches values up to 44 km away for
    patches with nothing to detect. Raise it only with a reason.
    """
    win = _slice(ds, lat, lon, pad)
    for p in range(pad + 1, max_pad + 1):
        if "t2m" in win and np.isfinite(np.asarray(win["t2m"].values)).any():
            return win
        win = _slice(ds, lat, lon, p)
    return win


def summarise(win, freeze=273.15):
    """Per-patch features from the daily series. Derived, never stored.

    **Superseded 2026-11-02 by `era5_pixel_fields()` for dataset use.** This
    takes a spatial mean over the covering cells, which discards within-patch
    variation; Zahra asked for per-pixel assignment from the containing cell
    instead. Kept because the diagnostics outputs quote its numbers.

    Spatial mean over the covering cells, then the temporal reductions that
    a single composite-window value cannot express.

    A patch wholly outside the ERA5-Land land mask has no covering cell. That is
    not an error -- those patches are open water in Davis Strait and carry no
    glacier -- but it must not come back looking like valid cold weather. An
    empty window would otherwise give pdd 0.0 and melt_days 0, which read as
    legitimate values. Return NaN and a cell count instead.
    """
    # count cells that actually carry data, not grid cells. A window can overlap
    # the grid rectangle and still be all-ocean: ERA5-Land is land-masked, so the
    # cube is NaN wherever the 0.1 deg cell is sea. Patches on the AOI's southern
    # edge hit this with pad=1 and need a wider pad to reach a land cell.
    n_cells = (0 if "t2m" not in win
               else int(np.isfinite(np.asarray(win["t2m"].values)).any(
                   axis=0 if win["t2m"].ndim == 3 else None).sum())
               if win["t2m"].ndim == 3
               else int(np.isfinite(np.asarray(win["t2m"].values)).sum()))
    if n_cells == 0:
        keys = ([f"{v}_mean" for v in VARS] +
                ["t2m_max", "t2m_min", "pdd", "tp_total", "sf_total",
                 "ssrd_total", "wind_mean"])
        out = {k: float("nan") for k in keys}
        out.update(melt_days=-1, era5_cells=0)
        return out

    s = win.mean(dim=[d for d in ("lat", "lon") if d in win.dims])
    t2m = s["t2m"]
    out = {f"{v}_mean": float(s[v].mean()) for v in VARS}
    out.update(
        t2m_max=float(t2m.max()),
        t2m_min=float(t2m.min()),
        pdd=float(np.maximum(t2m - freeze, 0).sum()),      # positive degree days
        melt_days=int((t2m > freeze).sum()),
        tp_total=float(s["tp"].sum()),
        sf_total=float(s["sf"].sum()),
        ssrd_total=float(s["ssrd"].sum()),
        wind_mean=float(np.hypot(s["u10"], s["v10"]).mean()),
        era5_cells=n_cells,
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("-o", "--out-dir", required=True)
    a = ap.parse_args()
    # both sources: era5_daily_* is ERA5-Land 0.1 deg, era5_0p25_daily_* is
    # ERA5 0.25 deg. build() tells them apart by filename.
    d = os.path.expanduser(a.csv_dir)
    files = sorted(set(glob.glob(os.path.join(d, "era5_daily_*.csv")) +
                       glob.glob(os.path.join(d, "era5_0p25_daily_*.csv"))))
    if not files:
        raise SystemExit(
            f"no era5_daily_*.csv or era5_0p25_daily_*.csv in {a.csv_dir}")
    print(f"{len(files)} CSV(s) to build:")
    for f in files:
        print("   ", os.path.basename(f))
    for f in files:
        build(f, os.path.expanduser(a.out_dir))


# ------------------------------------------- per-pixel assignment (2026-11-02)
# Zahra, 2026-11-01: "assign each pixel the original climate value from the cell
# corresponding to its geographic location. There is no need to average the
# values across the patch or interpolate between cells." `summarise()` above
# does average across the patch and is superseded for dataset use; it is kept
# because the diagnostics scripts quote its numbers.

PIXEL_FEATURES = ([f"{v}_mean" for v in VARS] +
                  ["t2m_max", "t2m_min", "pdd", "melt_days",
                   "tp_total", "sf_total", "ssrd_total", "wind_mean"])

_CELL_CACHE = {}


def cell_features(ds, freeze=273.15):
    """Temporal reductions per ERA5 cell, one (lat, lon) array each.

    Reducing over time BEFORE assigning to pixels is what keeps per-pixel
    assignment cheap. The AOI is ~480 cells, so every feature is a 20x24 array.
    Assigning first and reducing after would materialise (time, 256, 256) per
    variable per patch -- the broadcast cost this cube layout exists to avoid.

    Cells outside the ERA5-Land mask are NaN in every feature, the counters
    included. `pdd` and `melt_days` have to be masked explicitly: xarray's sum
    skips NaN, so an all-ocean cell would otherwise return a plausible-looking
    0 positive degree-days and 0 melt days instead of "no data".
    """
    key = (ds.attrs.get("title", ""), ds.sizes.get("time"),
           ds.sizes.get("lat"), ds.sizes.get("lon"), float(freeze))
    if key in _CELL_CACHE:
        return _CELL_CACHE[key]

    t2m = ds["t2m"]
    out = {f"{v}_mean": ds[v].mean("time") for v in VARS}
    out.update(
        t2m_max=t2m.max("time"),
        t2m_min=t2m.min("time"),
        pdd=np.maximum(t2m - freeze, 0).sum("time"),
        melt_days=(t2m > freeze).sum("time"),
        tp_total=ds["tp"].sum("time"),
        sf_total=ds["sf"].sum("time"),
        ssrd_total=ds["ssrd"].sum("time"),
        wind_mean=np.hypot(ds["u10"], ds["v10"]).mean("time"),
    )
    valid = np.isfinite(np.asarray(t2m.values)).any(axis=0)
    feat = {}
    for k, v in out.items():
        a = np.array(np.asarray(v.values), dtype="float32")
        a[~valid] = np.nan
        feat[k] = a
    feat["_valid"] = valid
    _CELL_CACHE[key] = feat
    return feat


def _cell_index(axis, values, tol=0.5):
    """Index of the cell whose centre is nearest each value; -1 if off-grid.

    The grid is regular, so this is arithmetic, not a search, and on a regular
    grid the nearest centre IS the containing cell. A value more than `tol`
    cells beyond the edge returns -1 rather than snapping to the edge cell:
    snapping would be extrapolation, which is the thing we were asked to avoid.
    NaN coordinates (patches with no valid geolocation) also return -1.
    """
    a = np.asarray(axis, dtype="float64")
    step = (a[1] - a[0]) if a.size > 1 else 0.1
    with np.errstate(invalid="ignore"):
        pos = (np.asarray(values, dtype="float64") - a[0]) / step
    bad = ~np.isfinite(pos) | (pos < -tol) | (pos > a.size - 1 + tol)
    idx = np.rint(np.where(np.isfinite(pos), pos, 0.0)).astype(np.int64)
    np.clip(idx, 0, a.size - 1, out=idx)
    idx[bad] = -1
    return idx


def era5_pixel_fields(ds, lat, lon, freeze=273.15, features=None, tol=0.5):
    """Per-pixel ERA5: every pixel takes its own containing cell's value.

    No spatial averaging, no interpolation. A 7.68 km patch straddling two
    0.1 deg cells keeps both values, each on the pixels that actually fall in
    that cell, so within-patch spatial variation survives. Pixels whose
    containing cell is off-grid, or on-grid but ocean under the ERA5-Land mask,
    come back NaN -- substituting a neighbouring cell's value would be the
    interpolation this replaces.

    `lat`/`lon` are the patch's own (H, W) coordinate grids, as stored.

    Returns one (H, W) float32 array per feature in `features`
    (default PIXEL_FEATURES), plus:
        era5_valid  (H, W) bool   pixels that resolved to a cell carrying data
        era5_cell   (H, W) int32  flat cell id, -1 where invalid. The number of
                                  distinct ids is the within-patch variation,
                                  which is what makes this checkable.
    """
    feat = cell_features(ds, freeze)
    names = list(features) if features is not None else PIXEL_FEATURES
    la = np.asarray(lat, dtype="float64")
    lo = np.asarray(lon, dtype="float64")
    if la.shape != lo.shape:
        raise ValueError(f"lat {la.shape} and lon {lo.shape} must match")

    iy = _cell_index(np.asarray(ds.lat.values), la, tol)
    ix = _cell_index(np.asarray(ds.lon.values), lo, tol)
    on_grid = (iy >= 0) & (ix >= 0)

    valid = np.zeros(la.shape, dtype=bool)
    valid[on_grid] = feat["_valid"][iy[on_grid], ix[on_grid]]

    out = {}
    for k in names:
        a = np.full(la.shape, np.nan, dtype="float32")
        a[on_grid] = feat[k][iy[on_grid], ix[on_grid]]
        out[k] = a

    cell = np.full(la.shape, -1, dtype="int32")
    cell[valid] = (iy[valid] * int(ds.sizes["lon"]) + ix[valid]).astype("int32")
    out["era5_valid"] = valid
    out["era5_cell"] = cell
    return out


def era5_pixel_fields_filled(land, era5, lat, lon, freeze=273.15,
                             features=None):
    """Per-pixel ERA5 with ERA5-Land preferred and ERA5 filling the ocean.

    ERA5-Land is 0.1 deg (~11 km) but land-masked, so it leaves 23,124 of the
    40,836 patches with no record. ERA5 is land-and-ocean but 0.25 deg (~28 km),
    coarse enough that a 7.68 km patch usually sits inside one cell and keeps no
    within-patch variation. Preferring the finer grid where it has data and
    falling back to the coarser one elsewhere keeps both properties where they
    are available, which is what Zahra's two points together ask for.

    This is a per-pixel choice, not a per-patch one: a coastal patch can take
    ERA5-Land on its inland pixels and ERA5 on its seaward ones. Still no
    averaging and no interpolation -- each pixel carries one cell's value.

    Adds to the returned dict:
        era5_source  (H, W) int8   0 none, 1 ERA5-Land 0.1 deg, 2 ERA5 0.25 deg

    `era5_cell` stays comparable within a source but NOT across the two grids;
    read it together with `era5_source`.
    """
    names = list(features) if features is not None else PIXEL_FEATURES
    # ERA5-Land keeps the half-cell edge cutoff so off-grid pixels fall through
    # to ERA5; ERA5 itself is pure nearest-cell (no cutoff), per Zahra
    # 2026-11-13, so every pixel with valid lat/lon gets a value.
    a = era5_pixel_fields(land, lat, lon, freeze, names)
    b = era5_pixel_fields(era5, lat, lon, freeze, names, tol=np.inf)

    use_b = (~a["era5_valid"]) & b["era5_valid"]
    out = {}
    for k in names:
        merged = np.array(a[k], dtype="float32")
        merged[use_b] = b[k][use_b]
        out[k] = merged

    out["era5_valid"] = a["era5_valid"] | b["era5_valid"]
    cell = np.array(a["era5_cell"], dtype="int32")
    cell[use_b] = b["era5_cell"][use_b]
    out["era5_cell"] = cell

    src = np.zeros(np.asarray(lat).shape, dtype="int8")
    src[a["era5_valid"]] = 1
    src[use_b] = 2
    out["era5_source"] = src
    return out
