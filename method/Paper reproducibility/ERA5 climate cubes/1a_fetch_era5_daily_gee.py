"""1a. Fetch DAILY ERA5 over both composite windows, for the whole AOI at once.

Run in Colab. Produces four CSVs in Drive, one per year-season:
    era5_daily_<year>_<season>.csv   columns: date, lon, lat, <14 variables>

Why a single AOI-wide table rather than per-patch values: ERA5-Land is 0.1 deg
(~11 km) and the AOI is 2 deg x 5 deg, so the whole area is about 1,000 cells.
One day of the entire AOI is smaller than one patch's worth of broadcast raster.
Per-patch extraction happens at load time from the cube built by 1b.

The existing Era5_step_*_gee.py scripts fetch ONE date; that is why the only ERA5
in the dataset today is 2020-08-01 and 2020-03-15. This replaces that.

BEFORE RUNNING: execute the PRINT BANDS cell. GEE band names for the daily
aggregate collections change between dataset versions and the map below is
written from documentation, not verified against the live catalog.
"""

import ee

PROJECT = "ee-research-ml"   # same project as the v2 Landsat exports

try:
    ee.Initialize(project=PROJECT)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=PROJECT)

AOI = ee.Geometry.Rectangle([-56.0, 64.0, -51.0, 66.0])   # W, S, E, N
DRIVE_FOLDER = "era5_daily"

WINDOWS = [
    ("2015", "summer", "2015-06-01", "2015-09-01"),
    ("2015", "winter", "2015-02-15", "2015-04-15"),
    ("2020", "summer", "2020-06-01", "2020-09-01"),
    ("2020", "winter", "2020-02-15", "2020-04-15"),
]

# ERA5-Land daily aggregates. short_name -> band in ECMWF/ERA5_LAND/DAILY_AGGR.
LAND_BANDS = {
    "t2m":  "temperature_2m",
    "d2m":  "dewpoint_temperature_2m",
    "skt":  "skin_temperature",
    "tp":   "total_precipitation_sum",
    "sf":   "snowfall_sum",
    "ssrd": "surface_solar_radiation_downwards_sum",
    "strd": "surface_thermal_radiation_downwards_sum",
    "ssr":  "surface_net_solar_radiation_sum",
    "str":  "surface_net_thermal_radiation_sum",
    "sp":   "surface_pressure",
    "u10":  "u_component_of_wind_10m",
    "v10":  "v_component_of_wind_10m",
    "sd":   "snow_depth_water_equivalent",
}
# tcc is NOT in ERA5-Land. It comes from ERA5 (31 km), a coarser grid, and is
# resampled onto the ERA5-Land cells here. Worth stating in the paper.
ERA5_HOURLY = "ECMWF/ERA5/HOURLY"
LAND_DAILY = "ECMWF/ERA5_LAND/DAILY_AGGR"
SCALE = 11132          # ERA5-Land nominal 0.1 deg

# --- ERA5 (non-Land), added 2026-11-02 -------------------------------------
# Zahra, 2026-11-01: "What about using ERA5 rather than ERA5-Land? ERA5 provides
# climate data over land and ocean." The reason this matters here: ERA5-Land is
# land-masked, so the cubes built from LAND_DAILY cover lon -53.40 to -51.10 only
# against an AOI of -56 to -51, and 23,124 of the 40,836 patches get no climate
# record at all. ERA5 is 0.25 deg (~28 km) rather than 0.1 deg (~11 km), so it
# trades resolution for coverage: a 7.68 km patch usually falls inside ONE ERA5
# cell, which is why ERA5-Land stays primary and this fills the ocean behind it.
#
# ERA5/HOURLY is used rather than a daily-aggregate collection because the daily
# reduction is already proven here for tcc, and because the non-Land daily
# aggregate's band naming could not be confirmed from the catalog. The names
# below are written from the hourly catalog page and the ERA5-Land analogues --
# NOT verified against the live collection. print_bands() checks them and the
# exporter refuses to run if any is wrong.
ERA5_BANDS = {
    "t2m":  "temperature_2m",
    "d2m":  "dewpoint_temperature_2m",
    "skt":  "skin_temperature",
    "tp":   "total_precipitation",
    "sf":   "snowfall",
    "ssrd": "surface_solar_radiation_downwards",
    "strd": "surface_thermal_radiation_downwards",
    "ssr":  "surface_net_solar_radiation",
    "str":  "surface_net_thermal_radiation",
    "sp":   "surface_pressure",
    "u10":  "u_component_of_wind_10m",
    "v10":  "v_component_of_wind_10m",
    "sd":   "snow_depth",
    "tcc":  "total_cloud_cover",
}
ERA5_SCALE = 27830     # ERA5 nominal 0.25 deg
# Daily reduction per variable, matching META in 1b_build_era5_cube.py. ERA5's
# accumulated bands arrive as hourly differences, so a day is their sum.
SUM_VARS = {"tp", "sf", "ssrd", "strd", "ssr", "str"}


# --------------------------------------------------------------- PRINT BANDS
def print_bands():
    """Run this first. Verifies every name in LAND_BANDS exists."""
    land = ee.Image(ee.ImageCollection(LAND_DAILY).first())
    have = set(land.bandNames().getInfo())
    print(f"{LAND_DAILY}: {len(have)} bands")
    missing = [f"{k} -> {v}" for k, v in LAND_BANDS.items() if v not in have]
    print("MISSING:" if missing else "all mapped bands present")
    for m in missing:
        print("  ", m)
    hourly = ee.Image(ee.ImageCollection(ERA5_HOURLY).first())
    hb = hourly.bandNames().getInfo()
    print(f"\n{ERA5_HOURLY}: {len(hb)} bands")
    bad = [f"{k} -> {v}" for k, v in ERA5_BANDS.items() if v not in hb]
    if bad:
        print("MISSING from ERA5_BANDS -- fix before exporting:")
        for b in bad:
            print("  ", b)
        print("\n  every band actually in this collection:")
        for b in sorted(hb):
            print("    ", b)
    else:
        print("all ERA5_BANDS present")
    return {"land_missing": missing, "era5_missing": bad}


# --------------------------------------------------------------- BUILD + EXPORT
def daily_image(date):
    """One image, 14 bands, for a single day."""
    d0 = ee.Date(date)
    d1 = d0.advance(1, "day")

    land = (ee.ImageCollection(LAND_DAILY)
            .filterDate(d0, d1).first()
            .select(list(LAND_BANDS.values()), list(LAND_BANDS)))

    tcc = (ee.ImageCollection(ERA5_HOURLY)
           .filterDate(d0, d1)
           .select("total_cloud_cover").mean().rename("tcc"))

    return land.addBands(tcc).set("date", d0.format("YYYY-MM-dd"))


def daily_image_era5(date):
    """One image, 14 bands, for a single day, from ERA5 (land AND ocean).

    Reduced from hourly here rather than taken from a daily-aggregate
    collection, so the aggregation is explicit and matches the ERA5-Land one:
    accumulations summed over the 24 hourly differences, states averaged.
    """
    d0 = ee.Date(date)
    d1 = d0.advance(1, "day")
    day = ee.ImageCollection(ERA5_HOURLY).filterDate(d0, d1)

    parts = []
    for short, band in ERA5_BANDS.items():
        one = day.select(band)
        red = one.sum() if short in SUM_VARS else one.mean()
        parts.append(red.rename(short))

    img = parts[0]
    for extra in parts[1:]:
        img = img.addBands(extra)
    return img.set("date", d0.format("YYYY-MM-dd"))


def export_window(year, season, start, end, source="land"):
    """source: "land" for ERA5-Land 0.1 deg, "era5" for ERA5 0.25 deg."""
    if source not in ("land", "era5"):
        raise ValueError(source)
    build = daily_image if source == "land" else daily_image_era5
    scale = SCALE if source == "land" else ERA5_SCALE
    prefix = (f"era5_daily_{year}_{season}" if source == "land"
              else f"era5_0p25_daily_{year}_{season}")

    n = ee.Date(end).difference(ee.Date(start), "day").getInfo()
    dates = [ee.Date(start).advance(i, "day") for i in range(int(n))]
    print(f"{year} {season} [{source}]: {len(dates)} days")

    def sample_day(d):
        img = build(d)
        return img.sample(region=AOI, scale=scale, geometries=True) \
                  .map(lambda f: f.set("date", img.get("date")))

    fc = ee.FeatureCollection([sample_day(d) for d in dates]).flatten()

    # lon/lat as plain columns so the CSV needs no geometry parsing
    def add_coords(f):
        c = f.geometry().coordinates()
        return f.set("lon", c.get(0), "lat", c.get(1)).setGeometry(None)

    fc = fc.map(add_coords)

    cols = (list(LAND_BANDS) + ["tcc"] if source == "land"
            else list(ERA5_BANDS))
    task = ee.batch.Export.table.toDrive(
        collection=fc,
        description=prefix,
        folder=DRIVE_FOLDER,
        fileNamePrefix=prefix,
        fileFormat="CSV",
        selectors=["date", "lon", "lat"] + cols,
    )
    task.start()
    print("   started:", task.id)
    return task


if __name__ == "__main__":
    import sys

    # which sources to export; default is ERA5 only, since the ERA5-Land cubes
    # already exist. Pass "both" to redo the lot.
    want = sys.argv[1] if len(sys.argv) > 1 else "era5"
    if want not in ("era5", "land", "both", "check"):
        raise SystemExit(f"usage: {sys.argv[0]} [era5|land|both|check]")
    if want == "check":
        print_bands()
        raise SystemExit("\ncheck only, nothing exported.")
    sources = ["land", "era5"] if want == "both" else [want]

    checked = print_bands()
    for src, key in (("land", "land_missing"), ("era5", "era5_missing")):
        if src in sources and checked[key]:
            raise SystemExit(
                f"\n{src}: band map is wrong, see MISSING above. Fix the map "
                "before exporting -- a wrong name does not error, it silently "
                "exports the wrong variable."
            )

    for src in sources:
        for y, s, a, b in WINDOWS:
            export_window(y, s, a, b, source=src)
    print("\nMonitor at https://code.earthengine.google.com/tasks")
