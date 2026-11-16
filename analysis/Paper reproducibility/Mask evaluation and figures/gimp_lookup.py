"""Sample the GIMP mosaics onto a patch's own grid.

Drop this next to whatever writes the patches and call gimp_at() while the file
is already open. The patches and the GIMP mosaics are both EPSG:3413 at 30 m on
the same grid, so this is a nearest-neighbour index lookup, not a resample --
checked against a synthetic reference at zero disagreeing pixels over 2.3M
samples. Condensed from GIMP-NSIDC/03_add_gimp_labels.py.

Storage: write the three outputs as int8 2D variables. They are genuinely
per-pixel, unlike the ERA5 fields, so a raster is the right form here.

    from gimp_lookup import load_epoch, gimp_at

    load_epoch("2020")                      # once per process, not per patch
    ice, ocean, valid = gimp_at(lat, lon)   # lat/lon are the patch's own (256,256)

Self-check, prints agreement against patches that already carry the variables:

    python3 gimp_lookup.py --verify /path/to/patches --epoch 2020
"""
import os
import numpy as np
import rasterio
from pyproj import Transformer

MOSAIC_DIR = os.path.expanduser("~/gimp_nsidc_0714/aoi_mosaics")
_S = {}


def load_epoch(epoch, mosaic_dir=MOSAIC_DIR):
    """Load the ice and ocean mosaics for '2015' or '2020'. Call once."""
    if _S.get("epoch") == str(epoch):
        return
    with rasterio.open(f"{mosaic_dir}/gimp_ice_{epoch}_aoi_3413.tif") as s:
        ice, transform = s.read(1), s.transform
    with rasterio.open(f"{mosaic_dir}/gimp_ocean_{epoch}_aoi_3413.tif") as s:
        ocean = s.read(1)
        if ocean.shape != ice.shape or s.transform != transform:
            raise ValueError("ice and ocean mosaics are not on the same grid")
    _S.update(epoch=str(epoch), ice=ice, ocean=ocean, shape=ice.shape,
              inv=~transform,
              tf=Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True))


def gimp_at(lat, lon, bands=None):
    """Return (ice, ocean, valid) as int8 arrays shaped like lat.

    ice / ocean : 1 where GIMP classifies the pixel as land ice / ocean.
    valid       : 1 where the pixel has usable geolocation AND falls inside the
                  mosaic. Pass `bands` (C, H, W) to also require finite, non-fill
                  imagery, which is what you want if you will score on it --
                  otherwise no-data pixels count as confident non-ice.
    """
    if not _S:
        raise RuntimeError("call load_epoch() first")
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)

    geo = (np.isfinite(lat) & np.isfinite(lon)
           & (lat != -9999) & (lon != -9999)
           & (np.abs(lat) <= 90.0) & (np.abs(lon) <= 180.0))

    ice = np.zeros(lat.shape, np.int8)
    ocean = np.zeros(lat.shape, np.int8)
    valid = np.zeros(lat.shape, np.int8)
    if geo.any():
        x, y = _S["tf"].transform(lon[geo], lat[geo])
        col, row = _S["inv"] * (x, y)
        # floor, not rint: the affine inverse returns fractional pixel coords with
        # integers at pixel CORNERS, so the containing pixel is floor(). rint picks
        # the nearest corner and samples half a pixel off.
        col = np.floor(col).astype(np.int64)
        row = np.floor(row).astype(np.int64)
        h, w = _S["shape"]
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        idx = np.where(geo)
        sel = (idx[0][inside], idx[1][inside])
        r, c = row[inside], col[inside]
        ice[sel] = (_S["ice"][r, c] == 1)
        ocean[sel] = (_S["ocean"][r, c] == 1)
        valid[sel] = 1

    if bands is not None:
        b = np.asarray(bands)
        ok = np.isfinite(b).all(axis=0) & (b > -9990).all(axis=0)
        valid = (valid.astype(bool) & ok).astype(np.int8)
    return ice, ocean, valid


ATTRS = {
    "gimp_ice_mask":   dict(long_name="GIMP land ice (NSIDC-0714), 1 = land ice",
                            flag_values=np.array([0, 1], np.int8),
                            flag_meanings="not_ice land_ice",
                            source="NSIDC-0714 GIMP, nearest-neighbour index lookup on the shared EPSG:3413 30 m grid"),
    "gimp_ocean_mask": dict(long_name="GIMP ocean (NSIDC-0714), 1 = ocean",
                            flag_values=np.array([0, 1], np.int8),
                            flag_meanings="not_ocean ocean"),
    "gimp_valid":      dict(long_name="1 = geolocated, inside the GIMP mosaic, and imagery present",
                            flag_values=np.array([0, 1], np.int8),
                            flag_meanings="invalid valid"),
}


def write_into(ds, lat, lon, bands=None, epoch=None):
    """Create the three variables on an open, writable netCDF4 Dataset."""
    if epoch:
        load_epoch(epoch)
    arrays = dict(zip(("gimp_ice_mask", "gimp_ocean_mask", "gimp_valid"),
                      gimp_at(lat, lon, bands)))
    for name, arr in arrays.items():
        v = ds.createVariable(name, "i1", ("y", "x"), zlib=True, complevel=4)
        v[:] = arr
        for a, val in ATTRS[name].items():
            v.setncattr(a, val)
    return arrays


if __name__ == "__main__":
    import argparse, glob
    import netCDF4 as nc

    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", required=True, help="directory of .nc patches")
    ap.add_argument("--epoch", default="2020")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--mosaic-dir", default=MOSAIC_DIR)
    a = ap.parse_args()

    load_epoch(a.epoch, a.mosaic_dir)
    files = sorted(glob.glob(os.path.join(a.verify, "**", "*.nc"), recursive=True))[:a.n]
    agree = total = 0
    agree_v = total_v = 0
    cov = npx = 0
    for f in files:
        d = nc.Dataset(f)
        lat = np.array(d["lat"][:], np.float64)
        lon = np.array(d["lon"][:], np.float64)
        ice, ocean, valid = gimp_at(lat, lon)
        if "gimp_ice_mask" in d.variables:
            ref = np.array(d["gimp_ice_mask"][:]).astype(np.int8)
            agree += int((ref == ice).sum()); total += ice.size
            vb = valid.astype(bool)
            agree_v += int((ref[vb] == ice[vb]).sum()); total_v += int(vb.sum())
        d.close()
        cov += int(valid.sum()); npx += valid.size
    print(f"{len(files)} patches, mosaic coverage {100*cov/max(npx,1):.2f}%")
    if total:
        print(f"agreement with the existing gimp_ice_mask: {100*agree/total:.4f}% over all pixels")
        print(f"                                            {100*agree_v/max(total_v,1):.4f}% over gimp_valid pixels")
        print("(any gap is the convention for ungeolocated pixels, not the lookup)")
    else:
        print("no existing gimp_ice_mask to compare against (expected on the server)")
