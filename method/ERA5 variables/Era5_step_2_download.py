"""
=============================================================================
STEP 2: Download ERA5 Data — Glacier-Relevant Variables
=============================================================================
Downloads ERA5 reanalysis variables relevant to glacier mass balance and
snow/ice dynamics, based on established glacier-climate studies:

- Temperature: controls melt rates and snow/rain partitioning
- Precipitation: primary mass input to glaciers
- Humidity: affects turbulent heat exchange at glacier surface
- Radiation: drives surface energy balance (shortwave + longwave)
- Pressure: affects turbulent fluxes and temperature lapse rates
- Wind: controls turbulent heat exchange and snow redistribution
- Snow depth: ERA5 modeled snow on surrounding terrain

References:
  Hock (2005) — Glacier melt: a review of processes and their modelling.
    Progress in Physical Geography, 29(3), 362-391.
  Oerlemans (2001) — Glaciers and Climate Change. Balkema.
  Réveillet et al. (2021) — Sci. Total Environ., doi:10.1016/j.scitotenv.2021.151738

Reads manifest from Step 1, fixes null lat/lon, downloads 23 unique dates.
=============================================================================
"""

import json
from xmlrpc import client
import cdsapi
import xarray as xr
import numpy as np
from pathlib import Path
from pyproj import Transformer
import zipfile

# =============================================================================
# CONFIGURATION
# =============================================================================
DATASET_ROOT = Path(r"inv_r_128_s_64")
MANIFEST_FILE = Path("era5_download_manifest_2015.json")
ERA5_DOWNLOAD_DIR = Path("era5_downloads_2015")
ERA5_DOWNLOAD_DIR.mkdir(exist_ok=True)

# =============================================================================
# ERA5 VARIABLES — glacier-relevant set
#
# Organized by physical process following Hock (2005) energy balance framework:
#   Q_melt = SW_in(1-α) + LW_in - LW_out + Q_sensible + Q_latent + Q_rain
#
# Each variable includes:
#   cds_name:    CDS API variable name
#   short_name:  variable abbreviation in ERA5 files
#   description: what it represents
#   units:       physical units
#   aggregation: how to combine 24 hourly values into daily
# =============================================================================
VARIABLES = {
    # --- TEMPERATURE ---
    # Controls melt rates, snow/rain partitioning, and longwave emission
    '2m_temperature': {
        'short_name': 't2m',
        'description': 'ERA5 2m air temperature (daily mean)',
        'units': 'K',
        'aggregation': 'mean',
    },
    '2m_dewpoint_temperature': {
        'short_name': 'd2m',
        'description': 'ERA5 2m dewpoint temperature (daily mean)',
        'units': 'K',
        'aggregation': 'mean',
    },
    'skin_temperature': {
        'short_name': 'skt',
        'description': 'ERA5 skin (surface) temperature (daily mean)',
        'units': 'K',
        'aggregation': 'mean',
    },

    # --- PRECIPITATION ---
    # Primary mass input; snow vs rain determined by temperature
    'total_precipitation': {
        'short_name': 'tp',
        'description': 'ERA5 total precipitation (daily sum)',
        'units': 'm',
        'aggregation': 'sum',
    },
    'snowfall': {
        'short_name': 'sf',
        'description': 'ERA5 snowfall (daily sum)',
        'units': 'm of water equivalent',
        'aggregation': 'sum',
    },

    # --- RADIATION ---
    # Drives surface energy balance; shortwave is dominant melt energy source
    'surface_solar_radiation_downwards': {
        'short_name': 'ssrd',
        'description': 'ERA5 incoming shortwave radiation (daily sum)',
        'units': 'J/m²',
        'aggregation': 'sum',
    },
    'surface_thermal_radiation_downwards': {
        'short_name': 'strd',
        'description': 'ERA5 incoming longwave radiation (daily sum)',
        'units': 'J/m²',
        'aggregation': 'sum',
    },
    'surface_net_solar_radiation': {
        'short_name': 'ssr',
        'description': 'ERA5 net shortwave radiation (daily sum)',
        'units': 'J/m²',
        'aggregation': 'sum',
    },
    'surface_net_thermal_radiation': {
        'short_name': 'str',
        'description': 'ERA5 net longwave radiation (daily sum)',
        'units': 'J/m²',
        'aggregation': 'sum',
    },

    # --- PRESSURE ---
    # Affects turbulent flux calculations and temperature lapse rates
    'surface_pressure': {
        'short_name': 'sp',
        'description': 'ERA5 surface pressure (daily mean)',
        'units': 'Pa',
        'aggregation': 'mean',
    },

    # --- WIND ---
    # Controls turbulent heat exchange (sensible + latent) and snow redistribution
    '10m_u_component_of_wind': {
        'short_name': 'u10',
        'description': 'ERA5 10m eastward wind component (daily mean)',
        'units': 'm/s',
        'aggregation': 'mean',
    },
    '10m_v_component_of_wind': {
        'short_name': 'v10',
        'description': 'ERA5 10m northward wind component (daily mean)',
        'units': 'm/s',
        'aggregation': 'mean',
    },

    # --- SNOW ---
    # ERA5 modeled snow state on surrounding terrain
    'snow_depth': {
        'short_name': 'sd',
        'description': 'ERA5 snow depth water equivalent (daily mean)',
        'units': 'm',
        'aggregation': 'mean',
    },

    # --- CLOUD COVER ---
    # Modulates incoming radiation; affects albedo feedback
    'total_cloud_cover': {
        'short_name': 'tcc',
        'description': 'ERA5 total cloud cover fraction (daily mean)',
        'units': '0-1',
        'aggregation': 'mean',
    },
}


def fix_manifest_latlons(manifest):
    """Compute lat/lon for groups with null coordinates."""
    transformers = {}
    fixed = 0

    for key, info in manifest['groups'].items():
        if info.get('lat') is not None and info.get('lon') is not None:
            continue

        epsg = info.get('epsg')
        if not epsg or not info['files']:
            continue

        file_path = DATASET_ROOT / info['files'][0]
        if not file_path.exists():
            print(f"  WARNING: {file_path} not found")
            continue

        try:
            ds = xr.open_dataset(file_path)
            cx = float((ds.coords['x'].values.min() + ds.coords['x'].values.max()) / 2)
            cy = float((ds.coords['y'].values.min() + ds.coords['y'].values.max()) / 2)
            ds.close()

            if epsg not in transformers:
                transformers[epsg] = Transformer.from_crs(
                    f"EPSG:{epsg}", "EPSG:4326", always_xy=True
                )
            lon, lat = transformers[epsg].transform(cx, cy)
            info['lat'] = round(lat, 4)
            info['lon'] = round(lon, 4)
            fixed += 1
        except Exception as e:
            print(f"  WARNING: {key}: {e}")

    print(f"Fixed lat/lon for {fixed} groups")
    with open(MANIFEST_FILE, 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def compute_bounding_box(manifest, margin_deg=0.5):
    lats, lons = [], []
    for info in manifest['groups'].values():
        if info.get('lat') is not None:
            lats.append(info['lat'])
            lons.append(info['lon'])
    if not lats:
        raise ValueError("No valid coordinates")

    north = np.ceil((max(lats) + margin_deg) * 4) / 4
    south = np.floor((min(lats) - margin_deg) * 4) / 4
    west = np.floor((min(lons) - margin_deg) * 4) / 4
    east = np.ceil((max(lons) + margin_deg) * 4) / 4
    return [north, west, south, east]


def download_era5_for_date(client, date_str, area, output_path):
    if output_path.exists():
        print(f"  Already exists: {output_path.name}")
        return True

    print(f"  Downloading {date_str} ({len(VARIABLES)} variables)...", end=" ", flush=True)
    try:
        client.retrieve(
            'reanalysis-era5-single-levels',
            {
                'product_type': 'reanalysis',
                'variable': list(VARIABLES.keys()),
                'year': date_str[:4],
                'month': date_str[5:7],
                'day': date_str[8:10],
                'time': [f'{h:02d}:00' for h in range(24)],
                'area': area,
                'data_format': 'netcdf',
                'download_format': 'zip',
            },
            str(output_path)
        )
        
        # Extract the zip file immediately after downloading
        extract_dir = output_path.with_suffix('')
        extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(output_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
            
        print("✓")
        return True
    except Exception as e:
        print(f"✗ {e}")
        return False


def compute_daily_values_per_location(era5_path, locations):
    """
    Compute daily aggregates for each (lat, lon) from the ERA5 hourly file.
    Returns: {group_key: {short_name: value, ...}}
    """
    # Point to the folder where we just extracted the zip file
    extract_dir = era5_path.with_suffix('')
    
    # Open the extracted .nc file(s) inside that folder
    ds = xr.open_mfdataset(f"{extract_dir}/*.nc", engine='netcdf4')

    lat_dim = 'latitude' if 'latitude' in ds.dims else 'lat'
    lon_dim = 'longitude' if 'longitude' in ds.dims else 'lon'

    results = {}

    for group_key, (lat, lon) in locations.items():
        group_results = {}

        for var_name, var_info in VARIABLES.items():
            sn = var_info['short_name']
            agg = var_info['aggregation']

            # Find variable in dataset
            data_var = None
            for candidate in [sn, sn.upper(), var_name]:
                if candidate in ds.data_vars:
                    data_var = candidate
                    break

            if data_var is None:
                group_results[sn] = np.nan
                continue

            try:
                data = ds[data_var].sel(
                    **{lat_dim: lat, lon_dim: lon}, method='nearest'
                )
            except Exception:
                data = ds[data_var]

            if agg == 'sum':
                group_results[sn] = float(np.nansum(data.values))
            else:  # mean
                group_results[sn] = float(np.nanmean(data.values))

        results[group_key] = group_results

    ds.close()
    return results

def main():
    if not MANIFEST_FILE.exists():
        print(f"ERROR: {MANIFEST_FILE} not found. Run Step 1 first!")
        return

    with open(MANIFEST_FILE) as f:
        manifest = json.load(f)

    print("Fixing null lat/lon coordinates...")
    manifest = fix_manifest_latlons(manifest)

    # Organize: date → {group_key: (lat, lon)}
    date_to_groups = {}
    for key, info in manifest['groups'].items():
        d = info.get('date')
        lat, lon = info.get('lat'), info.get('lon')
        if d and lat is not None:
            date_to_groups.setdefault(d, {})[key] = (lat, lon)

    unique_dates = sorted(date_to_groups.keys())
    print(f"\nDates to download: {len(unique_dates)}")
    print(f"Variables per date: {len(VARIABLES)}")
    print(f"Variables: {', '.join(v['short_name'] for v in VARIABLES.values())}")

    area = compute_bounding_box(manifest)
    print(f"Bounding box [N,W,S,E]: {area}")

    client = cdsapi.Client()

    all_group_values = {}

    for i, date_str in enumerate(unique_dates):
        groups_for_date = date_to_groups[date_str]
        print(f"\n[{i+1}/{len(unique_dates)}] {date_str} ({len(groups_for_date)} groups)")

        output_path = ERA5_DOWNLOAD_DIR / f"era5_{date_str}.zip"
        success = download_era5_for_date(client, date_str, area, output_path)

        if success and output_path.exists():
            group_vals = compute_daily_values_per_location(output_path, groups_for_date)
            all_group_values.update(group_vals)

            # Print one example
            ex_key = list(group_vals.keys())[0]
            ex_vals = group_vals[ex_key]
            t2m = ex_vals.get('t2m', np.nan)
            tp = ex_vals.get('tp', np.nan)
            print(f"  Example ({ex_key}): t2m={t2m:.2f}K, tp={tp:.6f}m, "
                  f"+{len(ex_vals)-2} more vars")
        else:
            for gk in groups_for_date:
                all_group_values[gk] = {
                    v['short_name']: np.nan for v in VARIABLES.values()
                }

    # Save per-group values
    group_output = Path("era5_group_values.json")
    json_safe = {
        gk: {k: (None if (isinstance(v, float) and np.isnan(v)) else round(v, 6))
             for k, v in vals.items()}
        for gk, vals in all_group_values.items()
    }
    with open(group_output, 'w') as f:
        json.dump(json_safe, f, indent=2)

    # Save per-date fallback
    date_values = {}
    for gk, vals in all_group_values.items():
        date = gk.split('_')[0]
        date_values[date] = vals

    date_output = Path("era5_daily_values_2015.json")
    json_safe_dates = {
        d: {k: (None if (isinstance(v, float) and np.isnan(v)) else round(v, 6))
            for k, v in vals.items()}
        for d, vals in date_values.items()
    }
    with open(date_output, 'w') as f:
        json.dump(json_safe_dates, f, indent=2)

    print(f"\n{'='*60}")
    print(f"DOWNLOAD COMPLETE")
    print(f"{'='*60}")
    print(f"Per-group values: {group_output} ({len(json_safe)} groups)")
    print(f"Per-date values:  {date_output} ({len(json_safe_dates)} dates)")
    print(f"Raw ERA5 files:   {ERA5_DOWNLOAD_DIR}/")
    print(f"Variables saved:  {len(VARIABLES)}")
    for sn_info in VARIABLES.values():
        print(f"  {sn_info['short_name']:6s} — {sn_info['description']}")
    print(f"\nNext: run era5_step3_add_to_nc.py")


if __name__ == "__main__":
    main()