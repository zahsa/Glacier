"""
=============================================================================
STEP 3: Add ERA5 Variables to .nc Files (Parallelized)
=============================================================================
Adds all glacier-relevant ERA5 variables as spatially uniform bands.
Uses per-group values (date+tile) for accurate grid cell assignment.

ERA5 variables added (15 total):
  era5_t2m   — 2m air temperature [K]
  era5_d2m   — 2m dewpoint temperature [K]
  era5_skt   — skin temperature [K]
  era5_tp    — total precipitation [m]
  era5_sf    — snowfall [m w.e.]
  era5_r     — relative humidity [%]
  era5_ssrd  — incoming shortwave radiation [J/m²]
  era5_strd  — incoming longwave radiation [J/m²]
  era5_ssr   — net shortwave radiation [J/m²]
  era5_str   — net longwave radiation [J/m²]
  era5_sp    — surface pressure [Pa]
  era5_u10   — 10m eastward wind [m/s]
  era5_v10   — 10m northward wind [m/s]
  era5_sd    — snow depth water equivalent [m]
  era5_tcc   — total cloud cover [0-1]
=============================================================================
"""

import xarray as xr
import numpy as np
import json
import re
from pathlib import Path
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import time

# =============================================================================
# CONFIGURATION
# =============================================================================
DATASET_ROOT = Path(r"inv_r_128_s_64")
GROUP_VALUES_FILE = Path("era5_group_values_2015.json")
DAILY_VALUES_FILE = Path("era5_daily_values_2015.json")
NUM_WORKERS = 4

# Must match VARIABLES in Step 2
ERA5_VARIABLES = {
    't2m':  {'description': 'ERA5 2m air temperature (daily mean)',              'units': 'K'},
    'd2m':  {'description': 'ERA5 2m dewpoint temperature (daily mean)',         'units': 'K'},
    'skt':  {'description': 'ERA5 skin temperature (daily mean)',                'units': 'K'},
    'tp':   {'description': 'ERA5 total precipitation (daily sum)',              'units': 'm'},
    'sf':   {'description': 'ERA5 snowfall (daily sum)',                         'units': 'm w.e.'},
    'sh':   {'description': 'Specific humidity (calculated from d2m and sp)', 'units': 'kg/kg'},
    'ssrd': {'description': 'ERA5 incoming shortwave radiation (daily sum)',     'units': 'J/m²'},
    'strd': {'description': 'ERA5 incoming longwave radiation (daily sum)',      'units': 'J/m²'},
    'ssr':  {'description': 'ERA5 net shortwave radiation (daily sum)',          'units': 'J/m²'},
    'str':  {'description': 'ERA5 net longwave radiation (daily sum)',           'units': 'J/m²'},
    'sp':   {'description': 'ERA5 surface pressure (daily mean)',               'units': 'Pa'},
    'u10':  {'description': 'ERA5 10m eastward wind component (daily mean)',    'units': 'm/s'},
    'v10':  {'description': 'ERA5 10m northward wind component (daily mean)',   'units': 'm/s'},
    'sd':   {'description': 'ERA5 snow depth water equivalent (daily mean)',    'units': 'm'},
    'tcc':  {'description': 'ERA5 total cloud cover fraction (daily mean)',     'units': '0-1'},
}

# Globals for workers
_group_values = None
_daily_values = None


def _init_worker(group_path, daily_path):
    global _group_values, _daily_values
    if Path(group_path).exists():
        with open(group_path) as f:
            _group_values = json.load(f)
    else:
        _group_values = {}
    with open(daily_path) as f:
        _daily_values = json.load(f)


def _parse_date(fn_attr):
    match = re.match(r'(\d{4})(\d{2})(\d{2})T', str(fn_attr))
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return None


def _parse_tile(fn_attr):
    match = re.search(r'(T\d{2}[A-Z]{3})', str(fn_attr))
    if match:
        return match.group(1)
    return None


def add_era5_to_nc(file_path):
    global _group_values, _daily_values

    try:
        with xr.open_dataset(file_path) as ds:
            ds.load()

        # Skip if already processed (check for first variable)
        #if 'era5_t2m' in ds.data_vars:
        #    return f"SKIP (already done): {file_path.name}"

        fn = ds.attrs.get('fn', '')
        date = _parse_date(fn)
        tile = _parse_tile(fn)

        if not date:
            return f"SKIP (no date): {file_path.name}"

        # Look up: group key first, then date fallback
        group_key = f"{date}_{tile}" if tile else date
        era5_vals = _group_values.get(group_key)
        if era5_vals is None:
            era5_vals = _daily_values.get(date)
        if era5_vals is None:
            return f"SKIP (no ERA5 for {date}/{tile}): {file_path.name}"

        # --- ADD THIS SPECIFIC HUMIDITY CALCULATION ---
        d2m_k = era5_vals.get('d2m')
        sp_pa = era5_vals.get('sp')

        if d2m_k is not None and sp_pa is not None and not np.isnan(d2m_k) and not np.isnan(sp_pa):
            # 1. Convert dewpoint from Kelvin to Celsius
            d2m_c = d2m_k - 273.15
            # 2. Convert surface pressure from Pascals to hPa
            sp_hpa = sp_pa / 100.0
            
            # 3. Tetens formula to find actual vapor pressure (e) in hPa
            e = 6.112 * np.exp((17.67 * d2m_c) / (d2m_c + 243.5))
            
            # 4. Calculate Specific Humidity (q) in kg/kg
            specific_humidity = (0.622 * e) / (sp_hpa - (0.378 * e))
            
            era5_vals['sh'] = specific_humidity
        else:
            era5_vals['sh'] = np.nan

        ny, nx = len(ds.coords['y']), len(ds.coords['x'])
        dims = ('y', 'x')

        added = 0
        for short_name, var_info in ERA5_VARIABLES.items():
            var_name = f'era5_{short_name}'
            value = era5_vals.get(short_name)
            if value is None:
                value = np.nan

            ds[var_name] = (dims, np.full((ny, nx), value, dtype=np.float32))
            ds[var_name].attrs['description'] = var_info['description']
            ds[var_name].attrs['units'] = var_info['units']
            ds[var_name].attrs['era5_date'] = date
            ds[var_name].attrs['era5_group'] = group_key
            ds[var_name].attrs['source'] = 'ERA5 reanalysis'
            ds[var_name].attrs['spatial_note'] = (
                'Spatially uniform — ERA5 grid (~31km) covers entire '
                'Sentinel-2 patch (~2.5km).'
            )
            added += 1

        temp_path = file_path.with_suffix('.nc.temp')
        ds.to_netcdf(temp_path)
        temp_path.replace(file_path)

        return f"OK: {file_path.name} ({group_key}, {added} vars)"

    except Exception as e:
        return f"ERROR: {file_path.name}: {e}"


def main():
    if not DAILY_VALUES_FILE.exists():
        print(f"ERROR: {DAILY_VALUES_FILE} not found. Run Step 2 first!")
        return

    with open(DAILY_VALUES_FILE) as f:
        daily_values = json.load(f)

    group_count = 0
    if GROUP_VALUES_FILE.exists():
        with open(GROUP_VALUES_FILE) as f:
            group_values = json.load(f)
        group_count = len(group_values)

    print(f"ERA5 data: {len(daily_values)} dates, {group_count} groups")
    
    nc_files = sorted(DATASET_ROOT.rglob("*.nc"))
    n_files = len(nc_files)
    print(f"\nFiles to process: {n_files}")
    print(f"Workers: {NUM_WORKERS}")

    t0 = time.time()
    results = []

    # Using imap_unordered with tqdm gives us a live progress bar!
    with Pool(
        processes=NUM_WORKERS,
        initializer=_init_worker,
        initargs=(str(GROUP_VALUES_FILE), str(DAILY_VALUES_FILE))
    ) as pool:
        
        # chunksize=10 prevents memory bloat while still being efficient
        iterator = pool.imap_unordered(add_era5_to_nc, nc_files, chunksize=10)
        
        for res in tqdm(iterator, total=n_files, desc="Processing .nc files", unit="file"):
            results.append(res)

    elapsed = time.time() - t0

    ok = sum(1 for r in results if r.startswith("OK"))
    skipped = sum(1 for r in results if r.startswith("SKIP"))
    errors = [r for r in results if r.startswith("ERROR")]

    print(f"\n{'='*60}")
    print(f"Done in {elapsed:.1f}s ({n_files/max(elapsed,0.1):.0f} files/sec)")
    print(f"  Success: {ok}")
    print(f"  Skipped: {skipped}")
    print(f"  Errors:  {len(errors)}")

    if errors:
        print(f"\nFirst 10 errors:")
        for e in errors[:10]:
            print(f"  {e}")

if __name__ == "__main__":
    main()