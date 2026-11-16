"""
=============================================================================
STEP 1: Linear Dataset Scan for ERA5 Integration (BULLETPROOF VERSION)
=============================================================================
Scans all .nc files using a single process to bypass Windows IPC deadlocks.
Outputs a manifest JSON for the download script.
=============================================================================
"""

import os
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import xarray as xr
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import json
import re
import time

# =============================================================================
# CONFIGURATION
# =============================================================================
DATASET_ROOT = Path(r"inv_r_128_s_64")
OUTPUT_JSON = Path("era5_download_manifest_2015.json")


def parse_date_from_fn(fn_attr):
    match = re.match(r'(\d{4})(\d{2})(\d{2})T', str(fn_attr))
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return None

def parse_tile_from_fn(fn_attr):
    match = re.search(r'(T\d{2}[A-Z]{3})', str(fn_attr))
    if match:
        return match.group(1)
    return None

def extract_epsg(ds):
    for var_name in ['mapping', 'spatial_ref']:
        if var_name in ds.variables or var_name in ds.coords:
            var = ds[var_name]
            for attr in ['spatial_ref', 'crs_wkt']:
                if attr in var.attrs:
                    match = re.search(r'AUTHORITY\["EPSG","(\d+)"\]\]$', str(var.attrs[attr]))
                    if match:
                        return int(match.group(1))
    return None

def scan_single_file(file_path):
    """Extract metadata from a single .nc file."""
    try:
        # decode_times=False stops xarray from doing heavy math on timestamps
        with xr.open_dataset(file_path, decode_times=False) as ds:
            fn = ds.attrs.get('fn', '')
            date = parse_date_from_fn(fn)
            tile = parse_tile_from_fn(fn)
            epsg = extract_epsg(ds)

            if not date:
                folder_match = re.search(r'(\d{8})', str(file_path))
                if folder_match:
                    d = folder_match.group(1)
                    date = f"{d[:4]}-{d[4:6]}-{d[6:8]}"

            # Only grab the first and last coordinate values to save memory
            x_min, x_max = float(ds.coords['x'][0]), float(ds.coords['x'][-1])
            y_min, y_max = float(ds.coords['y'][-1]), float(ds.coords['y'][0])

        if not date:
            return None

        return {
            'file': str(file_path),
            'date': date,
            'tile': tile,
            'epsg': epsg,
            'x_min': min(x_min, x_max),
            'x_max': max(x_min, x_max),
            'y_min': min(y_min, y_max),
            'y_max': max(y_min, y_max),
        }

    except Exception as e:
        return {'file': str(file_path), 'error': str(e)}

def utm_to_latlon(x, y, epsg_code):
    try:
        from pyproj import Transformer
        transformer = Transformer.from_crs(f"EPSG:{epsg_code}", "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(x, y)
        return round(float(lat), 4), round(float(lon), 4)
    except ImportError:
        return None, None

def main():
    print(f"Scanning: {DATASET_ROOT}")
    
    t0 = time.time()
    nc_files = sorted(DATASET_ROOT.rglob("*.nc"))
    n_files = len(nc_files)
    print(f"Found {n_files} .nc files ({time.time()-t0:.1f}s to enumerate)")

    if not nc_files:
        print("No files found! Check DATASET_ROOT path.")
        return

    print("Scanning metadata (Linear processing)...")

    t0 = time.time()
    results = []
    
    # Linear loop: 100% immune to multiprocessing deadlocks
    for file_path in tqdm(nc_files, desc="Scanning metadata", unit="file"):
        results.append(scan_single_file(file_path))

    scan_time = time.time() - t0
    print(f"\nScan complete: {scan_time:.1f}s ({n_files/max(scan_time, 0.1):.0f} files/sec)")

    # Aggregate results into groups
    groups = defaultdict(lambda: {
        'files': [],
        'x_min': float('inf'), 'x_max': float('-inf'),
        'y_min': float('inf'), 'y_max': float('-inf'),
        'epsg': None, 'date': None, 'tile': None,
    })
    errors = []

    for r in results:
        if r is None: continue
        if 'error' in r:
            errors.append(r)
            continue

        key = f"{r['date']}_{r['tile'] or 'unknown'}"
        g = groups[key]
        g['files'].append(r['file'])
        g['x_min'] = min(g['x_min'], r['x_min'])
        g['x_max'] = max(g['x_max'], r['x_max'])
        g['y_min'] = min(g['y_min'], r['y_min'])
        g['y_max'] = max(g['y_max'], r['y_max'])
        g['epsg'] = r['epsg']
        g['date'] = r['date']
        g['tile'] = r['tile']

    for key, info in groups.items():
        if info['epsg']:
            cx = (info['x_min'] + info['x_max']) / 2
            cy = (info['y_min'] + info['y_max']) / 2
            lat, lon = utm_to_latlon(cx, cy, info['epsg'])
            info['lat'] = lat
            info['lon'] = lon

    print(f"\n{'='*60}\nSCAN RESULTS\n{'='*60}")
    print(f"Total files scanned: {n_files}")
    print(f"Successfully parsed: {sum(len(g['files']) for g in groups.values())}")
    print(f"Errors: {len(errors)}")
    print(f"Unique date/tile groups: {len(groups)}")

    manifest = {'dataset_root': str(DATASET_ROOT), 'total_files': n_files, 'groups': {}}

    for key in sorted(groups.keys()):
        info = groups[key]
        try:
            rel_files = [str(Path(f).relative_to(DATASET_ROOT)) for f in info['files']]
        except ValueError:
            rel_files = info['files']

        manifest['groups'][key] = {
            'date': info['date'], 'tile': info['tile'], 'lat': info.get('lat'), 
            'lon': info.get('lon'), 'epsg': info.get('epsg'), 'n_files': len(info['files']), 
            'files': rel_files,
        }

    with open(OUTPUT_JSON, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved: {OUTPUT_JSON}")

if __name__ == "__main__":
    main()