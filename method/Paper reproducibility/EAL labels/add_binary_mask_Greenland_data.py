"""
=============================================================================
Add Binary & Soft Masks (Landsat 8 Version)
=============================================================================
Calculates NDSI, ANDSI, AGEI, and SeeDiff labels.
Because Landsat 8 data from Earth Engine is already converted to reflectance, 
this script removes the 0.0001 multiplier and maps the new band layout.
=============================================================================
"""

import xarray as xr
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count
from scipy.ndimage import uniform_filter
import os
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

# CONFIGURATION
# CONFIGURATION
FOLDER_PATH = Path("patched_tiffs_2015_summer_r_128_s_64")

# Thresholds — empirically calibrated
ANDSI_THRESHOLD = 0.40
AGEI_THRESHOLD = 1.8
ALPHA = 0.5
W1 = 0.6  
W2 = 0.4  
SIGMOID_STEEPNESS = 10
SIGMOID_THRESHOLD = 0.5

# SeeDiff parameters 
SEEDIFF_SEED_THRESHOLD = 0.5
SEEDIFF_BG_THRESHOLD = 0.5
SEEDIFF_BETA = 0.3
SEEDIFF_EXPANSION_ITERS = 3
SEEDIFF_NEIGHBORHOOD_SIZE = 5

def _seediff_region_expand(seed_mask, similarity_map, threshold):
    if np.sum(seed_mask) == 0:
        return seed_mask.astype(np.float32), seed_mask.astype(np.float32)

    weighted = similarity_map * seed_mask
    seed_count = uniform_filter(seed_mask.astype(float), size=SEEDIFF_NEIGHBORHOOD_SIZE)
    seed_sum = uniform_filter(weighted, size=SEEDIFF_NEIGHBORHOOD_SIZE)

    with np.errstate(divide='ignore', invalid='ignore'):
        expanded = np.where(seed_count > 0, seed_sum / seed_count, 0)

    emax = np.nanmax(expanded)
    if emax > 0:
        expanded = expanded / emax

    new_seeds = (expanded >= threshold).astype(np.float32)
    return expanded.astype(np.float32), new_seeds

def _seediff_generate_soft_labels(andsi, agei, combined_index):
    coarse_mask = np.clip(combined_index, 0, 1).astype(np.float32)
    initial_seeds = (coarse_mask >= SEEDIFF_SEED_THRESHOLD).astype(np.float32)

    andsi_safe = np.nan_to_num(andsi, nan=0.0)
    agei_safe = np.nan_to_num(agei, nan=0.0)
    similarity_map = np.clip(
        (np.clip((andsi_safe - 0.2) / (0.8 - 0.2), 0, 1) * 0.5 +
         np.clip((agei_safe - 1.6) / (2.2 - 1.6), 0, 1) * 0.5),
        0, 1
    ).astype(np.float32)

    current_seeds = initial_seeds.copy()
    soft_mask = coarse_mask.copy()

    for _ in range(SEEDIFF_EXPANSION_ITERS):
        expanded_mask, new_seeds = _seediff_region_expand(
            current_seeds, similarity_map, SEEDIFF_SEED_THRESHOLD
        )
        soft_mask = np.maximum(soft_mask, expanded_mask)
        current_seeds = new_seeds

    inverted_mask = (1.0 - soft_mask).astype(np.float32)
    bg_seeds = (inverted_mask >= SEEDIFF_BG_THRESHOLD).astype(np.float32)
    bg_expanded, _ = _seediff_region_expand(
        bg_seeds, 1.0 - similarity_map, SEEDIFF_BG_THRESHOLD
    )
    refined_mask = (1.0 - bg_expanded) * soft_mask

    rmax = np.nanmax(refined_mask)
    if rmax > 0:
        refined_mask = refined_mask / rmax

    return np.clip(refined_mask, 0, 1).astype(np.float32)


def add_all_masks_to_nc(file_path):
    try:
        with xr.open_dataset(file_path) as ds:
            ds.load()

        if 'mask_combined_index' in ds.data_vars:
            return  # Skip if already masked

        band_data = ds['band_data'].values

        # =================================================================
        # NEW LANDSAT 8 BAND MAPPING (Reflectance is already 0 to 1)
        # =================================================================
        r     = band_data[0]   # Red
        g     = band_data[1]   # Green
        nir   = band_data[3]   # NIR
        swir  = band_data[4]   # SWIR1
        swir2 = band_data[5]   # SWIR2

        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            
            # NDSI
            ndsi = np.where((g + swir) > 0, (g - swir) / (g + swir), np.nan)

            # CSI
            csi = np.where(swir2 > 0, nir / swir2, np.nan)

            # ANDSI
            num_andsi = nir * (g - swir) - swir2 * (g + swir)
            den_andsi = nir * (g - swir) + swir2 * (g + swir)
            andsi = np.where(np.abs(den_andsi) > 0, num_andsi / den_andsi, np.nan)

            # AGEI
            agei = np.where(swir > 0, (r * ALPHA + nir * (1 - ALPHA)) / swir, np.nan)

            # Binary Masks
            snow_mask_andsi = (andsi > ANDSI_THRESHOLD).astype(np.float32)
            agei_snow_mask = (agei > AGEI_THRESHOLD).astype(np.float32)

            # Continuous Masks
            agei_cont = np.clip((np.nan_to_num(agei, nan=0.0) - 1.5) / (2.1 - 1.5), 0, 1).astype(np.float32)
            x_agei = (np.nan_to_num(agei, nan=0.0) - 1.8) * 8
            agei_sigmoid = (1 / (1 + np.exp(-x_agei))).astype(np.float32)

            # Fusion
            andsi_norm = np.clip((np.nan_to_num(andsi, nan=0.0) - 0.2) / (0.8 - 0.2), 0, 1)
            agei_norm = np.clip((np.nan_to_num(agei, nan=0.0) - 1.6) / (2.2 - 1.6), 0, 1)
            combined_index = (agei_norm * W1 + andsi_norm * W2).astype(np.float32)
            combined_binary = (combined_index >= 0.5).astype(np.float32)

            # Probabilities & Pseudo Labels
            x_combined = (combined_index - SIGMOID_THRESHOLD) * SIGMOID_STEEPNESS
            snow_probability = (1 / (1 + np.exp(-x_combined))).astype(np.float32)
            confidence = (np.abs(snow_probability - 0.5) * 2).astype(np.float32)

            pseudo_high = (snow_probability > 0.8).astype(np.float32)
            pseudo_mid  = ((snow_probability > 0.6) & (snow_probability <= 0.8)).astype(np.float32)
            pseudo_low  = ((snow_probability > 0.5) & (snow_probability <= 0.6)).astype(np.float32)

            # SeeDiff
            seediff_soft = _seediff_generate_soft_labels(andsi, agei, combined_index)
            seediff_binary = (seediff_soft >= SEEDIFF_BETA).astype(np.float32)

        # Save masks
        dims = ('y', 'x')
        masks = {
            'mask_snow_andsi':     (snow_mask_andsi,   f'ANDSI > {ANDSI_THRESHOLD} binary'),
            'mask_agei_binary':    (agei_snow_mask,    f'AGEI > {AGEI_THRESHOLD} binary'),
            'mask_agei_cont':      (agei_cont,         'AGEI linear [1.5,2.1]→[0,1]'),
            'mask_agei_sigmoid':   (agei_sigmoid,      'AGEI sigmoid @ 1.8'),
            'mask_combined_index': (combined_index,    f'AGEI*{W1}+ANDSI*{W2} fusion'),
            'mask_combined_binary':(combined_binary,   'Combined binary (>=0.5)'),
            'mask_snow_prob':      (snow_probability,  'Sigmoid on combined'),
            'mask_confidence':     (confidence,        '|prob-0.5|*2'),
            'mask_pseudo_high':    (pseudo_high,       'prob > 0.8'),
            'mask_pseudo_mid':     (pseudo_mid,        'prob 0.6-0.8'),
            'mask_pseudo_low':     (pseudo_low,        'prob 0.5-0.6'),
            'mask_seediff_soft':   (seediff_soft,      'SeeDiff soft'),
            'mask_seediff_binary': (seediff_binary,    f'SeeDiff binary (>={SEEDIFF_BETA})'),
        }

        for name, (data, desc) in masks.items():
            ds[name] = (dims, data)
            ds[name].attrs['description'] = desc
            ds[name].attrs['units'] = 'float32'

        temp_path = file_path.with_suffix('.nc.temp')
        ds.to_netcdf(temp_path)
        temp_path.replace(file_path)
        print(f"Success: {file_path.name}")

    except Exception as e:
        print(f"Error processing {file_path.name}: {e}")

def process_directory(base_folder):
    nc_files = list(base_folder.rglob("*.nc"))
    if not nc_files:
        print(f"No .nc files found in {base_folder.absolute()}")
        return
    print(f"Found {len(nc_files)} files across {cpu_count()} cores.")
    print("Starting masking...")
    with Pool(processes=cpu_count(), maxtasksperchild=50) as pool:
        pool.map(add_all_masks_to_nc, nc_files)
    print("All done!")

if __name__ == "__main__":
    process_directory(FOLDER_PATH)