
README — Snow Cover Mapping with Google Earth Engine

 
Overview

These two scripts use Google Earth Engine (GEE) to produce snow-cover maps
over Arctic regions (Greenland / Svalbard) from Landsat-8 Surface Reflectance
imagery and ERA5 climate reanalysis data. Each script builds a multi-band
GeoTIFF stack and exports it to Google Drive.
 
 
Scripts

The second script was the evolution of first script both are included currently.

 
1. create_geotiff_data.py
   - Builds a summer (Jun–Sep) Landsat-8 median composite for a chosen region.
   - Computes three snow masks from the AGEI index:
       • Binary threshold mask  (AGEI > 1.8)
       • Continuous mask         (AGEI linearly scaled 1.6–2.2 → 0–1)
       • Sigmoid mask            (logistic curve centred at 1.8, steepness 8)
   - Also includes NDSI-based and Fmask-based snow masks.
   - Appends ERA5 climate bands (2-m temperature, snow depth, snowfall,
     total precipitation) and lon/lat.
   - Exports the full stack at 30 m in EPSG:3413.
 
2. create_geotiff_data_sigmoid_added.py
   - Extends the first script by fusing AGEI and NDSI into a single
     combined index (weighted 0.6 AGEI + 0.4 NDSI, both normalised 0–1).
   - Passes the combined index through a sigmoid to get a continuous
     snow probability (threshold 0.5, steepness 10).
   - Derives confidence (distance from 0.5) and three pseudo-label tiers:
       • HIGH  (probability > 0.8)
       • MED   (0.6 < probability <= 0.8)
       • LOW   (0.5 < probability <= 0.6)
   - Includes all the same original bands (NDSI, Fmask, ERA5, lon/lat).
   - Default region is a 20 km zone around a water site in Greenland;
     easily swapped to any other defined zone or bounding box.
 
 
Requirements
------------
- Python 3.8+
- earthengine-api  (pip install earthengine-api)
- A GEE-enabled Google Cloud project (set PROJECT_NAME in the script)
- Authenticated GEE session (ee.Authenticate() runs on first use)
 
 
Quick Start
-----------
1. Create and activate a virtual environment:
       python -m venv venv
       source venv/bin/activate        # Linux / macOS
       venv\Scripts\activate           # Windows

2. Install dependencies:
       pip install earthengine-api

3. Set your project name in the script:
       PROJECT_NAME = "your-gcp-project-id"

4. Run the script:
       python agei_sigmoid_mask_continuous.py
   or
       python agei_ndsi_sigmoid_pseudolabels.py

5. The export task is submitted to GEE. Monitor progress at:
       https://code.earthengine.google.com/tasks

6. When complete, the GeoTIFF appears in your Google Drive under the
   folder named in RUN_NAME (e.g. "agei_sigmoid_mask_continuous__greenland_2020").
 
 
Key Parameters
--------------
  year              Imagery year (default 2020)
  NDSI_threshold    Binary NDSI snow threshold (default 0.40)
  alpha             AGEI red/NIR weighting (default 0.5)
  agei_threshold    Binary AGEI snow threshold (default 1.8)
  no_data_val       NoData fill value (default -9999)
  my_region         GEE geometry for area of interest
  w1, w2            Fusion weights in script 2 (default 0.6 / 0.4)
 
 
Output Bands (script 1)
------------------------
  R, G, B                  Landsat reflectance
  NDSI                     Normalised Difference Snow Index
  SNOW_MASK                Binary NDSI mask
  SNOW_MASK_FMASK          Fmask snow/ice flag
  AGEI_CONT_MASK           Continuous AGEI mask (0–1)
  AGEI_SIGMOID_MASK        Sigmoid AGEI mask (0–1)
  AGEI                     Raw AGEI value
  AGEI_SNOW_MASK           Binary AGEI mask
  t2m_mean_K               ERA5 mean 2-m temperature (K)
  snow_depth_mean_m        ERA5 mean snow depth (m)
  snowfall_sum_mwe         ERA5 total snowfall (m w.e.)
  tp_sum_m                 ERA5 total precipitation (m)
  longitude, latitude      Pixel coordinates
 
Output Bands (script 2) — adds:
  NDSI_NORM                NDSI normalised 0–1
  AGEI_NORM                AGEI normalised 0–1
  AGEI_NDSI_COMBINED       Weighted fusion index
  SNOW_PROBABILITY         Sigmoid snow probability
  SNOW_CONFIDENCE          Distance-from-0.5 confidence
  PSEUDO_SNOW_HIGH/MED/LOW Tiered pseudo-labels