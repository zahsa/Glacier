"""
=============================================================================
GEE export — WINTER 2020, all four tiles
=============================================================================
Derived from "GEE export script that generated the GeoTIFFs.py" (summer 2015).

Changes from that script, all deliberate:
  1. project      -> 'ee-research-ml'  (inspired-berm-496217-v3 lacks permission)
  2. year         -> 2020
  3. THREE filterDate calls -> winter window (Landsat, ERA5-Land, ERA5 atmos).
     Missing the ERA5 ones is exactly how the 2015 folder ended up with August
     imagery carrying March weather. All three must match.
  4. fileNamePrefix now carries the SEASON. The old prefix was
     'greenland_30m_indices_{year}' for BOTH seasons, so the summer and winter
     exports wrote identical filenames and collided on Drive. That is why
     winter 2020 only ever had 2 of its 4 tiles.

Band order is UNCHANGED and must stay that way — patch_gee_data.py indexes it
positionally (bands 0-5 optical, 24 lon, 25 lat):

  0 R  1 G  2 B  3 NIR  4 SWIR1  5 SWIR2  6 AGEI  7 ANDSI  8 SNOW_MASK_FMASK
  9-23 ERA5 (t2m d2m skt tp sf r ssrd strd ssr str sp u10 v10 sd tcc)
  24 lon  25 lat

Run this in Colab. The local geemap/geedim route was abandoned after repeated
HTTP 429s.
=============================================================================
"""

RUN_NAME = "0410"

import ee
ee.Authenticate(force=True)
ee.Initialize(project='ee-research-ml')

# AREA OF INTEREST
greenland = ee.Geometry.Rectangle([-56.0, 64.0, -51.0, 66.0])

my_region      = greenland
my_region_name = "greenland"

year   = 2020
season = "winter"

# Winter window. Documented here so it is never unrecoverable again:
# the original winter 2020 export was edited in place and its window was lost.
START = f'{year}-02-15'
END   = f'{year}-04-15'

alpha = 0.5
no_data_val = -9999


# ---------------------------------------------------------------------------
# SANITY CHECK — run this BEFORE starting the export.
# Winter should come back around 250-258 K. Summer is 276-282 K.
# If this prints a summer temperature, the window is wrong; fix it before
# burning a multi-hour export.
# ---------------------------------------------------------------------------
_check = (
    ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY')
      .filterDate(START, END)
      .filterBounds(my_region)
      .select('temperature_2m')
      .mean()
)
print("window:", START, "->", END)
print("mean 2m temperature over AOI (K):",
      _check.reduceRegion(ee.Reducer.mean(), my_region, 5000).getInfo())


# Landsat-8 L2 mask
def mask_l8_sr(img):
    qa = img.select('QA_PIXEL')
    cirrus = qa.bitwiseAnd(1 << 2).eq(0)
    cloud  = qa.bitwiseAnd(1 << 3).eq(0)
    shadow = qa.bitwiseAnd(1 << 4).eq(0)
    mask   = cirrus.And(cloud).And(shadow)

    sr = img.select(['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6','SR_B7'])

    snow_fmask = qa.bitwiseAnd(1 << 5).neq(0).rename('SNOW_MASK_FMASK').toFloat()

    out = ee.Image.cat([sr, snow_fmask])
    return out.updateMask(mask).copyProperties(img, ['system:time_start'])

# Landsat composite
landsat_composite = (
    ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
      .filterDate(START, END)
      .filterBounds(my_region)
      .map(mask_l8_sr)
      .median()
      .clip(my_region)
)

# Reflectance conversion
sr_scale  = 0.0000275
sr_offset = -0.2

blue_ref  = landsat_composite.select('SR_B2').multiply(sr_scale).add(sr_offset)
green_ref = landsat_composite.select('SR_B3').multiply(sr_scale).add(sr_offset)
red_ref   = landsat_composite.select('SR_B4').multiply(sr_scale).add(sr_offset)
nir_ref   = landsat_composite.select('SR_B5').multiply(sr_scale).add(sr_offset)
swir1_ref = landsat_composite.select('SR_B6').multiply(sr_scale).add(sr_offset)
swir2_ref = landsat_composite.select('SR_B7').multiply(sr_scale).add(sr_offset)

rgb = ee.Image.cat([red_ref, green_ref, blue_ref]).rename(['R','G','B'])

# AGEI (raw SR)
red_sr   = landsat_composite.select('SR_B4')
nir_sr   = landsat_composite.select('SR_B5')
swir1_sr = landsat_composite.select('SR_B6')

agei = (
    red_sr.multiply(alpha)
    .add(nir_sr.multiply(1 - alpha))
    .divide(swir1_sr)
).rename('AGEI')

# ANDSI
andsi = (
    green_ref.subtract(
        swir1_ref.add(nir_ref).divide(2)
    ).divide(
        green_ref.add(
            swir1_ref.add(nir_ref).divide(2)
        )
    )
).rename('ANDSI')

# Fmask snow
snow_mask_fmask = landsat_composite.select('SNOW_MASK_FMASK')

# ERA5 (mean vars)
era5_collection = (
    ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY')
      .filterDate(START, END)
      .filterBounds(my_region)
)

era5_t2m  = era5_collection.select('temperature_2m').mean().rename('era5_t2m')
era5_d2m  = era5_collection.select('dewpoint_temperature_2m').mean().rename('era5_d2m')
era5_skt  = era5_collection.select('skin_temperature').mean().rename('era5_skt')
era5_sp   = era5_collection.select('surface_pressure').mean().rename('era5_sp')
era5_u10  = era5_collection.select('u_component_of_wind_10m').mean().rename('era5_u10')
era5_v10  = era5_collection.select('v_component_of_wind_10m').mean().rename('era5_v10')
era5_sd   = era5_collection.select('snow_depth').mean().rename('era5_sd')

# ERA5 (full) for cloud cover only
era5_atmos = (
    ee.ImageCollection('ECMWF/ERA5/HOURLY')
      .filterDate(START, END)
      .filterBounds(my_region)
)

era5_tcc = era5_atmos.select('total_cloud_cover').mean().rename('era5_tcc')

# relative humidity
era5_r = (
    ee.Image().expression(
        '100 * exp((17.625 * (td-273.15)) / (243.04 + (td-273.15))) / exp((17.625 * (t-273.15)) / (243.04 + (t-273.15)))',
        {
            'td': era5_d2m,
            't': era5_t2m
        }
    )
).rename('era5_r')

# sum vars
era5_tp   = era5_collection.select('total_precipitation').sum().rename('era5_tp')
era5_sf   = era5_collection.select('snowfall').sum().rename('era5_sf')
era5_ssrd = era5_collection.select('surface_solar_radiation_downwards').sum().rename('era5_ssrd')
era5_strd = era5_collection.select('surface_thermal_radiation_downwards').sum().rename('era5_strd')
era5_ssr  = era5_collection.select('surface_net_solar_radiation').sum().rename('era5_ssr')
era5_str  = era5_collection.select('surface_net_thermal_radiation').sum().rename('era5_str')

era_stack = ee.Image.cat([
    era5_t2m, era5_d2m, era5_skt,
    era5_tp, era5_sf, era5_r,
    era5_ssrd, era5_strd, era5_ssr, era5_str,
    era5_sp, era5_u10, era5_v10,
    era5_sd, era5_tcc
])

lonlat = ee.Image.pixelLonLat()

# FINAL STACK — order must not change
stack = (
    ee.Image.cat([
        rgb,
        nir_ref,
        swir1_ref,
        swir2_ref,
        agei,
        andsi,
        snow_mask_fmask,
        era_stack,
        lonlat
    ])
    .toFloat()
    .clip(my_region)
)

stack_nodata = stack.unmask(no_data_val)

task = ee.batch.Export.image.toDrive(
    image=stack_nodata,
    description=f'{my_region_name}__30m_{year}_{season}',
    folder=f'{RUN_NAME}__{my_region_name}_{season}_{year}',
    fileNamePrefix=f'{my_region_name}_30m_indices_{year}_{season}',
    region=my_region,
    scale=30,
    crs='EPSG:3413',
    maxPixels=1e13,
    fileFormat='GeoTIFF',
    formatOptions={'noData': no_data_val}
)

task.start()
print("started:", task.id)
print("expect FOUR .tif tiles in Drive folder:",
      f"{RUN_NAME}__{my_region_name}_{season}_{year}")
print("check all four arrived before patching — 2 of 4 is what broke this set originally")
