"""
=============================================================================
GEE export — SUMMER 2020, all four tiles  (produced Greenland_data_v2/2020/summer)
=============================================================================
Values set to match the run that produced the v2 set, verified against its data:
  year = 2020, window Jun 1 - Sep 1 (all three filterDate calls use {year})
  Drive folder '0410__greenland_2020'  -> the local TIFF folder name
  fileNamePrefix 'greenland_30m_indices_2020' (no season) -> the v2 patch names
  26 bands, 4 tiles                     -> the 4 TIFFs in 0410__greenland_2020/

The project is 'ee-research-ml'. The run itself used 'inspired-berm-496217-v3',
which no longer has permission for the stored credentials; the project does not
affect the exported pixels.

Band order — patch_gee_data_summer_2020.py indexes it positionally:
  0 R  1 G  2 B  3 NIR  4 SWIR1  5 SWIR2  6 AGEI  7 ANDSI  8 SNOW_MASK_FMASK
  9-23 ERA5 (t2m d2m skt tp sf r ssrd strd ssr str sp u10 v10 sd tcc)
  24 lon  25 lat

Run in Colab.
=============================================================================
"""

RUN_NAME = "0410"

import ee
ee.Authenticate(force=True)
ee.Initialize(project='ee-research-ml')

# AREA OF INTEREST
greenland = ee.Geometry.Rectangle([-56.0, 64.0, -51.0, 66.0])
# svalbard  = ee.Geometry.Rectangle([10.0, 74.0, 35.0, 81.0])

greenland_small = ee.Geometry.Rectangle([-53.28996, 65.51902, -52.32016, 65.79818])

proj3413 = ee.Projection('EPSG:3413')
half_distance_m = 10_000

def build_box(lon, lat):
    pt = ee.Geometry.Point([lon, lat]).transform(proj3413, 1)
    return pt.buffer(half_distance_m, 1).bounds(1, proj3413)

zone_greenland_water_20km = build_box(-52.61169, 65.78727)
zone_greenland_shadowy_hill_20km = build_box(-53.00378, 65.79305)
zone_greenland_snowy_mountain_20km = build_box(-53.34310, 65.96991)
zone_greenland_mixed_snow_ground_20km = build_box(-51.26034, 65.45001)
zone_greenland_bare_ground_20km = build_box(-51.36454, 65.59643)

# REGION
my_region      = greenland
my_region_name = "greenland"

year  = 2020
alpha = 0.5
no_data_val = -9999

# Landsat-8 L2 mask
def mask_l8_sr(img):
    qa = img.select('QA_PIXEL')
    cirrus = qa.bitwiseAnd(1 << 2).eq(0)
    cloud  = qa.bitwiseAnd(1 << 3).eq(0)
    shadow = qa.bitwiseAnd(1 << 4).eq(0)
    mask   = cirrus.And(cloud).And(shadow)

    # include SWIR2
    sr = img.select(['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6','SR_B7'])

    snow_fmask = qa.bitwiseAnd(1 << 5).neq(0).rename('SNOW_MASK_FMASK').toFloat()

    out = ee.Image.cat([sr, snow_fmask])
    return out.updateMask(mask).copyProperties(img, ['system:time_start'])

# Landsat composite
landsat_composite = (
    ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
      .filterDate(f'{year}-06-01', f'{year}-09-01')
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

# ERA5 (updated)
era5_collection = (
    ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY')
      .filterDate(f'{year}-06-01', f'{year}-09-01')
      .filterBounds(my_region)
)

# mean vars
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
      .filterDate(f'{year}-06-01', f'{year}-09-01')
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

# FINAL STACK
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
    description=f'{my_region_name}__30m_{year}',
    folder=f'{RUN_NAME}__{my_region_name}_{year}',
    fileNamePrefix=f'{my_region_name}_30m_indices_{year}',
    region=my_region,
    scale=30,
    crs='EPSG:3413',
    maxPixels=1e13,
    fileFormat='GeoTIFF',
    formatOptions={'noData': no_data_val}
)

task.start()