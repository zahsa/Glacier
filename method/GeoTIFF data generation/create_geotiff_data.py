import ee


RUN_NAME = "agei_sigmoid_mask_continuous" # this will be the name of the folder once its saved into google drive
PROJECT_NAME = "earthinfo-489900" # 


ee.Authenticate()
ee.Initialize(project=PROJECT_NAME)

# AREA OF INTEREST
greenland = ee.Geometry.Rectangle([-56.0, 64.0, -51.0, 66.0])
svalbard  = ee.Geometry.Rectangle([10.0, 74.0, 35.0, 81.0])

greenland_small = ee.Geometry.Rectangle([-53.28996, 65.51902, -52.32016, 65.79818])

proj3413 = ee.Projection('EPSG:3413')
half_distance_m = 10_000

#builds 20km x 20km box around lon, lat (used for creating sampling zones)
def build_box(lon, lat):
    pt = ee.Geometry.Point([lon, lat]).transform(proj3413, 1)
    return pt.buffer(half_distance_m, 1).bounds(1, proj3413)


zone_greenland_water_20km = build_box(-52.61169, 65.78727)
zone_greenland_shadowy_hill_20km = build_box(-53.00378, 65.79305)
zone_greenland_snowy_mountain_20km = build_box(-53.34310, 65.96991)
zone_greenland_mixed_snow_ground_20km = build_box(-51.26034, 65.45001)
zone_greenland_bare_ground_20km = build_box(-51.36454, 65.59643)

# Options: choose region to work on
my_region      = greenland
my_region_name = "greenland"


year           = 2020
NDSI_threshold = 0.40
alpha          = 0.5  # AGEI alpha
no_data_val  = -9999
agei_threshold = 1.8 # number in paper was 2.0, but 1.8 seems better here after testing in greenland


# Landsat-8 L2 mask //garbabe filter
def mask_l8_sr(img):
    qa = img.select('QA_PIXEL')
    cirrus = qa.bitwiseAnd(1 << 2).eq(0)
    cloud  = qa.bitwiseAnd(1 << 3).eq(0)
    shadow = qa.bitwiseAnd(1 << 4).eq(0)
    mask   = cirrus.And(cloud).And(shadow)

    # keep SR_B as delivered (int16 "SR" values)
    sr = img.select(['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6'])

    # Fmask snow/ice bit (bit 5 in QA_PIXEL)
    snow_fmask = qa.bitwiseAnd(1 << 5).neq(0).rename('SNOW_MASK_FMASK').toFloat()  # 0/1

    out = ee.Image.cat([sr, snow_fmask])
    return out.updateMask(mask).copyProperties(img, ['system:time_start'])

# Landsat composite (summer 2015)
landsat_composite = (
    ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
      .filterDate(f'{year}-06-01', f'{year}-09-01')
      .filterBounds(my_region)
      .map(mask_l8_sr)
      .median()
      .clip(my_region)
)

# Reflectance version (for NDSI / RGB)
sr_scale  = 0.0000275
sr_offset = -0.2

red_ref   = landsat_composite.select('SR_B4').multiply(sr_scale).add(sr_offset)
green_ref = landsat_composite.select('SR_B3').multiply(sr_scale).add(sr_offset)
blue_ref  = landsat_composite.select('SR_B2').multiply(sr_scale).add(sr_offset)

rgb = ee.Image.cat([red_ref, green_ref, blue_ref]).rename(['R','G','B'])

# NDSI on reflectance
green_ndsi = green_ref
swir_ndsi  = landsat_composite.select('SR_B6').multiply(sr_scale).add(sr_offset)
ndsi       = green_ndsi.subtract(swir_ndsi).divide(green_ndsi.add(swir_ndsi)).rename('NDSI')

snow_mask_ndsi = ndsi.gt(NDSI_threshold).rename('SNOW_MASK')

# AGEI on unscaled SR values
red_sr  = landsat_composite.select('SR_B4')
nir_sr  = landsat_composite.select('SR_B5')
swir_sr = landsat_composite.select('SR_B6')

agei = (red_sr.multiply(alpha)
        .add(nir_sr.multiply(1 - alpha))
        .divide(swir_sr)
        ).rename('AGEI')


#Continuous Scaling of AGEI instead of below
agei_snow_mask = agei.gt(agei_threshold).rename('AGEI_SNOW_MASK')


#new feature: continuous snow mask based on AGEI values, scaled to be between 0 and 1 (instead of binary)
agei_cont_snow_mask = agei.unitScale(1.6, 2.2).clamp(0, 1).rename('AGEI_CONT_MASK')
#end new feature


#new feature: sigmoid snow mask based on AGEI values
x = agei.subtract(1.8).multiply(8)
agei_sigmoid_mask = ee.Image(1).divide(ee.Image(1).add(x.multiply(-1).exp())).rename('AGEI_SIGMOID_MASK')
#end new feature


# Fmask snow
snow_mask_fmask = landsat_composite.select('SNOW_MASK_FMASK')

# ERA5
era5_collection = (
    ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY')
      .filterDate(f'{year}-06-01', f'{year}-09-01')
      .filterBounds(my_region)
)

t2m    = era5_collection.select('temperature_2m').mean().rename('t2m_mean_K')
sdepth = era5_collection.select('snow_depth').mean().rename('snow_depth_mean_m')
snowf  = era5_collection.select('snowfall').sum().rename('snowfall_sum_mwe')
tp     = era5_collection.select('total_precipitation').sum().rename('tp_sum_m')

lonlat    = ee.Image.pixelLonLat()
era_stack = ee.Image.cat([t2m, sdepth, snowf, tp])

stack = (
    ee.Image.cat([
        rgb,
        ndsi,
        snow_mask_ndsi,
        snow_mask_fmask,
        agei_cont_snow_mask,
        agei_sigmoid_mask,
        agei,
        agei_snow_mask,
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
    fileNamePrefix=f'{my_region_name}_30m_threshold_{agei_threshold}_{year}',
    region=my_region,
    scale=30,
    crs='EPSG:3413',
    maxPixels=1e13,
    fileFormat='GeoTIFF',
    formatOptions={'noData': no_data_val}
)

task.start()