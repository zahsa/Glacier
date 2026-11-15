RUN_NAME = "agei_ndsi_sigmoid_pseudolabels"

import ee
ee.Authenticate()
ee.Initialize(project='earthinfo-489900')

# ----------------------------
# AREA OF INTEREST
# ----------------------------

greenland = ee.Geometry.Rectangle([-56.0, 64.0, -51.0, 66.0])
svalbard  = ee.Geometry.Rectangle([10.0, 74.0, 35.0, 81.0])

greenland_small = ee.Geometry.Rectangle([-53.28996, 65.51902, -52.32016, 65.79818])

proj3413 = ee.Projection('EPSG:3413')
half_distance_m = 10000


def build_box(lon, lat):
    pt = ee.Geometry.Point([lon, lat]).transform(proj3413, 1)
    return pt.buffer(half_distance_m, 1).bounds(1, proj3413)


zone_greenland_water_20km = build_box(-52.61169, 65.78727)
zone_greenland_shadowy_hill_20km = build_box(-53.00378, 65.79305)
zone_greenland_snowy_mountain_20km = build_box(-53.34310, 65.96991)
zone_greenland_mixed_snow_ground_20km = build_box(-51.26034, 65.45001)
zone_greenland_bare_ground_20km = build_box(-51.36454, 65.59643)

# ----------------------------
# REGION SETTINGS
# ----------------------------

my_region      = zone_greenland_water_20km
my_region_name = "zone_greenland_water_20km"

year           = 2020
NDSI_threshold = 0.40
alpha          = 0.5
agei_threshold = 1.8 # number in paper was 2.0, but 1.8 seems better here after testing in greenland

no_data_val = -9999


# ----------------------------
# LANDSAT MASK FUNCTION
# ----------------------------

def mask_l8_sr(img):

    qa = img.select('QA_PIXEL')

    cirrus = qa.bitwiseAnd(1 << 2).eq(0)
    cloud  = qa.bitwiseAnd(1 << 3).eq(0)
    shadow = qa.bitwiseAnd(1 << 4).eq(0)

    mask = cirrus.And(cloud).And(shadow)

    sr = img.select(['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6'])

    snow_fmask = qa.bitwiseAnd(1 << 5).neq(0)\
        .rename('SNOW_MASK_FMASK').toFloat()

    out = ee.Image.cat([sr, snow_fmask])

    return out.updateMask(mask)\
        .copyProperties(img, ['system:time_start'])


# ----------------------------
# LANDSAT COMPOSITE
# ----------------------------

landsat_composite = (
    ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .filterDate(f'{year}-06-01', f'{year}-09-01')
    .filterBounds(my_region)
    .map(mask_l8_sr)
    .median()
    .clip(my_region)
)


# ----------------------------
# REFLECTANCE FOR RGB + NDSI
# ----------------------------

sr_scale  = 0.0000275
sr_offset = -0.2

red_ref   = landsat_composite.select('SR_B4').multiply(sr_scale).add(sr_offset)
green_ref = landsat_composite.select('SR_B3').multiply(sr_scale).add(sr_offset)
blue_ref  = landsat_composite.select('SR_B2').multiply(sr_scale).add(sr_offset)

rgb = ee.Image.cat([red_ref, green_ref, blue_ref]).rename(['R','G','B'])


# ----------------------------
# NDSI
# ----------------------------

swir_ndsi  = landsat_composite.select('SR_B6').multiply(sr_scale).add(sr_offset)

ndsi = green_ref.subtract(swir_ndsi)\
    .divide(green_ref.add(swir_ndsi))\
    .rename('NDSI')

snow_mask_ndsi = ndsi.gt(NDSI_threshold).rename('SNOW_MASK')


# ----------------------------
# AGEI
# ----------------------------

red_sr  = landsat_composite.select('SR_B4')
nir_sr  = landsat_composite.select('SR_B5')
swir_sr = landsat_composite.select('SR_B6')

agei = (
    red_sr.multiply(alpha)
    .add(nir_sr.multiply(1-alpha))
    .divide(swir_sr)
).rename('AGEI')

agei_snow_mask = agei.gt(agei_threshold).rename('AGEI_SNOW_MASK')

agei_cont_snow_mask = agei.unitScale(1.6, 2.2)\
    .clamp(0,1)\
    .rename('AGEI_CONT_MASK')

x = agei.subtract(1.8).multiply(8)

agei_sigmoid_mask = ee.Image(1).divide(
    ee.Image(1).add(x.multiply(-1).exp())
).rename('AGEI_SIGMOID_MASK')


# ----------------------------
# AGEI + NDSI FUSION
# ----------------------------

ndsi_norm = ndsi.unitScale(0.2,0.8)\
    .clamp(0,1)\
    .rename('NDSI_NORM')

agei_norm = agei.unitScale(1.6,2.2)\
    .clamp(0,1)\
    .rename('AGEI_NORM')


# weights for experiment
# w1 + w2 = 1 always

w1 = 0.6
w2 = 0.4

combined_index = (
    agei_norm.multiply(w1)
    .add(ndsi_norm.multiply(w2))
).rename('AGEI_NDSI_COMBINED')


# ----------------------------
# SIGMOID PROBABILITY
# ----------------------------

# #new code
# x = agei.subtract(1.8).multiply(8)
# agei_sigmoid_mask = ee.Image(1).divide(ee.Image(1).add(x.multiply(-1).exp())).rename('AGEI_SIGMOID_MASK')
# #new code end

threshold = 0.5
steepness = 10

x = combined_index.subtract(threshold).multiply(steepness)

snow_probability = ee.Image(1).divide(
    ee.Image(1).add(x.multiply(-1).exp())
).rename('SNOW_PROBABILITY')


# ----------------------------
# CONFIDENCE
# ----------------------------

confidence = snow_probability.subtract(0.5)\
    .abs()\
    .multiply(2)\
    .rename('SNOW_CONFIDENCE')


# ----------------------------
# PSEUDO LABELS
# ----------------------------

pseudo_snow_high = snow_probability.gt(0.8)\
    .rename('PSEUDO_SNOW_HIGH')

pseudo_snow_mid = snow_probability.gt(0.6)\
    .And(snow_probability.lte(0.8))\
    .rename('PSEUDO_SNOW_MED')

pseudo_snow_low = snow_probability.gt(0.5)\
    .And(snow_probability.lte(0.6))\
    .rename('PSEUDO_SNOW_LOW')


# ----------------------------
# FMASK SNOW
# ----------------------------

snow_mask_fmask = landsat_composite.select('SNOW_MASK_FMASK')


# ----------------------------
# ERA5 CLIMATE DATA
# ----------------------------

era5_collection = (
    ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY')
    .filterDate(f'{year}-06-01', f'{year}-09-01')
    .filterBounds(my_region)
)

t2m = era5_collection.select('temperature_2m').mean().rename('t2m_mean_K')
sdepth = era5_collection.select('snow_depth').mean().rename('snow_depth_mean_m')
snowf = era5_collection.select('snowfall').sum().rename('snowfall_sum_mwe')
tp = era5_collection.select('total_precipitation').sum().rename('tp_sum_m')

lonlat = ee.Image.pixelLonLat()

era_stack = ee.Image.cat([t2m,sdepth,snowf,tp])


# ----------------------------
# FINAL STACK
# ----------------------------

stack = (
    ee.Image.cat([
        rgb,
        ndsi,
        ndsi_norm,
        agei,
        agei_norm,
        combined_index,
        snow_probability,
        confidence,
        pseudo_snow_high,
        pseudo_snow_mid,
        pseudo_snow_low,
        snow_mask_ndsi,
        snow_mask_fmask,
        agei_cont_snow_mask,
        agei_sigmoid_mask,
        agei_snow_mask,
        era_stack,
        lonlat
    ])
    .toFloat()
    .clip(my_region)
)


stack_nodata = stack.unmask(no_data_val)


# ----------------------------
# EXPORT
# ----------------------------

task = ee.batch.Export.image.toDrive(

    image=stack_nodata,

    description=f'{my_region_name}__30m_{year}',

    folder=f'{RUN_NAME}__{my_region_name}_{year}',

    fileNamePrefix=f'{my_region_name}_fusion_{year}',

    region=my_region,

    scale=30,

    crs='EPSG:3413',

    maxPixels=1e13,

    fileFormat='GeoTIFF',

    formatOptions={'noData': no_data_val}
)

task.start()