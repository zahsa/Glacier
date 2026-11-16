# =============================================================================
# Colab — Landsat-8 GeoTIFF export, Greenland, SUMMER 2015
# =============================================================================
# Derived from "GEE export script that generated the GeoTIFFs.py".
# The Landsat logic (region, cloud mask, median composite, reflectance scaling,
# AGEI, ANDSI) is unchanged. Four deliberate differences, all marked # CHANGED
#
#   BAND ORDER OF THE EXPORTED TIFF  (11 bands, ERA5 removed)
#     0 R        3 nir      6 agei          9  lon
#     1 G        4 swir1    7 andsi        10  lat
#     2 B        5 swir2    8 snow_fmask
#
#   >>> lon/lat are at 9/10, NOT 24/25 as in the 26-band exports. <<<
#   >>> patch_gee_data.py must be updated to match (see companion file).   <<<
# =============================================================================

import ee
ee.Authenticate()                                    # CHANGED: no force=True
ee.Initialize(project='ee-research-ml')

RUN_NAME       = "0410"
my_region      = ee.Geometry.Rectangle([-56.0, 64.0, -51.0, 66.0])
my_region_name = "greenland"
year           = 2015
alpha          = 0.5
no_data_val    = -9999

# SUMMER. The 2-tile summer export previously on disk covered only 37% of the
# region (it was missing the 6656x6656 main block), so this replaces it. Dates
# are exactly the original summer window.
SEASONS = {
    "summer": (f'{year}-06-01', f'{year}-09-01'),
}

def mask_l8_sr(img):
    qa     = img.select('QA_PIXEL')
    cirrus = qa.bitwiseAnd(1 << 2).eq(0)
    cloud  = qa.bitwiseAnd(1 << 3).eq(0)
    shadow = qa.bitwiseAnd(1 << 4).eq(0)
    sr     = img.select(['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6','SR_B7'])
    snow   = qa.bitwiseAnd(1 << 5).neq(0).rename('SNOW_MASK_FMASK').toFloat()
    return (ee.Image.cat([sr, snow])
              .updateMask(cirrus.And(cloud).And(shadow))
              .copyProperties(img, ['system:time_start']))

def build_stack(START, END):
    comp = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
              .filterDate(START, END).filterBounds(my_region)
              .map(mask_l8_sr).median().clip(my_region))

    sr_scale, sr_offset = 0.0000275, -0.2
    ref = lambda b: comp.select(b).multiply(sr_scale).add(sr_offset)
    blue_ref, green_ref, red_ref = ref('SR_B2'), ref('SR_B3'), ref('SR_B4')
    nir_ref, swir1_ref, swir2_ref = ref('SR_B5'), ref('SR_B6'), ref('SR_B7')
    rgb = ee.Image.cat([red_ref, green_ref, blue_ref]).rename(['R','G','B'])

    # AGEI on RAW SR values (not reflectance) — exactly as in your original
    agei = (comp.select('SR_B4').multiply(alpha)
            .add(comp.select('SR_B5').multiply(1 - alpha))
            .divide(comp.select('SR_B6'))).rename('AGEI')

    andsi = (green_ref.subtract(swir1_ref.add(nir_ref).divide(2))
             .divide(green_ref.add(swir1_ref.add(nir_ref).divide(2)))).rename('ANDSI')

    # CHANGED: era_stack removed. 15 ERA5 bands were exported then discarded by
    # patch_gee_data.py, and their hourly temporal reductions were the heaviest
    # part of the graph. AGEI/ANDSI/fmask are kept: they cost almost nothing,
    # and snow_fmask cannot be recomputed later from bands 0-5.
    stack = ee.Image.cat([
        rgb, nir_ref, swir1_ref, swir2_ref,
        agei, andsi, comp.select('SNOW_MASK_FMASK'),
        ee.Image.pixelLonLat(),
    ]).toFloat().clip(my_region)
    return stack.unmask(no_data_val)

# ---------------------------------------------------------------- pre-flight
print("=== scene counts feeding each composite ===")
for season, (START, END) in SEASONS.items():
    n = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
           .filterDate(START, END).filterBounds(my_region)).size().getInfo()
    print(f"  {season}: {START} -> {END}   {n} Landsat-8 scenes")
    if n == 0:
        raise SystemExit(f"No scenes for {season} — widen the window before exporting.")

print("\n=== band order of the export ===")
print(" ", build_stack(*next(iter(SEASONS.values()))).bandNames().getInfo())

# ------------------------------------------------------------------- export
tasks = {}
for season, (START, END) in SEASONS.items():
    t = ee.batch.Export.image.toDrive(
        image          = build_stack(START, END),
        description    = f'{my_region_name}__30m_{year}_{season}_slim',
        # CHANGED: season in BOTH folder and file prefix, so the two seasons can
        # never again produce identically-named TIFFs (that is how the existing
        # winter_2015 folder ended up holding the summer file).
        folder         = f'{RUN_NAME}__{my_region_name}_{season}_{year}',
        fileNamePrefix = f'{my_region_name}_30m_indices_{year}_{season}',
        region         = my_region,
        scale          = 30,
        crs            = 'EPSG:3413',
        maxPixels      = 1e13,
        fileFormat     = 'GeoTIFF',
        formatOptions  = {'noData': no_data_val},
    )
    t.start(); tasks[season] = t
    print(f"\nstarted {season}: task id {t.id}")

# ------------------------------------------------------- monitor (re-run me)
for season, t in tasks.items():
    s = t.status()
    print(season, s['state'], s.get('description',''))
