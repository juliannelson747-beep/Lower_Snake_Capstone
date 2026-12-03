"""
Shared settings for the Lower Snake NDTI pipeline. Edit paths, dates and thresholds HERE only.

Run order (ArcGIS Pro Python), each script accepts optional area names, e.g.
    python prep_areas.py LittleGoose
  1. prep_areas.py        build each area's fixed water mask + reach-ID raster, with a check picture
  2. find_scenes.py       list Sentinel-2 dates per area, pair them with USGS turbidity (stations only)
  3. download_scenes.py   clip green / red / cloud-class bands onto each area's grid
  4. ndti_timeseries.py   NDTI by reach and date, CSV, time-series + gradient + dam-comparison figures
  5. make_maps.py         NDTI maps (one shared color scale for all dams)
  6. ndti_vs_fnu.py       NDTI vs measured turbidity (only for areas that have a station)

NDTI is a RELATIVE turbidity index. It is not NTU or FNU.
"""
import datetime as dt
import os

# ------------------------------- folders ---------------------------------
WORKING = r"C:\Users\Owner\Desktop\Capstone\Working"                  # Little_Goose / Lower_Mon / Ice_harbor
LG_INPUTS = r"C:\Users\Owner\Desktop\Capstone\VSCode\.venv\inputs"    # Lower Granite files + scenes already downloaded
OUT = r"C:\Users\Owner\Desktop\Capstone\VSCode\output"
SCENES_ROOT = os.path.join(LG_INPUTS, "scenes")                       # scenes\<Area>\YYYYMMDD\snake_b03.tif ...

# Whole-Lower-Snake water raster, used for the three downstream dams (FILL THIS IN)
SNAKE_WATER = r"C:\Users\Owner\Desktop\Capstone\Working\SN_Mask_Final.tif"  # raster of the Snake River water pixels, used for the three downstream dams
SNAKE_WATER_VALUE = 1        # cell value that means water; None = every cell with data counts as water

# --------------------------------- areas ---------------------------------
# water        raster the water pixels come from (+ water_value)
# reaches      polygons; reach_field = the REAL field name (not the alias)
# bound        study-area box. Sets the grid and map extent. None = use the water raster's own extent
# erase        polygons removed from the water (dam outline, island/land masks)
# station      USGS turbidity station for the NDTI-vs-FNU comparison, or None
def _w(folder, name):
    return os.path.join(WORKING, folder, name)

AREAS = {
    "LowerGranite": dict(
        title="Lower Granite",
        water=os.path.join(LG_INPUTS, "LGDW_Masked.tif"), water_value=1,
        reaches=os.path.join(LG_INPUTS, "reaches.shp"), reach_field="Name",
        bound=None, erase=[],
        station=dict(site="USGS-13343590", param="63680", reach="Dam Upper"),
    ),
    "LittleGoose": dict(
        title="Little Goose",
        water=SNAKE_WATER, water_value=SNAKE_WATER_VALUE,
        reaches=_w("Little_Goose", "Little_Goose_Reaches.shp"), reach_field="Name",
        bound=_w("Little_Goose", "Little_Goose_Bound.shp"),
        erase=[_w("Little_Goose", "Little_Goose_Footprint.shp")],
        station=None,
    ),
    "LowerMonumental": dict(
        title="Lower Monumental",
        water=SNAKE_WATER, water_value=SNAKE_WATER_VALUE,
        reaches=_w("Lower_Monumental", "Lower_Mon_Reaches.shp"), reach_field="Name",
        bound=_w("Lower_Monumental", "Lower_Mon_Bound.shp"),
        erase=[_w("Lower_Monumental", "Lower_Mon_Footprint.shp")],
        station=None,
    ),
    "IceHarbor": dict(
        title="Ice Harbor",
        water=SNAKE_WATER, water_value=SNAKE_WATER_VALUE,
        reaches=_w("Ice_harbor", "Ice_Harbor_Reaches.shp"), reach_field="Name",
        # this file is really Ice Harbor's bound but was saved under the Little Goose name;
        # rename it to Ice_Harbor_Bound in ArcGIS Pro's Catalog pane, then update this line
        bound=_w("Ice_harbor", "Little_Goose_Bound.shp"),
        erase=[_w("Ice_harbor", "Ice_Harbor_Footprint.shp"),
               _w("Ice_harbor", "Ice_Harbor_Extra_Mask.shp")],      # extra land mask: islands in the lower reaches
        station=None,
    ),
}

# ---------------------------- dates and rules ----------------------------
START = dt.date(2025, 7, 17)     # USGS turbidity record at the forebay station; widen for NDTI-only work
END = dt.date(2026, 1, 22)
SCENE_CLOUD_MAX = 60             # whole-scene cloud % allowed in the search (the reach-level rule below decides)
LOW_COVERAGE_PCT = 80            # a reach on a date needs this % of its water pixels clear, or it is excluded
BUFFER_CELLS = 3                 # grow cloud / shadow / cirrus by this many pixels (x cell size) before masking
BAD_SCL = (0, 1, 3, 8, 9, 10, 11)    # Sentinel-2 scene classes: no data, saturated, shadow, cloud, cirrus, snow
SKIP_IF_BAD_PCT = 90             # downloader skips bands when this % of an area's water is unusable
FNU_WINDOW_MIN = 30              # turbidity = median of readings within +/- this many minutes of the overpass
MIN_READINGS = 2                 # readings needed inside that window for a date to enter the scatter
USGS_CSV = None                  # fallback if the USGS API fails: path to a downloaded turbidity CSV

# plotting order, upstream -> downstream (labels not listed here are appended alphabetically)
REACH_ORDER = ["Upper", "Dam Upper", "Dam Lower", "Lower"]


# -------------------------------- helpers ---------------------------------
def area_dir(key):
    p = os.path.join(OUT, key)
    os.makedirs(p, exist_ok=True)
    return p


def need(path):
    if not os.path.exists(path):
        folder = os.path.dirname(path)
        have = sorted(os.listdir(folder)) if os.path.isdir(folder) else "(folder does not exist)"
        raise FileNotFoundError(f"Not found: {path}\n  Folder contains: {have}")
    return path


def order_labels(labels, preferred=None):
    pref = list(preferred or REACH_ORDER)
    first = [p for p in pref if p in labels]
    rest = sorted(l for l in labels if l not in first)
    return first + rest


def selected_areas(argv):
    if not argv:
        return dict(AREAS)
    bad = [a for a in argv if a not in AREAS]
    if bad:
        raise SystemExit(f"Unknown area(s) {bad}. Choose from {list(AREAS)}")
    return {a: AREAS[a] for a in argv}

# Pixel quality for the current Earth Search DN rasters.
# DN=1 is a suspected clipping floor, not an NDTI threshold.
EXCLUDE_DN_FLOOR = True
DN_FLOOR_VALUE = 1
# Whole area/date exclusions documented independently of the correlations.
# Conservative exclusion until cloud contamination can be masked reliably.
QUALITY_EXCLUSIONS = {
    "LowerGranite": {
        "2025-08-18": "Cloud contamination visible over study water in true-color review"
    }
}
