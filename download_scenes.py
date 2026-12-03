"""
Step 3. Download green (B03), red (B04) and the scene classification layer (SCL), clipped onto each
area's grid (the same grid as its water_mask.tif), for every date found by find_scenes.py.

  - Reads only the pixels it needs from cloud-optimized GeoTIFFs; no full tiles are downloaded.
  - SCL comes first: if >= SKIP_IF_BAD_PCT of the area's water is cloud/shadow/buffer, the bands are skipped.
  - Existing files are kept, so you can re-run after adding dates or a dam. Set OVERWRITE = True to redo.
Writes  <SCENES_ROOT>\\<Area>\\YYYYMMDD\\snake_b03.tif, snake_b04.tif, snake_scl.tif
        <OUT>\\download_log.csv
Run with ArcGIS Pro's Python (it has GDAL).
"""
import csv
import json
import os
import sys

import numpy as np
from osgeo import gdal

import ndti_config as C
import ndti_core as core

OVERWRITE = False

gdal.UseExceptions()
gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
gdal.SetConfigOption("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
gdal.SetConfigOption("GDAL_HTTP_MAX_RETRY", "4")
gdal.SetConfigOption("GDAL_HTTP_RETRY_DELAY", "2")


def clip(urls, dest, info):
    gdal.Warp(dest, ["/vsicurl/" + u for u in urls], format="GTiff", dstSRS=info["wkt"],
              outputBounds=info["bounds"], width=info["ncols"], height=info["nrows"],
              resampleAlg="near", srcNodata=0, dstNodata=0,
              creationOptions=["COMPRESS=DEFLATE", "TILED=YES"])


def main():
    items = json.load(open(os.path.join(C.OUT, "scene_items.json")))
    log = []
    for key, cfg in C.selected_areas(sys.argv[1:]).items():
        mask = os.path.join(C.area_dir(key), "water_mask.tif")
        if not os.path.exists(mask) or key not in items:
            print(f"== {key}: needs prep_areas.py and find_scenes.py first")
            continue
        info = core.grid_info(mask)
        water = core.read_array(mask)[0] == 1
        days = items[key]
        print(f"== {key}: {len(days)} dates, grid {info['ncols']} x {info['nrows']}")
        for day, tiles in sorted(days.items()):
            tag = day.replace("-", "")
            out_dir = os.path.join(C.SCENES_ROOT, key, tag)
            f = {n: os.path.join(out_dir, f"snake_{n}.tif") for n in ("scl", "b04", "b03")}
            skipped = os.path.join(out_dir, "SKIPPED.txt")
            if not OVERWRITE and (all(os.path.exists(p) for p in f.values()) or os.path.exists(skipped)):
                print(f"{day}: already done")
                continue
            try:
                os.makedirs(out_dir, exist_ok=True)
                clip([t["scl"] for t in tiles], f["scl"], info)
                scl = core.read_array(f["scl"])[0]
                bad = core.cloud_mask(scl, C.BAD_SCL, C.BUFFER_CELLS)
                bad_pct = 100.0 * float((bad & water).sum()) / max(int(water.sum()), 1)
                if bad_pct >= C.SKIP_IF_BAD_PCT:
                    open(skipped, "w").write(f"{bad_pct:.0f}% of water unusable\n")
                    print(f"{day}: {bad_pct:.0f}% of the water is cloud/shadow, skipped bands")
                    log.append((key, day, round(bad_pct, 1), "skipped_cloudy"))
                    continue
                clip([t["red"] for t in tiles], f["b04"], info)
                clip([t["green"] for t in tiles], f["b03"], info)
                print(f"{day}: {'+'.join(t['tile'] for t in tiles)}  {bad_pct:.0f}% of water masked (cloud/shadow/cirrus + buffer)")
                log.append((key, day, round(bad_pct, 1), "downloaded"))
            except Exception as e:
                print(f"{day}: FAILED - {e}")
                log.append((key, day, "", f"failed: {e}"))
    if log:
        p = os.path.join(C.OUT, "download_log.csv")
        new = not os.path.exists(p)
        with open(p, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["area", "date", "masked_pct_of_water", "status"])
            w.writerows(log)
    print("\nDone. Next: ndti_timeseries.py")


if __name__ == "__main__":
    main()
