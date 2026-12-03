"""
Step 1. Build each area's FIXED water mask and reach-ID raster (arcpy + Spatial Analyst).
Re-run whenever a boundary or reach file changes.

For every area:
  water  = (water raster == water value)  AND  inside a reach polygon
           AND NOT inside any 'erase' polygon (dam outline, island/land mask)
  The grid is the water raster's own grid cropped to the study-area box (bound), so no resampling.

Writes  <OUT>\\<Area>\\water_mask.tif    1 = water
        <OUT>\\<Area>\\reach_id.tif      reach number on every water pixel
        <OUT>\\<Area>\\reach_key.csv     reach number -> label, upstream -> downstream
        <OUT>\\<Area>\\prep_check.png    water colored by reach: LOOK AT THIS before going on
        <OUT>\\<Area>\\work\\reaches_proj.shp  (used by make_maps.py)
"""
import csv
import os
import sys

import arcpy
from arcpy.sa import Con, IsNull, Raster

import ndti_config as C
import ndti_core as core

arcpy.CheckOutExtension("Spatial")


def same_sr(a, b):
    return bool(a.factoryCode and a.factoryCode == b.factoryCode) or a.name == b.name


def to_sr(src, dst, sr):
    """Copy a shapefile to dst, projecting it into sr when needed."""
    if same_sr(arcpy.Describe(src).spatialReference, sr):
        arcpy.management.CopyFeatures(src, dst)
    else:
        arcpy.management.Project(src, dst, sr)
    return dst


def repair(fc):
    """Fix invalid geometry and drop null shapes (a common cause of ERROR 999999 in conversion tools)."""
    try:
        arcpy.management.RepairGeometry(fc, "DELETE_NULL")
    except Exception as e:
        print("  (RepairGeometry skipped:", str(e).splitlines()[0], ")")
    return fc


def rasterize(fc, field, out, cell, label):
    """PolygonToRaster, falling back to FeatureToRaster; prints what failed if both do."""
    n = int(arcpy.management.GetCount(fc)[0])
    ex = arcpy.Describe(fc).extent
    print(f"  rasterizing {label}: {n} features, extent {ex.XMin:.0f},{ex.YMin:.0f} to {ex.XMax:.0f},{ex.YMax:.0f}")
    errors = []
    for tool in ("PolygonToRaster", "FeatureToRaster"):
        try:
            # Remove only this generated raster before retrying a failed conversion.
            if arcpy.Exists(out):
                arcpy.management.Delete(out)
            if tool == "PolygonToRaster":
                arcpy.conversion.PolygonToRaster(fc, field, out, "CELL_CENTER", "NONE", cell)
            else:
                arcpy.conversion.FeatureToRaster(fc, field, out, cell)
            if not arcpy.Exists(out):
                raise RuntimeError(f"{tool} returned without creating {out}")
            # Opening the raster also catches an unusable output.
            arcpy.Describe(out)
            print(f"  {tool} created {os.path.basename(out)}")
            return
        except Exception as exc:
            detail = arcpy.GetMessages(2).strip()
            message = f"{tool}: {exc}"
            if detail:
                message += "\n" + detail
            errors.append(message)
            print(f"  {label}: {message}")
    raise RuntimeError(
        f"Could not rasterize {label} ({fc}) to {out}.\n" + "\n".join(errors)
    )



def prep_area(key, cfg):
    arcpy.ResetEnvironments()
    arcpy.env.overwriteOutput = True
    adir = C.area_dir(key)
    work = os.path.join(adir, "work")
    os.makedirs(work, exist_ok=True)
    arcpy.env.workspace = work
    arcpy.env.scratchWorkspace = work

    if "FILL" in cfg["water"]:
        raise SystemExit("Set SNAKE_WATER in ndti_config.py to your whole-Lower-Snake water raster first.")
    water_src = C.need(cfg["water"])
    d = arcpy.Describe(water_src)
    sr, cell = d.spatialReference, float(d.meanCellWidth)
    print(f"  water raster: {os.path.basename(water_src)}  cell {cell:g}  crs {sr.name}")

    reaches = repair(to_sr(C.need(cfg["reaches"]), os.path.join(work, "reaches_proj.shp"), sr))
    fields = [f.name for f in arcpy.ListFields(reaches)]
    print("  reach layer fields:", fields)
    match = [f for f in fields if f.lower() == cfg["reach_field"].lower()]
    if not match:
        raise SystemExit(f"Field '{cfg['reach_field']}' not found. Set reach_field for {key} in ndti_config.py "
                         f"to one of {fields} (use the real field name, not the alias).")
    rf = match[0]
    with arcpy.da.SearchCursor(reaches, [rf]) as cur:
        labels = sorted({r[0] for r in cur if r[0] not in (None, "")})
    order = C.order_labels(labels, cfg.get("reach_order"))
    ids = {lab: i + 1 for i, lab in enumerate(order)}
    print("  reach labels, upstream -> downstream:", order)
    print("  (if that order is wrong, set reach_order for this area in ndti_config.py)")
    if "RID" not in fields:
        arcpy.management.AddField(reaches, "RID", "SHORT")
    with arcpy.da.UpdateCursor(reaches, [rf, "RID"]) as cur:
        for row in cur:
            row[1] = ids.get(row[0], 0)
            cur.updateRow(row)

    if cfg.get("bound"):
        bound = repair(to_sr(C.need(cfg["bound"]), os.path.join(work, "bound_proj.shp"), sr))
        e = arcpy.Describe(bound).extent
        # cut the big water raster down to this dam's box first (same cells, no resampling), so every
        # later step works on a small local grid instead of the whole-river raster
        tmpl = os.path.join(work, "template.tif")
        arcpy.management.Clip(in_raster=water_src, rectangle=f"{e.XMin} {e.YMin} {e.XMax} {e.YMax}",
                              out_raster=tmpl, clipping_geometry="NONE", maintain_clipping_extent="NO_MAINTAIN_EXTENT")
        print(f"  clipped water raster to the bound -> template.tif")
        grid_src = tmpl
    else:
        grid_src = water_src
    gd = arcpy.Describe(grid_src)
    print(f"  working grid {gd.width} x {gd.height} cells")
    arcpy.env.snapRaster = grid_src
    arcpy.env.cellSize = cell
    arcpy.env.extent = gd.extent
    arcpy.env.outputCoordinateSystem = sr

    rid_path = os.path.join(work, "rid_raw.tif")
    rasterize(reaches, "RID", rid_path, cell, "reaches")
    rid_r = Raster(rid_path)

    erase = []
    for i, shp in enumerate(cfg.get("erase", [])):
        p = repair(to_sr(C.need(shp), os.path.join(work, f"erase{i}.shp"), sr))
        out = os.path.join(work, f"erase_mask_{i}.tif")
        if "ERS" not in [f.name for f in arcpy.ListFields(p)]:
            arcpy.management.AddField(p, "ERS", "SHORT")
        with arcpy.da.UpdateCursor(p, ["ERS"]) as cur:          # own value field = 1 (not FID, which is 0 for the first feature)
            for row in cur:
                row[0] = 1
                cur.updateRow(row)
        rasterize(p, "ERS", out, cell, os.path.basename(shp))
        erase.append(Raster(out))

    w = Raster(grid_src)
    ok = (w == cfg["water_value"]) if cfg.get("water_value") is not None else (IsNull(w) == 0)
    ok = ok & (rid_r > 0)
    for e in erase:
        ok = ok & (IsNull(e) == 1)
    water_tif = os.path.join(adir, "water_mask.tif")
    rid_tif = os.path.join(adir, "reach_id.tif")
    Con(ok, 1).save(water_tif)
    Con(IsNull(Raster(water_tif)) == 0, rid_r).save(rid_tif)

    water = core.read_array(water_tif)[0] == 1
    rid = core.read_array(rid_tif)[0]
    if water.shape != rid.shape:
        raise SystemExit("water_mask and reach_id grids differ; check the extent settings")
    names = {i: lab for lab, i in ids.items()}
    with open(os.path.join(adir, "reach_key.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "reach", "eligible_pixels"])
        for rid_i in sorted(names):
            wr.writerow([rid_i, names[rid_i], int((water & (rid == rid_i)).sum())])
    print("  eligible water pixels:", {names[i]: int((water & (rid == i)).sum()) for i in sorted(names)},
          "| total", int(water.sum()))
    core.qa_picture(os.path.join(adir, "prep_check.png"), water, rid, {i: names[i] for i in sorted(names)},
                    f"{cfg['title']}: fixed water mask by reach")
    print("  wrote water_mask.tif, reach_id.tif, reach_key.csv, prep_check.png")


if __name__ == "__main__":
    failed = []
    for key, cfg in C.selected_areas(sys.argv[1:]).items():
        print(f"== {key}")
        try:
            prep_area(key, cfg)
        except (Exception, SystemExit) as e:
            print(f"  FAILED: {e}")
            failed.append(key)
    print("\nDone." + (f" Failed: {failed}" if failed else " Open each prep_check.png and make sure the water looks right."))