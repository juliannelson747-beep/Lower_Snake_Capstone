"""
Step 4. NDTI by reach and date for every area (numpy; no arcpy needed).

Per area and date: NDTI = (Red - Green) / (Red + Green), cloud / shadow / cirrus (+ buffer) removed,
limited to the area's fixed water mask, summarized by reach and for the whole area ('ALL').
A reach on a date with less than LOW_COVERAGE_PCT valid water is flagged and left out of the plots.

Writes  <OUT>\\ndti_by_reach.csv               all areas, dates and reaches
        <OUT>\\<Area>\\ndti_rasters\\*.tif       cloud-masked water-only NDTI per date (add to ArcGIS Pro)
        <OUT>\\<Area>\\ndti_by_reach.png        median NDTI, clear coverage and (station areas) USGS FNU
        <OUT>\\<Area>\\ndti_gradient.png        reach-to-reach change, upstream -> downstream
        <OUT>\\dam_comparison.png               whole-area median NDTI for every dam
"""
import csv
import datetime as dt
import glob
import os
import re
import sys

import numpy as np

import ndti_config as C
import ndti_core as core

FIELDS = ["area", "date", "reach", "mean_ndti", "median_ndti", "std_ndti", "p25_ndti", "p75_ndti",
          "median_red_dn", "median_green_dn", "valid_pixels", "eligible_pixels", "coverage_pct",
          "low_coverage", "in_usgs_window", "cloud_masked_pixels",
          "invalid_band_pixels", "dn_floor_pixels", "quality_excluded", "quality_reason"]


# ------------------------------- processing -------------------------------
def process_scene(red, green, scl, water, reach_id, names, red_nodata=0, green_nodata=0,
                  quality_reason=""):
    """Apply cloud, band validity and DN-floor screening before computing coverage.

    Rejection counts are disjoint, with cloud first, invalid bands second, floor third.
    """
    if any(a.shape != water.shape for a in (red, green, scl, reach_id)):
        raise ValueError("Band, classification, reach and water grids must have the same shape")
    cloud = core.cloud_mask(scl, C.BAD_SCL, C.BUFFER_CELLS)
    invalid = ~np.isfinite(red) | ~np.isfinite(green) | (red < 0) | (green < 0)
    for values, nodata in ((red, red_nodata), (green, green_nodata)):
        if nodata is not None:
            invalid |= values == nodata
    invalid |= (red.astype("float64") + green.astype("float64")) <= 0
    floor = np.zeros(water.shape, dtype=bool)
    if getattr(C, "EXCLUDE_DN_FLOOR", True):
        value = getattr(C, "DN_FLOOR_VALUE", 1)
        floor = (red == value) | (green == value)
    nd = core.ndti(red, green)
    nd[cloud | invalid | floor | ~water] = np.nan
    rows = core.reach_stats(nd, red, green, water, reach_id, names)
    for row in rows:
        ids = [i for i, name in names.items() if name == row["reach"]]
        zone = water if row["reach"] == "ALL" else water & np.isin(reach_id, ids)
        row.update(
            cloud_masked_pixels=int((zone & cloud).sum()),
            invalid_band_pixels=int((zone & ~cloud & invalid).sum()),
            dn_floor_pixels=int((zone & ~cloud & ~invalid & floor).sum()),
            quality_excluded=bool(quality_reason), quality_reason=quality_reason,
        )
    # Keep diagnostic coverage and band summaries, but suppress an excluded date's
    # NDTI statistics and raster so downstream maps/scatters also honor the review.
    if quality_reason:
        nd[:] = np.nan
        for row in rows:
            for field in ("mean_ndti", "median_ndti", "std_ndti", "p25_ndti", "p75_ndti"):
                row[field] = None
    return nd, rows


def load_area(key):
    adir = C.area_dir(key)
    water = core.read_array(os.path.join(adir, "water_mask.tif"))[0] == 1
    rid = core.read_array(os.path.join(adir, "reach_id.tif"))[0]
    names = {}
    with open(os.path.join(adir, "reach_key.csv"), newline="") as f:
        for r in csv.DictReader(f):
            names[int(r["id"])] = r["reach"]
    return water, rid, names


def same_crs(first_wkt, second_wkt):
    from osgeo import osr
    systems = []
    for wkt in (first_wkt, second_wkt):
        sr = osr.SpatialReference()
        sr.ImportFromWkt(wkt)
        sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        systems.append(sr)
    return bool(systems[0].IsSame(systems[1]))


def station_patch(key, water, rid, names, like):
    """Fixed 120 m forebay window, inside station reach and 10 m from mask edges."""
    from osgeo import osr
    station = C.AREAS[key].get("station")
    if not station:
        return None
    info = core.grid_info(like)
    lon = station.get("longitude", -117.4262934)
    lat = station.get("latitude", 46.65932575)
    radius = station.get("patch_radius_m", 120)
    source = osr.SpatialReference()
    source.ImportFromEPSG(4326)
    target = osr.SpatialReference()
    target.ImportFromWkt(info["wkt"])
    for sr in (source, target):
        sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if not target.IsProjected() or abs(target.GetLinearUnits() - 1) > 1e-9:
        raise ValueError("Station patch requires a projected grid in meters")
    x, y, _ = osr.CoordinateTransformation(source, target).TransformPoint(lon, lat)
    gt = info["gt"]
    rr, cc = np.indices(water.shape)
    xx = gt[0] + (cc + 0.5) * gt[1] + (rr + 0.5) * gt[2]
    yy = gt[3] + (cc + 0.5) * gt[4] + (rr + 0.5) * gt[5]
    # Padding as non-water excludes the outer edge as well.
    padded = np.pad(water, 1, constant_values=False)
    interior = np.ones(water.shape, dtype=bool)
    for dr in range(3):
        for dc in range(3):
            interior &= padded[dr:dr + water.shape[0], dc:dc + water.shape[1]]
    station_ids = [i for i, label in names.items() if label == station["reach"]]
    patch = interior & np.isin(rid, station_ids) & ((xx - x)**2 + (yy - y)**2 <= radius**2)
    if patch.sum() < 9:
        raise ValueError(f"Station patch has only {patch.sum()} water pixels. Check station location on the mask.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    extent = info["bounds"]
    image_extent = (extent[0], extent[2], extent[1], extent[3])
    ax.imshow(np.where(water, 1., np.nan), extent=image_extent, cmap="Greys", vmin=0, vmax=2)
    ax.imshow(np.where(patch, 1., np.nan), extent=image_extent,
              cmap=matplotlib.colors.ListedColormap(["#E7A327"]))
    ax.scatter([x], [y], marker="+", c="red", s=100, label="USGS site coordinate")
    ax.add_patch(plt.Circle((x, y), radius, fill=False, color="red", linewidth=1))
    ax.set_xlim(x - 400, x + 400)
    ax.set_ylim(y - 400, y + 400)
    ax.set_aspect("equal")
    ax.set_title(f"Forebay patch · {patch.sum()} eligible pixels")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(C.area_dir(key), "station_patch_check.png"), dpi=180)
    plt.close(fig)
    core.write_float_tif(os.path.join(C.area_dir(key), "station_patch_mask.tif"),
                         np.where(patch, 1., np.nan), like)
    print(f"  Fixed forebay patch: {patch.sum()} pixels; inspect station_patch_check.png")
    return patch


def process_area(key):
    adir = C.area_dir(key)
    like = os.path.join(adir, "water_mask.tif")
    water, rid, names = load_area(key)
    patch = station_patch(key, water, rid, names, like)
    ndir = os.path.join(adir, "ndti_rasters")
    os.makedirs(ndir, exist_ok=True)
    rows = []
    for folder in sorted(glob.glob(os.path.join(C.SCENES_ROOT, key, "*"))):
        tag = os.path.basename(folder)
        if not re.fullmatch(r"\d{8}", tag):
            continue
        paths = {n: os.path.join(folder, f"snake_{n}.tif") for n in ("b03", "b04", "scl")}
        if not all(os.path.exists(p) for p in paths.values()):
            continue                                            # skipped as too cloudy, or not downloaded
        day = dt.datetime.strptime(tag, "%Y%m%d").date()
        bands = {n: core.read_array(paths[n]) for n in ("b03", "b04", "scl")}
        green, red, scl = (bands[n][0] for n in ("b03", "b04", "scl"))
        reference = core.grid_info(like)
        for path in paths.values():
            grid = core.grid_info(path)
            if (grid["ncols"], grid["nrows"]) != (reference["ncols"], reference["nrows"]) or not np.allclose(
                grid["gt"], reference["gt"], rtol=0, atol=1e-6
            ) or not same_crs(grid["wkt"], reference["wkt"]):
                raise ValueError(f"Grid mismatch: {path}. Re-download this scene onto the current mask grid.")
        if red.shape != water.shape:
            print(f"  {day}: grid differs from the water mask; re-download with OVERWRITE = True")
            continue
        reason = getattr(C, "QUALITY_EXCLUSIONS", {}).get(key, {}).get(day.isoformat(), "")
        nd, stats = process_scene(red, green, scl, water, rid, names,
                                  bands["b04"][1], bands["b03"][1], reason)
        if patch is not None:
            _, patch_stats = process_scene(
                red, green, scl, patch, np.ones(patch.shape, dtype="uint8"),
                {1: "Forebay patch"}, bands["b04"][1], bands["b03"][1], reason)
            stats.append(patch_stats[0])
        core.write_float_tif(os.path.join(ndir, f"ndti_water_{tag}.tif"), nd, like)
        for s in stats:
            s.update(area=key, date=day.isoformat(), low_coverage=bool(reason) or s["eligible_pixels"] == 0 or
                     100 * s["valid_pixels"] < C.LOW_COVERAGE_PCT * s["eligible_pixels"],
                     in_usgs_window=C.START <= day <= C.END)
            rows.append(s)
        a = next(s for s in stats if s["reach"] == "ALL")
        print(f"  {day}: {a['coverage_pct']:.1f}% valid water; "
              f"cloud={a['cloud_masked_pixels']}, invalid={a['invalid_band_pixels']}, "
              f"floor={a['dn_floor_pixels']}" + (f"; EXCLUDED: {reason}" if reason else ""))
    return rows


# ---------------------------------- plots ---------------------------------
def _num(rows, col):
    return [None if r[col] in (None, "") else float(r[col]) for r in rows]


def usable(rows):
    return [r for r in rows if str(r["low_coverage"]).strip().lower() == "false" and r["median_ndti"] not in (None, "")]


def read_fnu(area):
    p = os.path.join(C.OUT, "candidate_scenes.csv")
    out = {}
    if os.path.exists(p):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("area") == area:
                    try:
                        if int(r["n_readings"]) >= C.MIN_READINGS:
                            out[dt.date.fromisoformat(r["date"])] = float(r["turbidity_fnu"])
                    except (KeyError, ValueError):
                        pass
    return out


def _date_axis(axes, dates):
    import matplotlib.dates as mdates
    for ax in axes:
        for d in dates:
            ax.axvline(d, color="0.9", lw=0.7, zorder=0)
    loc = mdates.AutoDateLocator()
    axes[-1].xaxis.set_major_locator(loc)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    pad = dt.timedelta(days=6)
    axes[-1].set_xlim(min(dates) - pad, max(dates) + pad)


def plot_area(path, title, rows, order, fnu):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [dict(r, d=dt.date.fromisoformat(r["date"])) for r in rows]
    dates = sorted({r["d"] for r in rows})
    npanel = 3 if fnu else 2
    fig, axes = plt.subplots(npanel, 1, figsize=(9, 3.1 * npanel + 0.8), sharex=True)
    for rn in order:
        mine = sorted((r for r in rows if r["reach"] == rn), key=lambda r: r["d"])
        good = usable(mine)
        axes[0].plot([r["d"] for r in good], [float(r["median_ndti"]) for r in good], marker="o", label=rn)
        axes[1].plot([r["d"] for r in mine], [float(r["coverage_pct"]) for r in mine], marker="o")
    axes[0].set_ylabel("Median NDTI (relative index)")
    axes[0].set_title(f"{title}: reach-dates failing coverage or quality review are left out of this panel", fontsize=9)
    axes[0].legend(title="Reach", ncol=len(order), loc="lower center", bbox_to_anchor=(0.5, 1.14), frameon=False)
    axes[1].set_ylabel("Valid water-pixel\ncoverage (%)")
    axes[1].set_ylim(-3, 105)
    axes[1].axhline(C.LOW_COVERAGE_PCT, color="gray", ls="--", lw=1)
    if fnu:
        fd = sorted(fnu)
        axes[2].plot(fd, [fnu[d] for d in fd], "s", color="black")
        axes[2].set_ylabel(f"USGS turbidity, median\n+/-{C.FNU_WINDOW_MIN} min (FNU)")
        axes[2].set_ylim(bottom=0)
    _date_axis(axes, dates)
    axes[-1].set_xlabel("Sentinel-2 date")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_gradient(path, title, rows, order):
    """One line per date across the reaches (upstream -> downstream); only dates where every reach is clear."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by_date = {}
    for r in rows:
        if r["reach"] in order and str(r["low_coverage"]).strip().lower() == "false" and r["median_ndti"] not in (None, ""):
            by_date.setdefault(r["date"], {})[r["reach"]] = float(r["median_ndti"])
    full = {d: v for d, v in by_date.items() if len(v) == len(order)}
    if len(order) < 2 or not full:
        return 0
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    mat = np.array([[v[o] for o in order] for _, v in sorted(full.items())])
    for line in mat:
        ax.plot(x, line, color="0.7", lw=1, marker="o", ms=3)
    ax.plot(x, mat.mean(axis=0), color="#b30000", lw=2.5, marker="o", label=f"mean of {len(mat)} dates")
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_xlabel("Reach, upstream -> downstream")
    ax.set_ylabel("Median NDTI (relative index)")
    ax.set_title(f"{title}: NDTI along the reservoir ({len(mat)} dates with every reach >= {C.LOW_COVERAGE_PCT}% valid)", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return len(mat)


def plot_comparison(path, all_rows, titles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    areas = [a for a in titles if any(r["area"] == a and r["reach"] == "ALL" for r in all_rows)]
    if len(areas) < 2:
        return False
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    alld = []
    for a in areas:
        mine = sorted((dict(r, d=dt.date.fromisoformat(r["date"])) for r in all_rows
                       if r["area"] == a and r["reach"] == "ALL"), key=lambda r: r["d"])
        good = usable(mine)
        alld += [r["d"] for r in mine]
        axes[0].plot([r["d"] for r in good], [float(r["median_ndti"]) for r in good], marker="o", label=titles[a])
        axes[1].plot([r["d"] for r in mine], [float(r["coverage_pct"]) for r in mine], marker="o")
    axes[0].set_ylabel("Median NDTI, all water in the study area")
    axes[0].set_title(f"Whole-area median NDTI by dam (dates below {C.LOW_COVERAGE_PCT}% valid are left out)", fontsize=10)
    axes[0].legend(ncol=len(areas), loc="lower center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    axes[1].set_ylabel("Valid water-pixel\ncoverage (%)")
    axes[1].set_ylim(-3, 105)
    axes[1].axhline(C.LOW_COVERAGE_PCT, color="gray", ls="--", lw=1)
    _date_axis(axes, sorted(set(alld)))
    axes[1].set_xlabel("Sentinel-2 date")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


# ------------------------------------ main ---------------------------------
def main():
    areas = C.selected_areas(sys.argv[1:])
    p = os.path.join(C.OUT, "ndti_by_reach.csv")
    old = []
    if len(areas) < len(C.AREAS) and os.path.exists(p):         # re-running one area keeps the others' rows
        with open(p, newline="") as f:
            old = [r for r in csv.DictReader(f) if r["area"] not in areas]
    new = []
    for key in areas:
        print(f"== {key}")
        try:
            new += process_area(key)
        except Exception as e:
            raise RuntimeError(f"{key} failed; combined CSV has not been replaced") from e
    if not new:
        raise SystemExit("No scenes processed. Run download_scenes.py first.")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(old)
        w.writerows({k: r.get(k) for k in FIELDS} for r in new)
    print("Wrote", p)

    with open(p, newline="") as f:
        everything = list(csv.DictReader(f))
    for key, cfg in areas.items():
        rows = [r for r in everything if r["area"] == key]
        if not rows:
            continue
        names = []
        with open(os.path.join(C.area_dir(key), "reach_key.csv"), newline="") as f:
            names = [r["reach"] for r in csv.DictReader(f)]
        adir = C.area_dir(key)
        plot_area(os.path.join(adir, "ndti_by_reach.png"), cfg["title"], rows, names, read_fnu(key))
        n = plot_gradient(os.path.join(adir, "ndti_gradient.png"), cfg["title"], rows, names)
        print(f"{key}: ndti_by_reach.png, ndti_gradient.png ({n} dates in the gradient)")
    if plot_comparison(os.path.join(C.OUT, "dam_comparison.png"), everything,
                       {k: c["title"] for k, c in C.AREAS.items()}):
        print("dam_comparison.png")


if __name__ == "__main__":
    main()
