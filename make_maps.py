"""
Step 5. NDTI maps for every area from the cloud-masked rasters (matplotlib + GDAL; arcpy only to read reach outlines).

Per area:  <OUT>\\<Area>\\maps\\ndti_map_YYYYMMDD.png     one map per date
           <OUT>\\<Area>\\maps\\ndti_small_multiples_N.png  dates on one shared color scale (12 per page)
ONE color range is used for ALL dams, so maps can be compared between dams. It is printed so you can
use the same range when symbolizing <OUT>\\<Area>\\ndti_rasters\\*.tif in ArcGIS Pro.
Gray = water removed by the cloud / shadow / cirrus mask. White = land. Red title = a reach is below the clear threshold.
NDTI is a RELATIVE index; the color bar is not NTU or FNU.
"""
import csv
import datetime as dt
import glob
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

import ndti_config as C
import ndti_core as core

CMAP = "YlOrBr"            # pale = relatively clearer, dark = relatively more turbid
VMIN = None                # None = 2nd percentile of all usable dates in all areas, rounded to 0.05
VMAX = None                # None = 98th percentile
NCOLS = 3
PER_PAGE = 12


# ------------------------------ drawing -----------------------------------
def crop_box(water, margin=12):
    rows = np.where(water.any(axis=1))[0]
    cols = np.where(water.any(axis=0))[0]
    return (max(rows[0] - margin, 0), min(rows[-1] + margin + 1, water.shape[0]),
            max(cols[0] - margin, 0), min(cols[-1] + margin + 1, water.shape[1]))


def draw_panel(ax, ndti, water, grid, box, polys, vmin, vmax, title, flagged=False, small=False):
    """ndti: float array, NaN where there is no valid value. grid = (xmin, ymax, res_x, res_y)."""
    xmin, ymax, rx, ry = grid
    r0, r1, c0, c1 = box
    extent = (xmin + c0 * rx, xmin + c1 * rx, ymax - r1 * ry, ymax - r0 * ry)
    sub = np.s_[r0:r1, c0:c1]
    masked = (water & np.isnan(ndti))[sub].astype(float)
    masked[masked == 0] = np.nan
    ax.imshow(masked, extent=extent, cmap=matplotlib.colors.ListedColormap(["#c4c4c4"]),
              interpolation="nearest", zorder=1)
    im = ax.imshow(np.ma.masked_invalid(ndti[sub]), extent=extent, cmap=CMAP, vmin=vmin, vmax=vmax,
                   interpolation="nearest", zorder=2)
    for name, rings, (lx, ly) in polys:
        for ring in rings:
            ax.plot(ring[:, 0], ring[:, 1], color="black", lw=0.6, alpha=0.7, zorder=3)
        if extent[0] <= lx <= extent[1] and extent[2] <= ly <= extent[3]:
            ax.text(lx, ly, name, fontsize=5.5 if small else 8, ha="center", va="center", zorder=4,
                    path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    width_km = (extent[1] - extent[0]) / 1000                     # scale bar (map units assumed meters)
    bar_km = min((k for k in (1, 2, 5, 10, 20) if k >= width_km / 8), default=20)
    x0 = extent[0] + 0.03 * (extent[1] - extent[0])
    y0 = extent[2] + 0.04 * (extent[3] - extent[2])
    ax.plot([x0, x0 + bar_km * 1000], [y0, y0], color="black", lw=2, zorder=5)
    ax.text(x0 + bar_km * 500, y0 + 0.02 * (extent[3] - extent[2]), f"{bar_km} km", ha="center", va="bottom",
            fontsize=5.5 if small else 8, zorder=5)
    ax.annotate("N", xy=(0.96, 0.96), xytext=(0.96, 0.84), xycoords="axes fraction",
                textcoords="axes fraction", ha="center", fontsize=6 if small else 9,
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))
    ax.set_title(title, fontsize=7 if small else 11, color="#b00020" if flagged else "black")
    return im


def title_for(day, fnu, n_exc, n_reach, short=False):
    t = day.isoformat()
    if fnu.get(day) is not None:
        t += f"  |  USGS {fnu[day]:.1f} FNU"
    if n_exc:
        t += (f"\n({n_exc} of {n_reach} reaches excluded)" if short
              else f"\n({n_exc} of {n_reach} reaches below {C.LOW_COVERAGE_PCT}% clear: excluded from analysis)")
    return t


def one_map(path, label, day, ndti, water, grid, box, polys, vmin, vmax, fnu, n_exc, n_reach):
    xmin, ymax, rx, ry = grid
    h_over_w = (box[1] - box[0]) * ry / ((box[3] - box[2]) * rx)
    fig, ax = plt.subplots(figsize=(9, float(np.clip(9 * h_over_w + 1.6, 3.2, 11))))
    im = draw_panel(ax, ndti, water, grid, box, polys, vmin, vmax,
                    f"{label}: NDTI, " + title_for(day, fnu, n_exc, n_reach), n_exc > 0)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
    cb.set_label("NDTI (relative index; gray = masked cloud/shadow)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def small_multiples(path, label, items, water, grid, box, polys, vmin, vmax, fnu, n_reach):
    xmin, ymax, rx, ry = grid
    h_over_w = (box[1] - box[0]) * ry / ((box[3] - box[2]) * rx)
    n = len(items)
    ncols = min(NCOLS, n)
    nrows = math.ceil(n / ncols)
    pw = 4.4
    ph = max(1.7, pw * h_over_w) + 0.5
    fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols, ph * nrows + 1.0), squeeze=False)
    im = None
    for ax, (day, ndti, n_exc) in zip(axes.ravel(), items):
        im = draw_panel(ax, ndti, water, grid, box, polys, vmin, vmax,
                        title_for(day, fnu, n_exc, n_reach, short=True), n_exc > 0, small=True)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), orientation="horizontal", shrink=0.5, pad=0.03, aspect=40)
    cb.set_label("NDTI (relative index); gray = masked cloud/shadow; red titles = a reach is excluded")
    fig.suptitle(f"{label}: NDTI by date, one shared color scale", fontsize=12)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def round_range(sample):
    lo, hi = np.percentile(sample, [2, 98])
    return math.floor(lo / 0.05) * 0.05, math.ceil(hi / 0.05) * 0.05


# ------------------------------- loading ----------------------------------
def load_polys(key, cfg):
    import arcpy
    shp = os.path.join(C.area_dir(key), "work", "reaches_proj.shp")
    fld = next(f.name for f in arcpy.ListFields(shp) if f.name.lower() == cfg["reach_field"].lower())
    polys = []
    with arcpy.da.SearchCursor(shp, ["SHAPE@", fld]) as cur:
        for geom, name in cur:
            rings = []
            for part in geom:
                pts = []
                for p in part:
                    if p is None:
                        if pts:
                            rings.append(np.array(pts))
                        pts = []
                    else:
                        pts.append((p.X, p.Y))
                if pts:
                    rings.append(np.array(pts))
            lp = geom.labelPoint
            polys.append((name, rings, (lp.X, lp.Y)))
    return polys


def read_csvs():
    exc, usable_all, fnu = {}, {}, {}
    p = os.path.join(C.OUT, "ndti_by_reach.csv")
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if r["reach"] == "Forebay patch":
                continue
            d = dt.date.fromisoformat(r["date"])
            if r["reach"] == "ALL":
                usable_all[(r["area"], d)] = r["low_coverage"] != "True"
            else:
                k = (r["area"], d)
                e, n = exc.get(k, (0, 0))
                exc[k] = (e + (r["low_coverage"] == "True"), n + 1)
    p = os.path.join(C.OUT, "candidate_scenes.csv")
    if os.path.exists(p):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    if int(r["n_readings"]) >= C.MIN_READINGS:
                        fnu.setdefault(r["area"], {})[dt.date.fromisoformat(r["date"])] = float(r["turbidity_fnu"])
                except (KeyError, ValueError):
                    pass
    return exc, usable_all, fnu


def raster_list(key):
    out = []
    for path in sorted(glob.glob(os.path.join(C.area_dir(key), "ndti_rasters", "ndti_water_*.tif"))):
        m = re.search(r"(\d{8})", os.path.basename(path))
        out.append((dt.datetime.strptime(m.group(1), "%Y%m%d").date(), path))
    return out


def main():
    areas = C.selected_areas(sys.argv[1:])
    exc, usable_all, fnu_all = read_csvs()

    vmin, vmax = VMIN, VMAX
    if vmin is None or vmax is None:                      # one range from ALL areas' usable dates
        sample = []
        for key in C.AREAS:
            for day, path in raster_list(key):
                if usable_all.get((key, day)):
                    a = core.read_array(path)[0].astype("float64")
                    v = a[(a > -1) & (a < 1)]
                    sample.append(v[::max(1, v.size // 50000)])
        if not sample:
            raise SystemExit("No usable NDTI rasters found. Run ndti_timeseries.py first.")
        vmin, vmax = round_range(np.concatenate(sample))
    print(f"Color range for ALL dams: {vmin:.2f} to {vmax:.2f}  (use the same range in ArcGIS Pro)")

    for key, cfg in areas.items():
        rasters = raster_list(key)
        if not rasters:
            print(f"== {key}: no rasters, skipped")
            continue
        adir = C.area_dir(key)
        mdir = os.path.join(adir, "maps")
        os.makedirs(mdir, exist_ok=True)
        info = core.grid_info(os.path.join(adir, "water_mask.tif"))
        gt = info["gt"]
        grid = (gt[0], gt[3], gt[1], abs(gt[5]))
        water = core.read_array(os.path.join(adir, "water_mask.tif"))[0] == 1
        box = crop_box(water)
        polys = load_polys(key, cfg)
        fnu = fnu_all.get(key, {})
        items = []
        for day, path in rasters:
            a = core.read_array(path)[0].astype("float64")
            if a.shape != water.shape:
                print("  skipping", day, "- grid mismatch")
                continue
            a[(a < -1.0) | (a > 1.0)] = np.nan             # NoData -> NaN
            n_exc, n_reach = exc.get((key, day), (0, 0))
            items.append((day, a, n_exc))
            one_map(os.path.join(mdir, f"ndti_map_{day:%Y%m%d}.png"), cfg["title"], day, a, water, grid, box,
                    polys, vmin, vmax, fnu, n_exc, n_reach)
        n_reach = max((exc.get((key, d), (0, 0))[1] for d, _, _ in items), default=0)
        for i in range(0, len(items), PER_PAGE):
            small_multiples(os.path.join(mdir, f"ndti_small_multiples_{i // PER_PAGE + 1}.png"), cfg["title"],
                            items[i:i + PER_PAGE], water, grid, box, polys, vmin, vmax, fnu, n_reach)
        print(f"== {key}: {len(items)} maps + {math.ceil(len(items) / PER_PAGE)} small-multiples page(s) in {mdir}")


if __name__ == "__main__":
    main()
