"""
Shared array math and thin GDAL helpers. The math functions use numpy only, so they can be
tested anywhere. GDAL is imported only inside the I/O functions.
"""
import numpy as np


# ------------------------------ array math ---------------------------------
def ndti(red, green):
    """NDTI = (Red - Green) / (Red + Green); NaN where red + green <= 0."""
    red = red.astype("float32")
    green = green.astype("float32")
    den = red + green
    out = np.full(red.shape, np.nan, dtype="float32")
    ok = den > 0
    out[ok] = (red[ok] - green[ok]) / den[ok]
    return out


def dilate(mask, r):
    """Grow a boolean mask by r cells in every direction (square window, done in two passes)."""
    if r <= 0:
        return mask.copy()
    a = mask.copy()
    for s in range(1, r + 1):
        a[s:, :] |= mask[:-s, :]
        a[:-s, :] |= mask[s:, :]
    b = a.copy()
    for s in range(1, r + 1):
        b[:, s:] |= a[:, :-s]
        b[:, :-s] |= a[:, s:]
    return b


def cloud_mask(scl, bad_codes, buffer_cells):
    """True where the scene classification says cloud/shadow/cirrus/no data, plus a buffer around it."""
    return dilate(np.isin(scl, bad_codes), buffer_cells)


def reach_stats(nd, red, green, water, reach_id, names):
    """
    nd: NDTI (NaN = masked). names: {reach_id: label} in upstream->downstream order.
    One row per reach plus an 'ALL' row (every water pixel in the area).
    """
    valid = water & np.isfinite(nd)
    groups = [(lab, rid) for rid, lab in names.items()] + [("ALL", None)]
    rows = []
    for lab, rid in groups:
        zone = water if rid is None else (water & (reach_id == rid))
        elig = int(zone.sum())
        sel = zone & valid
        v = nd[sel]
        n = int(v.size)
        row = dict(reach=lab, eligible_pixels=elig, valid_pixels=n,
                   coverage_pct=round(100.0 * n / elig, 1) if elig else 0.0,
                   mean_ndti=None, median_ndti=None, std_ndti=None, p25_ndti=None, p75_ndti=None,
                   median_red_dn=None, median_green_dn=None)
        if n:
            row.update(mean_ndti=float(v.mean()), median_ndti=float(np.median(v)), std_ndti=float(v.std()),
                       p25_ndti=float(np.percentile(v, 25)), p75_ndti=float(np.percentile(v, 75)),
                       median_red_dn=float(np.median(red[sel])), median_green_dn=float(np.median(green[sel])))
        rows.append(row)
    return rows


# ------------------------------- statistics --------------------------------
def ranks(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(1, len(a) + 1)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def spearman_ci(x, y, n_boot=5000, seed=42):
    """Percentile bootstrap 95% CI for rho (resampling date pairs)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 6:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        r = spearman(x[i], y[i])
        if np.isfinite(r):
            vals.append(r)
    if len(vals) < 100:
        return (float("nan"), float("nan"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def spearman_perm_p(x, y, n_perm=10000, seed=42):
    """Two-sided permutation p-value for rho."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    obs = spearman(x, y)
    if not np.isfinite(obs):
        return float("nan")
    rng = np.random.default_rng(seed)
    rx = ranks(x)
    ry = ranks(y)
    hits = 0
    for _ in range(n_perm):
        r = np.corrcoef(rx, rng.permutation(ry))[0, 1]
        if abs(r) >= abs(obs) - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


# ---------------------------------- QA plot ---------------------------------
def qa_picture(path, water, reach_id, names, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    rows = np.where(water.any(axis=1))[0]
    cols = np.where(water.any(axis=0))[0]
    if rows.size == 0:
        return
    r0, r1 = max(rows[0] - 15, 0), min(rows[-1] + 16, water.shape[0])
    c0, c1 = max(cols[0] - 15, 0), min(cols[-1] + 16, water.shape[1])
    img = np.full(water.shape, np.nan)
    for rid in names:
        img[water & (reach_id == rid)] = rid
    colors = plt.get_cmap("tab10").colors
    cmap = ListedColormap([colors[i % 10] for i in range(len(names))])
    ids = list(names)
    h, w = r1 - r0, c1 - c0
    fig, ax = plt.subplots(figsize=(10, float(np.clip(10 * h / w + 1.2, 3, 12))))
    ax.imshow(np.ma.masked_invalid(img[r0:r1, c0:c1]), cmap=cmap, vmin=min(ids) - 0.5, vmax=max(ids) + 0.5,
              interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(handles=[Patch(color=colors[i % 10], label=f"{names[rid]}  ({int((water & (reach_id == rid)).sum()):,} px)")
                       for i, rid in enumerate(ids)], loc="upper center", bbox_to_anchor=(0.5, -0.01),
              ncol=min(len(ids), 4), frameon=False)
    ax.set_title(title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------ I/O -----------------------------------
def read_array(path, band=1):
    from osgeo import gdal
    gdal.UseExceptions()
    ds = gdal.Open(path)
    b = ds.GetRasterBand(band)
    return b.ReadAsArray(), b.GetNoDataValue()


def grid_info(path):
    """Grid of a raster: size, geotransform, projection, bounds and a lon/lat bounding box."""
    from osgeo import gdal, osr
    gdal.UseExceptions()
    ds = gdal.Open(path)
    gt = ds.GetGeoTransform()
    nc, nr = ds.RasterXSize, ds.RasterYSize
    xmin, ymax = gt[0], gt[3]
    xmax, ymin = xmin + nc * gt[1], ymax + nr * gt[5]
    wkt = ds.GetProjection()
    src = osr.SpatialReference()
    src.ImportFromWkt(wkt)
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(4326)
    for s in (src, dst):
        if hasattr(s, "SetAxisMappingStrategy"):
            s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct = osr.CoordinateTransformation(src, dst)
    pts = [ct.TransformPoint(x, y)[:2] for x, y in ((xmin, ymin), (xmin, ymax), (xmax, ymin), (xmax, ymax))]
    lons, lats = [p[0] for p in pts], [p[1] for p in pts]
    return dict(gt=gt, ncols=nc, nrows=nr, wkt=wkt, bounds=(xmin, ymin, xmax, ymax),
                bbox=[min(lons) - 0.005, min(lats) - 0.005, max(lons) + 0.005, max(lats) + 0.005])


def write_float_tif(path, arr, like_path, nodata=-9999.0):
    from osgeo import gdal
    gdal.UseExceptions()
    src = gdal.Open(like_path)
    ds = gdal.GetDriverByName("GTiff").Create(path, arr.shape[1], arr.shape[0], 1, gdal.GDT_Float32,
                                              options=["COMPRESS=DEFLATE", "TILED=YES"])
    ds.SetGeoTransform(src.GetGeoTransform())
    ds.SetProjection(src.GetProjection())
    b = ds.GetRasterBand(1)
    b.SetNoDataValue(nodata)
    b.WriteArray(np.where(np.isfinite(arr), arr, nodata).astype("float32"))
    b.FlushCache()
    ds = None


def weekly_bootstrap_ci(dates, values, statistic, n_boot=3000, seed=42):
    """Exploratory percentile CI, resampling occupied ISO calendar weeks.

    Entire weeks are sampled together to retain short-term dependence within weeks.
    Dependence between weeks and seasonal sampling bias are not removed.
    Fewer than six occupied weeks yields no interval.
    """
    import datetime as dt
    weeks = {}
    for i, date in enumerate(dates):
        day = dt.date.fromisoformat(str(date)[:10])
        year, week, _ = day.isocalendar()
        weeks.setdefault((year, week), []).append(i)
    groups = list(weeks.values())
    if len(groups) < 6:
        return float("nan"), float("nan"), len(groups)
    rng = np.random.default_rng(seed)
    estimates = []
    values = np.asarray(values)
    for _ in range(n_boot):
        chosen = rng.integers(0, len(groups), len(groups))
        indices = np.concatenate([groups[i] for i in chosen])
        estimate = statistic(values[indices])
        if np.isfinite(estimate):
            estimates.append(estimate)
    if len(estimates) < 100:
        return float("nan"), float("nan"), len(groups)
    lo, hi = np.percentile(estimates, [2.5, 97.5])
    return float(lo), float(hi), len(groups)
