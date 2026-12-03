"""
Step 2. List Sentinel-2 dates for every area and pair them with USGS turbidity (search only, no downloads).

For each area it searches Earth Search (STAC) over the area's grid for START..END (whole-scene cloud below
SCENE_CLOUD_MAX; the reach-level 80% clear rule is applied later). For areas with a USGS station it also takes
the MEDIAN of the turbidity readings within +/- FNU_WINDOW_MIN minutes of the overpass.

Writes  <OUT>\\scene_dates.csv        every area/date found
        <OUT>\\scene_items.json       the asset links download_scenes.py uses
        <OUT>\\candidate_scenes.csv   station areas only: date, cloud, n readings, median/min/max FNU
Needs only requests + numpy (ArcGIS Pro Python has both).
"""
import csv
import datetime as dt
import json
import os
import sys

import numpy as np
import requests

import ndti_config as C
import ndti_core as core

STAC = "https://earth-search.aws.element84.com/v1/search"


def parse_utc(s):
    """ISO string (Z or +HH:MM, optional fraction) -> aware UTC datetime. Python 3.9-safe."""
    s = s.strip().replace("Z", "+00:00").replace(" ", "T")
    base, tz = s[:19], s[19:]
    if "+" in tz or "-" in tz:
        tz = tz[tz.index("+") if "+" in tz else tz.rindex("-"):]
    else:
        tz = "+00:00"
    return dt.datetime.fromisoformat(base + tz).astimezone(dt.timezone.utc)


def search(bbox):
    feats = {}
    d = C.START
    while d <= C.END:                                   # one query per ~month keeps each under the page limit
        e = min(d + dt.timedelta(days=30), C.END)
        body = {"collections": ["sentinel-2-l2a"], "bbox": bbox, "limit": 200,
                "datetime": f"{d}T00:00:00Z/{e}T23:59:59Z",
                "query": {"eo:cloud_cover": {"lt": C.SCENE_CLOUD_MAX}}}
        r = requests.post(STAC, json=body, timeout=60)
        r.raise_for_status()
        for f in r.json()["features"]:
            feats[f["id"]] = f
        d = e + dt.timedelta(days=1)
    return list(feats.values())


def by_day(feats):
    days = {}
    for f in feats:
        p = f["properties"]
        t = parse_utc(p["datetime"])
        tile = p.get("grid:code", f["id"]).replace("MGRS-", "")
        cur = days.setdefault(t.date(), {})
        if tile not in cur or p.get("updated", "") > cur[tile]["f"]["properties"].get("updated", ""):
            cur[tile] = {"f": f, "t": t}
    return days


# ----------------------------------- USGS ----------------------------------
def usgs_from_api(site, param):
    url = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items"
    params = {"monitoring_location_id": site, "parameter_code": param,
              "time": f"{C.START}T00:00:00Z/{C.END}T23:59:59Z", "f": "json", "limit": 10000}
    out = []
    while url:
        r = requests.get(url, params=params, timeout=90)
        r.raise_for_status()
        j = r.json()
        for ft in j.get("features", []):
            pr = ft["properties"]
            try:
                out.append((parse_utc(pr["time"]), float(pr["value"])))
            except (KeyError, TypeError, ValueError):
                continue
        url = next((l["href"] for l in j.get("links", []) if l.get("rel") == "next"), None)
        params = None
    return out


def usgs_from_csv(path):
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        tcol = next(c for c in rd.fieldnames if "time" in c.lower() or "date" in c.lower())
        vcol = next(c for c in rd.fieldnames if c.lower() in ("value", "turbidity") or "63680" in c)
        for row in rd:
            try:
                out.append((parse_utc(row[tcol]), float(row[vcol])))
            except (ValueError, TypeError):
                continue
    return out


def get_usgs(site, param):
    try:
        data = usgs_from_api(site, param)
        if data:
            return sorted(data)
        print("  USGS API returned no rows.")
    except Exception as e:
        print("  USGS API failed:", e)
    if C.USGS_CSV and os.path.exists(C.USGS_CSV):
        return sorted(usgs_from_csv(C.USGS_CSV))
    sys.exit("No USGS turbidity data. Download the station's turbidity CSV and set USGS_CSV in ndti_config.py.")


def window_stats(overpass, ts, vals):
    o = overpass.timestamp()
    gap = np.abs(ts - o)
    near = int(np.argmin(gap))
    inside = vals[gap <= C.FNU_WINDOW_MIN * 60]
    return dict(n_readings=int(inside.size),
                turbidity_fnu=round(float(np.median(inside)), 2) if inside.size else "",
                fnu_min=round(float(inside.min()), 2) if inside.size else "",
                fnu_max=round(float(inside.max()), 2) if inside.size else "",
                nearest_fnu=float(vals[near]), minutes_from_overpass=round(float(gap[near]) / 60))


def main():
    areas = C.selected_areas(sys.argv[1:])
    scene_rows, items, cand = [], {}, []
    usgs_cache = {}
    for key, cfg in areas.items():
        mask = os.path.join(C.area_dir(key), "water_mask.tif")
        if not os.path.exists(mask):
            print(f"== {key}: no water_mask.tif yet, run prep_areas.py first")
            continue
        info = core.grid_info(mask)
        print(f"== {key}: searching bbox {[round(x, 3) for x in info['bbox']]}")
        days = by_day(search(info["bbox"]))
        items[key] = {}
        st = cfg.get("station")
        if st:
            k = (st["site"], st["param"])
            if k not in usgs_cache:
                usgs_cache[k] = get_usgs(*k)
                u = usgs_cache[k]
                print(f"  USGS {st['site']}: {len(u)} readings, {u[0][0]:%Y-%m-%d} to {u[-1][0]:%Y-%m-%d}")
            u = usgs_cache[k]
            ts = np.array([t.timestamp() for t, _ in u])
            vals = np.array([v for _, v in u])
        for day, tiles in sorted(days.items()):
            overpass = min(v["t"] for v in tiles.values())
            clouds = [v["f"]["properties"]["eo:cloud_cover"] for v in tiles.values()]
            row = dict(area=key, date=day.isoformat(), overpass_utc=overpass.strftime("%H:%M"),
                       tiles="+".join(sorted(tiles)), n_tiles=len(tiles), max_cloud_pct=round(max(clouds)))
            scene_rows.append(row)
            items[key][day.isoformat()] = [
                {"id": v["f"]["id"], "tile": tl, "green": v["f"]["assets"]["green"]["href"],
                 "red": v["f"]["assets"]["red"]["href"], "scl": v["f"]["assets"]["scl"]["href"]}
                for tl, v in sorted(tiles.items())]
            if st:
                cand.append({**row, **window_stats(overpass, ts, vals)})
        print(f"  {len(days)} dates")

    out = C.OUT
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "scene_dates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scene_rows[0].keys()))
        w.writeheader()
        w.writerows(scene_rows)
    with open(os.path.join(out, "scene_items.json"), "w") as f:
        json.dump(items, f)
    if cand:
        with open(os.path.join(out, "candidate_scenes.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cand[0].keys()))
            w.writeheader()
            w.writerows(cand)
        ok = [r for r in cand if r["n_readings"] >= C.MIN_READINGS]
        print(f"\n{len(ok)} of {len(cand)} station dates have >= {C.MIN_READINGS} turbidity readings within "
              f"+/-{C.FNU_WINDOW_MIN} min of the overpass")
        print("date        cloud  n   FNU(median)  min-max")
        for r in cand:
            if r["n_readings"] >= C.MIN_READINGS:
                print(f"{r['date']}  {r['max_cloud_pct']:>4}%  {r['n_readings']:>2}  {r['turbidity_fnu']:>8}     "
                      f"{r['fnu_min']}-{r['fnu_max']}")
    print("\nWrote scene_dates.csv, scene_items.json" + (", candidate_scenes.csv" if cand else "") + " to", out)


if __name__ == "__main__":
    main()
