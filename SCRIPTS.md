# Lower Snake NDTI pipeline: what each script does

Run everything with ArcGIS Pro's Python from the folder that holds `ndti_config.py`.
Each script accepts optional area names, e.g. `python prep_areas.py LittleGoose`.

| Step | Script | Needs | What it does | Main outputs (under `OUT`) |
|---|---|---|---|---|
| – | `ndti_config.py` | – | All paths, dams, dates, thresholds, quality exclusions. Edit settings **here only**. | – |
| – | `ndti_core.py` | numpy (+GDAL for I/O) | Shared helpers: NDTI math, cloud-mask buffer, reach stats, Spearman, weekly bootstrap, raster read/write. | – |
| 1 | `prep_areas.py` | arcpy + Spatial Analyst | Builds each dam's fixed water mask and reach-ID raster from the water raster, reach polygons, bound and erase polygons. | `<Area>/water_mask.tif`, `reach_id.tif`, `reach_key.csv`, `prep_check.png` |
| 2 | `find_scenes.py` | requests | Searches Sentinel-2 L2A (Earth Search STAC) per dam and pairs dates with USGS FNU at the Lower Granite station. | `scene_dates.csv`, `scene_items.json`, `candidate_scenes.csv` |
| 3 | `download_scenes.py` | GDAL | Clips B03/B04/SCL onto each dam's grid; skips very cloudy dates. | `scenes/<Area>/YYYYMMDD/*.tif`, `download_log.csv` |
| 4 | `ndti_timeseries.py` | GDAL | Computes cloud-masked NDTI per date, summarizes by reach and ALL (plus the forebay patch at Lower Granite), flags low coverage. **This is the master CSV every later step reads.** | `ndti_by_reach.csv`, `<Area>/ndti_rasters/*.tif`, quick-look plots |
| 5 | `analyze_ndti_gradients.py` | CSV only | Matched-date gradients per dam and across dams, paired differences with weekly bootstrap intervals, coverage sensitivity. | `matched_gradients/*` |
| 6 | `ndti_vs_fnu.py` | CSV only | NDTI vs USGS FNU scatter and Spearman rho (Lower Granite only). | `LowerGranite/ndti_vs_fnu.png`, `forebay_patch_vs_fnu.png`, `ndti_fnu_statistics.csv` |
| 7 | `plot_ndti_results.py` | CSV only | Clean time-series and coverage heat-map figures per dam and for all dams. | `readable_plots/*` |
| 8 | `make_maps.py` | GDAL + arcpy (reach outlines) | Per-date NDTI maps and small-multiple pages, one shared color scale. | `<Area>/maps/*` |
| 9 | `make_report_figures.py` | GDAL (no arcpy) | **New.** Four-panel page of mean NDTI per dam (composite of accepted dates) plus a matching four-panel gradient page with FNU at Lower Granite. | `report/four_dam_mean_ndti_map.png`, `four_dam_gradient_charts.png`, `<Area>_mean_ndti.tif`, `<Area>_n_obs.tif`, `composite_summary.csv` |

Quick run after the data is already downloaded:

```
python ndti_timeseries.py
python analyze_ndti_gradients.py
python ndti_vs_fnu.py LowerGranite
python plot_ndti_results.py
python make_maps.py
python make_report_figures.py
```

Removed: `analyze_gradients.py` was an identical copy of `analyze_ndti_gradients.py` (only line endings differed).
