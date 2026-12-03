"""
Step 6. NDTI vs measured USGS turbidity, one point per usable date and reach (areas with a station only).

x = median USGS turbidity (FNU) within +/- FNU_WINDOW_MIN minutes of the overpass (needs >= MIN_READINGS readings)
y = median NDTI of the reach, only on dates where that reach is >= LOW_COVERAGE_PCT clear.
Reports Spearman rho with an exploratory ISO-week cluster bootstrap 95% CI. The date rule is fixed by the
settings in ndti_config.py, NOT by looking at the correlation.
Dates close together are not fully independent, so read the CI, not just rho. NDTI is a relative index, not FNU.

Writes <OUT>\\<Area>\\ndti_vs_fnu.png and ndti_vs_fnu.csv
"""
import csv
import datetime as dt
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ndti_config as C
import ndti_core as core


def load(key):
    fnu = {}
    with open(os.path.join(C.OUT, "candidate_scenes.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["area"] != key:
                continue
            try:
                if int(r["n_readings"]) >= C.MIN_READINGS:
                    fnu[dt.date.fromisoformat(r["date"])] = (float(r["turbidity_fnu"]), int(r["n_readings"]))
            except (KeyError, ValueError):
                pass
    pairs = {}
    with open(os.path.join(C.OUT, "ndti_by_reach.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["area"] != key or r["reach"] == "ALL":
                continue
            d = dt.date.fromisoformat(r["date"])
            if d in fnu and r["low_coverage"].lower() == "false" and r.get("quality_excluded", "").lower() != "true" and r["median_ndti"] not in ("", None):
                pairs.setdefault(r["reach"], []).append((d, fnu[d][0], float(r["median_ndti"]), fnu[d][1]))
    return pairs


def analyze(key, cfg):
    pairs = load(key)
    with open(os.path.join(C.area_dir(key), "reach_key.csv"), newline="") as f:
        order = [r["reach"] for r in csv.DictReader(f)]
    if "Forebay patch" not in pairs:
        raise RuntimeError("No usable Forebay patch rows. Run updated ndti_timeseries.py LowerGranite and inspect station_patch_check.png.")
    names = ["Forebay patch"] + [n for n in order if n in pairs]
    if not names:
        print(f"{key}: no usable (date, reach) pairs")
        return
    station = "Forebay patch"
    statistics = []
    adir = C.area_dir(key)
    with open(os.path.join(adir, "ndti_vs_fnu.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reach", "date", "fnu_median_window", "n_readings", "median_ndti"])
        for n in names:
            for d, v, nd, k in sorted(pairs[n]):
                w.writerow([n, d.isoformat(), v, k, nd])
    ncols = 2
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4 * nrows), sharex=True, sharey=True, squeeze=False)
    print(f"{key}: Spearman rho, median NDTI vs USGS FNU (+/-{C.FNU_WINDOW_MIN} min median; reach >= {C.LOW_COVERAGE_PCT}% clear)")
    for ax, n in zip(axes.ravel(), names):
        pts = sorted(pairs[n])
        x = np.array([p[1] for p in pts])
        y = np.array([p[2] for p in pts])
        is_station = n == station
        ax.scatter(x, y, s=55 if is_station else 35, color="#b30000" if is_station else "#4C78A8", zorder=3)
        for d, xv, yv, _ in pts:
            ax.annotate(d.strftime("%m-%d"), (xv, yv), xytext=(4, 4), textcoords="offset points", fontsize=7)
        rho = core.spearman(x, y)
        dates = [str(point[0]) for point in pts]
        lo, hi, weeks = core.weekly_bootstrap_ci(
            dates, np.column_stack([x, y]),
            lambda values: core.spearman(values[:, 0], values[:, 1]))
        statistics.append(dict(reach=n, n_dates=len(pts), occupied_weeks=weeks,
                               rho=rho, ci_low=lo, ci_high=hi, method="ISO-week cluster bootstrap",
                               fnu_min=float(x.min()), fnu_max=float(x.max())))
        if np.isfinite(rho):
            txt = f"n = {len(pts)}, rho = {rho:.2f}"
            if np.isfinite(lo):
                txt += f"\nExploratory 95% weekly CI {lo:.2f} to {hi:.2f}"
            else:
                txt += f"\n{weeks} weeks; interval unavailable"
        else:
            txt = f"n = {len(pts)}, too few or constant values for rho"
        ax.set_title(n + (" (primary sensor comparison)" if is_station else " (reach comparison)"), fontsize=10)
        ax.text(0.03, 0.04, txt, transform=ax.transAxes, fontsize=8, va="bottom")
        ax.grid(color="0.9", lw=0.8, zorder=0)
        print("  " + f"{n:<10} " + txt.replace("\n", "; "))
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("USGS turbidity, median near overpass (FNU)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Median NDTI (relative index)")
    fig.suptitle(f"{cfg['title']}: NDTI vs measured turbidity, one point per clear date", fontsize=12)
    fig.text(0.5, 0.005, "Primary comparison uses the fixed forebay patch. Weekly intervals are exploratory; between-week dependence may remain.",
             ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(os.path.join(adir, "ndti_vs_fnu.png"), dpi=200)
    plt.close(fig)
    with open(os.path.join(adir, "ndti_fnu_statistics.csv"), "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(statistics[0]))
        writer.writeheader()
        writer.writerows(statistics)
    # Dedicated primary panel for report use.
    pts = sorted(pairs["Forebay patch"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter([p[1] for p in pts], [p[2] for p in pts], color="#176B83")
    for date, fnu, ndti, _ in pts:
        ax.annotate(date.strftime("%m-%d"), (fnu, ndti), xytext=(3, 3),
                    textcoords="offset points", fontsize=7)
    primary = statistics[0]
    ax.set(xlabel=f"USGS FNU · median within ±{C.FNU_WINDOW_MIN} minutes of overpass",
           ylabel="Median NDTI · fixed forebay patch",
           title=f"Lower Granite forebay · n = {primary['n_dates']}, rho = {primary['rho']:.2f}")
    ax.grid(color="0.9")
    fig.tight_layout()
    fig.savefig(os.path.join(adir, "forebay_patch_vs_fnu.png"), dpi=220)
    plt.close(fig)


def main():
    done = False
    for key, cfg in C.selected_areas(sys.argv[1:]).items():
        if cfg.get("station"):
            analyze(key, cfg)
            done = True
    if not done:
        print("No selected area has a USGS station, so there is no scatter to make.")


if __name__ == "__main__":
    main()
