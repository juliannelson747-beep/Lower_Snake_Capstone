"""Plot existing ndti_by_reach.csv. Run with ArcGIS Pro Python beside ndti_config.py.
No raster processing or changes to analysis values. Outputs go in output/readable_plots.
"""
import csv
import datetime as dt
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

import ndti_config as C

ORDER = ["Upper", "Dam Upper", "Dam Lower", "Lower"]
COLORS = ["#2878A0", "#C77C16", "#368568", "#B74A50"]


def number(row, field):
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError):
        return np.nan


def excluded(row):
    return (
        str(row.get("quality_excluded", "")).lower() == "true"
        or bool(getattr(C, "QUALITY_EXCLUSIONS", {}).get(row["area"], {}).get(row["date"]))
    )


def accepted(row):
    return (
        not excluded(row)
        and str(row.get("low_coverage", "")).lower() == "false"
        and number(row, "coverage_pct") >= C.LOW_COVERAGE_PCT
        and np.isfinite(number(row, "median_ndti"))
    )


def date_axis(ax):
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def clean_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(path)


def time_panels(path, groups, limits, title):
    """One series per panel; markers show observations without interpolating gaps."""
    fig, axes = plt.subplots(len(groups), 1, sharex=True, sharey=True,
                             figsize=(10, 2.0 * len(groups) + 1), squeeze=False)
    for ax, (label, rows, color) in zip(axes[:, 0], groups):
        good = sorted((r for r in rows if accepted(r)), key=lambda r: r["date"])
        ax.scatter([dt.date.fromisoformat(r["date"]) for r in good],
                   [number(r, "median_ndti") for r in good],
                   color=color, s=28, edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_title(f"{label}   ·   {len(good)} usable dates", loc="left", fontsize=10)
        ax.set_ylim(limits)
        if not good:
            ax.text(0.5, 0.5, "No usable observations", transform=ax.transAxes, ha="center")
        clean_axis(ax)
    date_axis(axes[-1, 0])
    axes[-1, 0].set_xlabel("Acquisition date")
    fig.supylabel("Median NDTI", x=0.02)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0.04, 0.01, 1, 0.96))
    save(fig, path)


def coverage_plot(path, groups, title):
    """Categorical columns preserve exact acquisition dates, with missing dates blank."""
    dates = sorted({r["date"] for _, rows, _ in groups for r in rows})
    if not dates:
        return
    matrix = np.full((len(groups), len(dates)), np.nan)
    review = []
    lookup = {date: i for i, date in enumerate(dates)}
    for y, (_, rows, _) in enumerate(groups):
        for row in rows:
            x = lookup[row["date"]]
            matrix[y, x] = number(row, "coverage_pct")
            if excluded(row):
                review.append((x, y))
    # Coverage classes expose the analysis threshold directly.
    threshold = C.LOW_COVERAGE_PCT
    boundaries = sorted(set([0, 25, 50, threshold, 100.001]))
    colors = ["#F4D5D2", "#EAC58A", "#EAE4C9", "#55977A"]
    cmap = ListedColormap(colors[:len(boundaries) - 1])
    cmap.set_bad("#F2F2F2")
    norm = BoundaryNorm(boundaries, cmap.N)
    fig, ax = plt.subplots(figsize=(max(10, len(dates) * 0.23), 4.8))
    ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm, aspect="auto",
              interpolation="nearest")
    if review:
        x, y = zip(*review)
        ax.scatter(x, y, marker="x", color="black", s=32, linewidths=1.2)
    ax.set_yticks(range(len(groups)), [label for label, _, _ in groups])
    ax.set_xticks(range(len(dates)),
                  [dt.date.fromisoformat(d).strftime("%b %d") for d in dates],
                  rotation=90, fontsize=7)
    ax.set_title(title, loc="left", pad=12)
    ax.set_xlabel("Acquisition date · each column is one observed date, equally spaced")
    handles = []
    for i in range(len(boundaries) - 1):
        lo, hi = boundaries[i], min(boundaries[i + 1], 100)
        handles.append(Patch(facecolor=colors[i], label=f"{lo:g}–{hi:g}%"))
    handles.append(Patch(facecolor="#F2F2F2", label="No record"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.065),
               ncol=len(handles), frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.86, bottom=0.43)
    fig.text(0.01, 0.01, f"Usable coverage ≥ {threshold}% after cloud and band screening. × = excluded by visual review.",
             fontsize=8)
    save(fig, path)


def main():
    with open(Path(C.OUT) / "ndti_by_reach.csv", newline="") as source:
        rows = list(csv.DictReader(source))
    values = [number(r, "median_ndti") for r in rows if accepted(r)]
    if not values:
        raise SystemExit("No usable observations found in the CSV.")
    lo, hi = min(values), max(values)
    padding = max((hi - lo) * 0.08, 0.03)
    limits = (lo - padding, hi + padding)
    destination = Path(C.OUT) / "readable_plots"
    destination.mkdir(parents=True, exist_ok=True)
    groups = []
    for i, (key, config) in enumerate(C.AREAS.items()):
        mine = [r for r in rows if r["area"] == key]
        if not mine:
            continue
        reach_groups = [(name, [r for r in mine if r["reach"] == name], COLORS[j])
                        for j, name in enumerate(ORDER)
                        if any(r["reach"] == name for r in mine)]
        time_panels(destination / f"{key}_reach_timeseries.png", reach_groups, limits,
                    f"{config['title']} · NDTI by reach")
        coverage_plot(destination / f"{key}_coverage.png", reach_groups,
                      f"{config['title']} · valid water-pixel coverage")
        groups.append((config["title"], [r for r in mine if r["reach"] == "ALL"], COLORS[i % 4]))
    time_panels(destination / "dam_comparison_panels.png", groups, limits,
                "Lower Snake River · whole-area median NDTI")
    coverage_plot(destination / "dam_coverage.png", groups,
                  "Lower Snake River · whole-area valid water-pixel coverage")


if __name__ == "__main__":
    main()
