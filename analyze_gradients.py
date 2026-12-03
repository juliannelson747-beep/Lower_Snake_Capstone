"""Matched-date spatial NDTI comparisons. Run beside ndti_config.py.
Uses existing CSV only. Each date receives equal weight.
Spatial fits use equally spaced section positions, not river distance.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ndti_config as C
import ndti_core as core

REACHES = ["Upper", "Dam Upper", "Dam Lower", "Lower"]
DAMS = ["LowerGranite", "LittleGoose", "LowerMonumental", "IceHarbor"]


def usable(row):
    try:
        value = float(row["median_ndti"])
        coverage = float(row["coverage_pct"])
    except (ValueError, TypeError):
        return False
    reason = getattr(C, "QUALITY_EXCLUSIONS", {}).get(row["area"], {}).get(row["date"])
    return (np.isfinite(value) and coverage >= C.LOW_COVERAGE_PCT
            and row.get("low_coverage", "").lower() == "false"
            and row.get("quality_excluded", "").lower() != "true" and not reason)


def paired_matrix(rows, labels, label_field):
    dates = {}
    for row in rows:
        label = row[label_field]
        if label not in labels or not usable(row):
            continue
        observations = dates.setdefault(row["date"], {})
        if label in observations:
            raise ValueError(f"Duplicate {label} on {row['date']}")
        observations[label] = float(row["median_ndti"])
    common = sorted(d for d, values in dates.items() if all(label in values for label in labels))
    return common, np.array([[dates[d][label] for label in labels] for d in common],
                            dtype=float).reshape(-1, len(labels))


def analyze(path, title, dates, matrix, labels):
    if not dates:
        print(f"{title}: no dates pass quality checks at every section; skipped")
        return [], []
    n = len(dates)
    x = np.arange(len(labels))
    means = matrix.mean(axis=0)
    slope, intercept = np.polyfit(x, means, 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    for values in matrix:
        ax.plot(x, values, color="#A8B3BA", alpha=0.35, linewidth=0.7)
    ax.plot(x, means, color="#176B83", marker="o", linewidth=2, label="Mean across matched dates")
    ax.plot(x, intercept + slope * x, color="#B46623", linestyle="--", linewidth=2,
            label=f"Linear fit · slope {slope:+.3f} NDTI per section")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Median NDTI within section")
    ax.set_xlabel("Upstream → downstream · equally spaced section positions")
    ax.set_title(f"{title}\n{n} dates usable at every section", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9")
    ax.legend(frameon=False, fontsize=9)
    fig.text(0.02, 0.01, "Gray lines = individual dates. Spatial slope is descriptive; sections are not equally distant.",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)
    comparisons = [(i, i + 1) for i in range(len(labels) - 1)] + [(0, len(labels) - 1)]
    summary, paired = [], []
    for left, right in comparisons:
        delta = matrix[:, right] - matrix[:, left]
        ci_lo, ci_hi, weeks = core.weekly_bootstrap_ci(dates, delta, np.median)
        summary.append(dict(
            comparison=title, upstream=labels[left], downstream=labels[right], n_dates=n,
            occupied_weeks=weeks, median_ci_low=ci_lo, median_ci_high=ci_hi,
            ci_method="Exploratory ISO-week cluster bootstrap",
            mean_difference=float(delta.mean()), median_difference=float(np.median(delta)),
            p25_difference=float(np.percentile(delta, 25)),
            p75_difference=float(np.percentile(delta, 75)),
            dates_decreasing=int((delta < 0).sum()), dates_increasing=int((delta > 0).sum()),
            dates_equal=int((delta == 0).sum()), percent_decreasing=float(100 * (delta < 0).mean()),
            spatial_fit_slope=float(slope),
        ))
        for date, before, after, change in zip(dates, matrix[:, left], matrix[:, right], delta):
            paired.append(dict(comparison=title, date=date, upstream=labels[left],
                               downstream=labels[right], upstream_ndti=before,
                               downstream_ndti=after, difference=change))
    print(f"{title}: {n} common dates; slope {slope:+.4f} NDTI per section")
    return summary, paired


def difference_figure(path, summaries):
    """Show paired-date medians and intervals, retaining dates as the sampling units."""
    local = [r for r in summaries if r["comparison"] != "Four-dam comparison"]
    transitions = [("Upper", "Dam Upper"), ("Dam Upper", "Dam Lower"), ("Dam Lower", "Lower")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True, sharex=True)
    titles = [C.AREAS[k]["title"] for k in DAMS]
    for ax, (before, after) in zip(axes, transitions):
        for y, title in enumerate(titles):
            row = next((r for r in local if r["comparison"] == title
                        and r["upstream"] == before and r["downstream"] == after), None)
            if row is None:
                continue
            center = row["median_difference"]
            lo, hi = row["median_ci_low"], row["median_ci_high"]
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [y, y], color="#176B83", linewidth=2)
                marker = "o"
            else:
                marker = "D"
            ax.scatter([center], [y], color="#176B83", marker=marker, zorder=3)
            ax.annotate(f"n={row['n_dates']}", (center, y), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.axvline(0, color="0.5", linestyle="--", linewidth=1)
        ax.set_title(f"{before} → {after}", fontsize=11)
        ax.set_xlabel("Downstream minus upstream NDTI")
        ax.set_yticks(range(len(titles)), titles)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("Matched-date differences by dam", fontsize=14)
    fig.text(0.02, 0.015,
             "Points = median differences; bars = exploratory 95% weekly bootstrap intervals. "
             "Diamonds = fewer than six weeks; interval unavailable.",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    with open(Path(C.OUT) / "ndti_by_reach.csv", newline="") as source:
        rows = list(csv.DictReader(source))
    out = Path(C.OUT) / "matched_gradients"
    out.mkdir(parents=True, exist_ok=True)
    summaries, pairs = [], []
    for key in DAMS:
        mine = [r for r in rows if r["area"] == key and r["reach"] in REACHES]
        dates, matrix = paired_matrix(mine, REACHES, "reach")
        summary, detail = analyze(out / f"{key}_matched_gradient.png",
                                  C.AREAS[key]["title"], dates, matrix, REACHES)
        summaries.extend(summary)
        pairs.extend(detail)
    mine = [r for r in rows if r["reach"] == "ALL" and r["area"] in DAMS]
    dates, matrix = paired_matrix(mine, DAMS, "area")
    names = [C.AREAS[key]["title"] for key in DAMS]
    summary, detail = analyze(out / "four_dam_matched_gradient.png",
                              "Four-dam comparison", dates, matrix, names)
    summaries.extend(summary)
    pairs.extend(detail)
    difference_figure(out / "paired_difference_intervals.png", summaries)
    write_csv(out / "gradient_summary.csv", summaries)
    # Sensitivity uses a fixed stricter coverage rule, independent of results.
    sensitivity = []
    for threshold in (80, 90):
        for key in DAMS:
            subset = [dict(r, low_coverage="True") if float(r["coverage_pct"]) < threshold else r
                      for r in rows if r["area"] == key and r["reach"] in REACHES]
            dates, mat = paired_matrix(subset, REACHES, "reach")
            for i in range(3):
                delta = mat[:, i + 1] - mat[:, i]
                sensitivity.append(dict(area=key, minimum_coverage_pct=max(threshold, C.LOW_COVERAGE_PCT),
                                        upstream=REACHES[i], downstream=REACHES[i + 1],
                                        n_dates=len(dates),
                                        median_difference=float(np.median(delta)) if len(delta) else "",
                                        percent_decreasing=float(100 * (delta < 0).mean()) if len(delta) else ""))
    write_csv(out / "coverage_sensitivity.csv", sensitivity)
    write_csv(out / "paired_differences.csv", pairs)
    # Pairwise dam comparisons retain overlap when the four-way intersection is small.
    pairwise = []
    for first, second in zip(DAMS, DAMS[1:]):
        dates, matrix = paired_matrix(mine, [first, second], "area")
        for date, values in zip(dates, matrix):
            pairwise.append(dict(date=date, upstream=first, downstream=second,
                                 upstream_ndti=values[0], downstream_ndti=values[1],
                                 difference=values[1] - values[0]))
    write_csv(out / "adjacent_dam_pairs.csv", pairwise)
    print(f"Saved figures and tables in {out}")


if __name__ == "__main__":
    main()
