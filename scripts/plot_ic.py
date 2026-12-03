"""Draws docs/feature_ic.png from the IC tables ``quantlab features ic --csv`` writes.

    quantlab features ic --label demeaned --horizon 5  --csv docs/ic_demeaned_5.csv
    quantlab features ic --label demeaned --horizon 21 --csv docs/ic_demeaned_21.csv
    python scripts/plot_ic.py docs docs/feature_ic.png
"""
import os
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
COLOR, TEXT, MUTED, GRID = "#257de0", "#1f1f1f", "#6b6b6b", "#e6e6e6"
CALENDAR = {"day_of_week", "month", "days_to_month_end"}


def load(h):
    t = pd.read_csv(os.path.join(src, f"ic_demeaned_{h}.csv"))
    # ranks of a feature have the same rank IC as the feature, and calendar features are the same
    # for every stock on a date, so neither adds a row here
    t = t[~t["feature"].str.endswith("_csr") & ~t["feature"].isin(CALENDAR)]
    t["half_width"] = 1.96 * (t["mean_ic"] / t["t_stat"]).abs()
    return t.set_index("feature")


panels = [("5-day labels", load(5)), ("21-day labels", load(21))]
order = panels[1][1]["mean_ic"].sort_values().index
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, axes = plt.subplots(1, 2, figsize=(11, 7.6), dpi=150, sharey=True)
fig.patch.set_facecolor("white")
for ax, (title, t) in zip(axes, panels):
    t = t.loc[order]
    y = range(len(t))
    significant = (t["t_stat"].abs() > 1.96).to_numpy()
    ax.hlines(y, t["mean_ic"] - t["half_width"], t["mean_ic"] + t["half_width"], color=COLOR, linewidth=2)
    ax.scatter(t["mean_ic"][significant], [i for i, s in zip(y, significant) if s], s=40, color=COLOR, zorder=3,
               edgecolors="white", linewidths=1.5, label="interval excludes zero")
    ax.scatter(t["mean_ic"][~significant], [i for i, s in zip(y, significant) if not s], s=40, color="white",
               edgecolors=COLOR, linewidths=1.5, zorder=3, label="interval includes zero")
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, pad=10)
    ax.set_xlabel("mean daily rank IC with 95% interval", color=MUTED)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_yticks(list(y))
    ax.set_yticklabels(t.index, color=TEXT)
    ax.set_xlim(-0.07, 0.1)
axes[1].legend(frameon=False, loc="lower right", labelcolor=TEXT)
fig.text(0.01, 0.012, "Spearman correlation across 24 US large caps each day, 2001 to 2026, with returns from the next "
         "open, minus the day's average. Intervals use Newey-West errors\nfor the overlapping labels. The universe is "
         "today's large caps, so it is survivorship biased: read the volatility rows as that bias, not as an edge.",
         color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(out, facecolor="white")
print(f"wrote {out}")
