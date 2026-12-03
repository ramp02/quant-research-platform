"""Draws docs/validation.png and docs/models.png from the tables scripts/model_study.py writes.

    python scripts/plot_models.py docs
"""
import os
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

folder = sys.argv[1]
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def tidy(ax, axis="x"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)


def caption(fig, text):
    fig.text(0.01, 0.015, text, color=MUTED, fontsize=8)


# ------------------------------------------------------------------ the same model, four validations

table = pd.read_csv(os.path.join(folder, "model_validation.csv"))
schemes = ["shuffled k-fold", "k-fold by date", "purged k-fold", "walk-forward"]
variants = [("LightGBM", BLUE, "LightGBM as used"), ("LightGBM free to memorise", ORANGE, "LightGBM free to memorise")]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), dpi=150, sharey=True)
fig.patch.set_facecolor("white")
height = 0.36
for ax, column, title, fmt in [(axes[0], "ic", "Out-of-sample information coefficient", "{:+.3f}"),
                               (axes[1], "sharpe", "Backtest Sharpe ratio after costs", "{:+.2f}")]:
    for k, (variant, colour, _) in enumerate(variants):
        rows = table[table["model"] == variant].set_index("scheme").reindex(schemes)
        y = [i + (k - 0.5) * height for i in range(len(schemes))]
        values = rows[column].to_numpy()
        ax.barh(y, values, height=height * 0.92, color=colour)
        span = max(abs(table[column].max()), abs(table[column].min()))
        for yi, v in zip(y, values):
            ax.annotate(fmt.format(v), xy=(v, yi), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", color=TEXT, fontsize=8)
        ax.set_xlim(min(0, table[column].min()) - 0.25 * span, table[column].max() + 0.3 * span)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_title(title, loc="left", color=TEXT, fontsize=10, pad=8)
    tidy(ax)
axes[0].set_yticks(range(len(schemes)))
axes[0].set_yticklabels(schemes, color=TEXT)
axes[0].invert_yaxis()
handles = [Line2D([], [], marker="s", linestyle="", markersize=8, color=colour, label=label)
           for _, colour, label in variants]
fig.legend(handles=handles, frameon=False, loc="upper right", ncol=2, labelcolor=TEXT, fontsize=8,
           bbox_to_anchor=(0.99, 1.0))
caption(fig, "21-day market-neutral returns of 24 large caps. Backtests: 6 long and 6 short, monthly, with every cost, "
        "over the same\nyears for all four. Only walk-forward trains strictly on the past; shuffled k-fold also "
        "trains on labels overlapping the test rows.")
fig.tight_layout(rect=(0, 0.1, 1, 0.94))
fig.savefig(os.path.join(folder, "validation.png"), facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ models against the baselines

results = pd.read_csv(os.path.join(folder, "model_results.csv"))
models = results[results["book"] != "baseline"]
order = models.drop_duplicates("model").sort_values("ic")["model"].tolist()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150, sharey=True)
fig.patch.set_facecolor("white")

ax = axes[0]
first = models.drop_duplicates("model").set_index("model").reindex(order)
error = 1.96 * (first["ic"] / first["ic_t"]).abs()       # Newey-West standard error, from the t-statistic
for i, (name, row) in enumerate(first.iterrows()):
    ax.plot([row["ic"] - error[name], row["ic"] + error[name]], [i, i], color=AXIS, linewidth=2)
    ax.plot(row["ic"], i, "o", color=BLUE, markersize=7, markeredgecolor="white")
    ax.annotate(f"{row['ic']:+.3f}  (t {row['ic_t']:.1f})", xy=(row["ic"] + error[name], i), xytext=(5, 0),
                textcoords="offset points", va="center", color=TEXT, fontsize=8)
ax.axvline(0, color=AXIS, linewidth=1)
ax.set_xlim(-0.03, 0.095)
ax.set_ylim(-0.5, len(order) - 0.05)                     # room above the top row for the baselines' names
ax.set_title("Out-of-sample IC, with 95% interval", loc="left", color=TEXT, fontsize=10, pad=8)
tidy(ax)
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, color=TEXT)

ax = axes[1]
baselines = results[results["book"] == "baseline"].set_index("model")["sharpe"]
for name, value in baselines.items():
    ax.axvline(value, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(name.split(",")[0], xy=(value, len(order) - 0.45), xytext=(-3, 0), textcoords="offset points",
                color=MUTED, fontsize=7.5, va="bottom", ha="right")
for book, colour in (("long only", BLUE), ("long-short", ORANGE)):
    rows = models[models["book"] == book].set_index("model").reindex(order)
    ax.plot(rows["sharpe"], range(len(order)), "o", color=colour, markersize=7, markeredgecolor="white",
            label=f"{book}, after costs")
ax.axvline(0, color=AXIS, linewidth=1)
ax.set_title("Backtest Sharpe ratio, monthly rebalancing", loc="left", color=TEXT, fontsize=10, pad=8)
tidy(ax)
fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2, labelcolor=TEXT, fontsize=8,
           bbox_to_anchor=(0.99, 1.0))
caption(fig, "Walk-forward from 2006: retrained every year on the labels known by then. Dashed lines: the baselines' "
        "Sharpe ratios over the same\nyears. Long only: the 6 top-ranked stocks; long-short: also short the 6 "
        "bottom-ranked, dollar-neutral.")
fig.tight_layout(rect=(0, 0.1, 1, 0.93))
fig.savefig(os.path.join(folder, "models.png"), facecolor="white")
print(f"wrote {folder}/validation.png and {folder}/models.png")
