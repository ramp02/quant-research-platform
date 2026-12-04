"""Draws docs/lob_signal.png and docs/lob_models.png from the tables scripts/lob_study.py writes.

    python scripts/plot_lob.py docs
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

folder = sys.argv[1]
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
HORIZON_COLOURS = {1.0: BLUE, 5.0: ORANGE, 30.0: AQUA}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def tidy(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)


def caption(fig, text):
    fig.text(0.01, 0.015, text, color=MUTED, fontsize=8)


def title(ax, text):
    ax.set_title(text, loc="left", color=TEXT, fontsize=10, pad=8)


# ------------------------------------------------------------------ the order book's signal

buckets = pd.read_csv(os.path.join(folder, "lob_buckets.csv"))
ic = pd.read_csv(os.path.join(folder, "lob_ic.csv"))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), dpi=150, gridspec_kw={"width_ratios": [1, 1.15]})
fig.patch.set_facecolor("white")

ax = axes[0]
for h in (1.0, 5.0):
    rows = buckets[(buckets["feature"] == "imbalance_1") & (buckets["horizon_s"] == h)].sort_values("mean")
    colour = HORIZON_COLOURS[h]
    ax.errorbar(rows["mean"], rows["label"], yerr=1.96 * rows["error"], color=colour, linewidth=2, marker="o",
                markersize=5, capsize=0, elinewidth=1.2, markeredgecolor="white", markeredgewidth=1,
                label=f"{h:g} s ahead")
    last = rows.iloc[-1]
    ax.annotate(f"{h:g} s", xy=(last["mean"], last["label"]), xytext=(6, 0), textcoords="offset points",
                va="center", color=TEXT, fontsize=8)
ax.axhline(0, color=AXIS, linewidth=1)
ax.set_xlabel("Imbalance at the best quotes, (bid size - ask size) / (bid size + ask size)", color=MUTED)
ax.set_ylabel("Average change in the mid, bps", color=MUTED)
ax.set_xlim(-1.05, 1.2)
title(ax, "The mid follows the bigger queue")
tidy(ax)

ax = axes[1]
top = (ic[ic["horizon_s"] == 1.0].assign(strength=lambda d: d["t"].abs()).sort_values("strength", ascending=False)
       .head(10)["feature"].tolist())
for k, h in enumerate((1.0, 5.0, 30.0)):
    rows = ic[ic["horizon_s"] == h].set_index("feature").reindex(top)
    y = np.arange(len(top)) + (k - 1) * 0.22
    strong = rows["t"].abs().to_numpy() >= 3
    colour = HORIZON_COLOURS[h]
    ax.scatter(rows["ic"].to_numpy()[strong], y[strong], s=36, color=colour, edgecolor="white", linewidth=1, zorder=3)
    ax.scatter(rows["ic"].to_numpy()[~strong], y[~strong], s=36, facecolor="white", edgecolor=colour, linewidth=1.5,
               zorder=3)
ax.axvline(0, color=AXIS, linewidth=1)
ax.set_yticks(range(len(top)))
ax.set_yticklabels(top, color=TEXT)
ax.set_ylim(len(top) - 0.5, -0.6)
ax.set_xlabel("Information coefficient (filled: |t| of 3 or more)", color=MUTED)
title(ax, "Each feature against the mid's next move")
tidy(ax, "x")
handles = [Line2D([], [], marker="o", linestyle="", markersize=7, color=HORIZON_COLOURS[h], label=f"{h:g} s ahead")
           for h in (1.0, 5.0, 30.0)]
ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8)
caption(fig, "One hour recorded from the exchange, features every 100 ms. Error bars: 95% intervals that treat "
             "overlapping rows as independent, so too narrow.")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(folder, "lob_signal.png"), facecolor="white")

# ------------------------------------------------------------------ models, and what trading them would cost

models = pd.read_csv(os.path.join(folder, "lob_models.csv"))
edge = pd.read_csv(os.path.join(folder, "lob_edge.csv"))
order = ["imbalance", "microprice", "ridge", "lightgbm", "mlp"]
names = {"imbalance": "imbalance (no learning)", "microprice": "microprice (no learning)", "ridge": "ridge",
         "lightgbm": "LightGBM", "mlp": "neural network"}
short = {"imbalance": "imbalance", "microprice": "microprice", "ridge": "ridge", "lightgbm": "LightGBM", "mlp": "MLP"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), dpi=150, gridspec_kw={"width_ratios": [1, 1]})
fig.patch.set_facecolor("white")

ax = axes[0]
height = 0.36
for k, h in enumerate((1.0, 5.0)):
    rows = models[models["horizon_s"] == h].set_index("model").reindex(order)
    y = np.arange(len(order)) + (k - 0.5) * height
    half = 1.96 * (rows["ic"] / rows["ic_t"]).abs()
    ax.barh(y, rows["ic"], height=height * 0.9, color=HORIZON_COLOURS[h], label=f"{h:g} s ahead")
    ax.errorbar(rows["ic"], y, xerr=half, fmt="none", ecolor=TEXT, elinewidth=1, capsize=0)
    for yi, v, e in zip(y, rows["ic"], half):
        ax.annotate(f"{v:+.3f}", xy=(v + e if v >= 0 else v - e, yi), xytext=(4 if v >= 0 else -4, 0),
                    textcoords="offset points", ha="left" if v >= 0 else "right", va="center", color=TEXT, fontsize=8)
ax.axvline(0, color=AXIS, linewidth=1)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([names[m] for m in order], color=TEXT)
ax.set_ylim(len(order) - 0.5, -0.6)
span = (models["ic"].abs() + 1.96 * (models["ic"] / models["ic_t"]).abs()).max()
ax.set_xlim(min(0, models["ic"].min()) - 0.35 * span, 1.35 * span)
ax.set_xlabel("Out-of-sample information coefficient, 95% interval", color=MUTED)
ax.legend(loc="upper right", frameon=False, fontsize=8)
title(ax, "Walk-forward, retrained every 5 minutes")
tidy(ax, "x")

ax = axes[1]
best = models[models["horizon_s"] == 5.0].sort_values("ic_t", ascending=False)["model"].iloc[0]
rows = edge[(edge["horizon_s"] == 5.0) & (edge["model"] == best)]
x = np.arange(len(rows))
ax.bar(x, rows["gross_bps"], width=0.6, color=ORANGE, label="the mid's move in the predicted direction")
ax.plot(x, rows["spread_bps"], color=TEXT, linewidth=2, marker="o", markersize=5, markeredgecolor="white",
        label="the spread: buying at the ask, selling at the bid")
top_value = max(rows["spread_bps"].max(), rows["gross_bps"].max())
for xi, (g, s) in enumerate(zip(rows["gross_bps"], rows["spread_bps"])):
    if 0 < s - g < 0.1 * top_value:              # the spread line would run through a label above the bar
        ax.annotate(f"{g:+.2f}", xy=(xi, g), xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                    color=TEXT, fontsize=8)
    else:
        ax.annotate(f"{g:+.2f}", xy=(xi, g), xytext=(0, 4 if g >= 0 else -10), textcoords="offset points",
                    ha="center", color=TEXT, fontsize=8)
ax.axhline(0, color=AXIS, linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels([f"top {t}" if t != "100%" else "all" for t in rows["top"]], color=TEXT)
ax.set_ylim(min(0, rows["gross_bps"].min()) * 1.4 - 0.05 * top_value, top_value * 1.45)
ax.set_ylabel("bps per round trip", color=MUTED)
ax.set_xlabel(f"Rows by the strength of the prediction ({short[best]}, 5 s ahead)", color=MUTED)
ax.legend(loc="upper left", frameon=False, fontsize=8)
title(ax, "The predicted move against the cost of trading it")
tidy(ax, "y")
caption(fig, "Predictions are out of sample: every fold's model saw only labels that were final before it predicted.")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(folder, "lob_models.png"), facecolor="white")
print("wrote lob_signal.png and lob_models.png")
