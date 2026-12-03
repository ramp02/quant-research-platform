"""Draws docs/backtests.png and docs/sweep.png from the tables scripts/backtest_study.py writes.

    python scripts/plot_backtests.py docs
"""
import math
import os
import sys
from statistics import NormalDist

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

folder = sys.argv[1]
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
EULER_GAMMA = 0.5772156649015329
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def tidy(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)


def caption(fig, text):
    fig.text(0.01, 0.015, text, color=MUTED, fontsize=8)


# ------------------------------------------------------------------ growth of $1

SERIES = [  # column, label, colour, line style
    ("SPY buy and hold", "SPY, buy and hold", BLUE, "-"),
    ("Equal weight, 24 stocks, monthly", "Equal weight, 24 stocks", ORANGE, "-"),
    ("Momentum (mom_12_1), top 6, monthly", "Momentum, top 6", AQUA, "-"),
    ("Weekly reversal, before costs", "Weekly reversal, before costs", YELLOW, "--"),
    ("Weekly reversal (ret_5), 6 long / 6 short", "Weekly reversal, after costs", YELLOW, "-"),
]
equity = pd.read_csv(os.path.join(folder, "backtest_equity.csv"), index_col="date", parse_dates=True)
fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
fig.patch.set_facecolor("white")
for column, label, colour, style in SERIES:
    ax.plot(equity.index, equity[column], color=colour, linestyle=style, linewidth=2, label=label)
ax.set_yscale("log")
ticks = [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
ax.set_yticks(ticks)
ax.set_yticklabels([f"${t:g}" for t in ticks])
ax.minorticks_off()
ax.set_ylim(0.15, 130)
placed = []
for value, label in sorted(((equity[c].iloc[-1], label) for c, label, _, _ in SERIES), reverse=True):
    y = math.log(value)
    while any(abs(y - p) < 0.2 for p in placed):    # keep end labels apart on the log scale
        y -= 0.05
    placed.append(y)
    ax.annotate(f"{label}  ${value:,.2f}" if value < 2 else f"{label}  ${value:,.0f}",
                xy=(equity.index[-1], math.exp(y)), xytext=(6, 0), textcoords="offset points", va="center",
                color=TEXT, fontsize=8)
ax.set_xlim(equity.index[0], equity.index[-1])
ax.set_title(f"Growth of $1 after every cost, {equity.index[0].year} to {equity.index[-1].year}", loc="left",
             color=TEXT, fontsize=11, pad=10)
ax.legend(frameon=False, loc="upper left", labelcolor=TEXT, fontsize=8)
tidy(ax)
caption(fig, "24 US large caps and SPY, $1 million, trading at the next open with commission, half the spread, "
        "square-root market impact,\nborrow fees and a 5% volume cap. The universe is today's large caps, so every "
        "long strategy here is flattered by survivorship.")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(folder, "backtests.png"), facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ the sweep, deflated

grid = pd.read_csv(os.path.join(folder, "backtest_sweep.csv"), index_col="strategy")
ranked = grid.sort_values("sharpe").reset_index()
trials = len(ranked)
per_session = ranked["sharpe"] / math.sqrt(252)
normal = NormalDist()
luck = per_session.std(ddof=1) * math.sqrt(252) * ((1 - EULER_GAMMA) * normal.inv_cdf(1 - 1 / trials)
                                                   + EULER_GAMMA * normal.inv_cdf(1 - 1 / (trials * math.e)))
short_book = ranked["strategy"].str.contains("bottom=") & ~ranked["strategy"].str.contains("bottom=0")
colours = [ORANGE if s else BLUE for s in short_book]

fig, ax = plt.subplots(figsize=(9, 5.0), dpi=150)
fig.patch.set_facecolor("white")
x = range(trials)
ax.vlines(x, ranked["sharpe"], ranked["sharpe_before_costs"], color=AXIS, linewidth=1)
ax.scatter(x, ranked["sharpe_before_costs"], s=22, facecolors="white", edgecolors=colours, linewidths=1.3, zorder=3)
ax.scatter(x, ranked["sharpe"], s=22, color=colours, edgecolors="white", linewidths=0.8, zorder=4)
ax.axhline(0, color=AXIS, linewidth=1)
ax.axhline(luck, color=MUTED, linewidth=1.2, linestyle="--")
ax.annotate(f"the best of {trials} worthless strategies with this spread: {luck:.2f}", xy=(0, luck),
            xytext=(0, 5), textcoords="offset points", color=MUTED, fontsize=8)
best = ranked.iloc[-1]
ax.annotate(f"best: {best['sharpe']:.2f} (long-only 12-1 momentum)\nprobabilistic Sharpe "
            f"{best['probabilistic_sharpe']:.2f}, deflated Sharpe {best['deflated_sharpe']:.2f}",
            xy=(trials - 1, best["sharpe"]), xytext=(trials - 1, luck - 0.08), ha="right", va="top",
            color=TEXT, fontsize=8, arrowprops={"arrowstyle": "-", "color": AXIS, "linewidth": 1})
ax.set_xticks([])
ax.set_xlim(-1, trials)
ax.set_xlabel(f"{trials} rank strategies (10 features, weekly or monthly, either direction), sorted by Sharpe "
              "ratio after costs", color=MUTED)
ax.set_ylabel("annual Sharpe ratio", color=MUTED)
ax.set_title("A parameter sweep, deflated", loc="left", color=TEXT, fontsize=11, pad=10)
handles = [Line2D([], [], marker="o", linestyle="", color=BLUE, label="long only, after costs"),
           Line2D([], [], marker="o", linestyle="", color=ORANGE, label="long-short, after costs"),
           Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=MUTED,
                  label="before costs")]
ax.legend(handles=handles, frameon=False, loc="upper left", labelcolor=TEXT, fontsize=8, bbox_to_anchor=(0, 0.9))
tidy(ax)
caption(fig, "Same data, costs and period as the growth chart. Dashed line: the expected highest Sharpe ratio "
        "among this many strategies if none had\nany skill, given how widely their Sharpe ratios spread "
        "(Bailey and Lopez de Prado). Long-only books share the market's return, which widens the spread.")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(folder, "sweep.png"), facecolor="white")
print(f"wrote {folder}/backtests.png and {folder}/sweep.png")
