"""Draws docs/live_trading.png and docs/live_latency.png from the tables `quantlab live report`
writes with --out.

    python scripts/plot_live.py docs

It reads live_trips.csv, live_paper_trips.csv, live_comparison.csv, live_orders.csv and live_lag.csv
(the run), and live_lag_before.csv (the same report on the smoke run made before the trading thread
was cleared of disk writes, the dashboard and garbage collection, if it is there).
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

folder = sys.argv[1]
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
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


def read(name):
    return pd.read_csv(os.path.join(folder, name))


# ------------------------------------------------------------------ what the strategy made, and where it went

trips, paper_trips, comparison = read("live_trips.csv"), read("live_paper_trips.csv"), read("live_comparison.csv")
start = min(trips["opened"].min(), paper_trips["opened"].min())
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), dpi=150, gridspec_kw={"width_ratios": [1.2, 1]})
fig.patch.set_facecolor("white")

ax = axes[0]
for frame, colour, name, long_name in ((paper_trips, ORANGE, "paper", "paper, on this run's market data"),
                                       (trips, BLUE, "live", "live")):
    frame = frame.sort_values("closed")
    minutes = (frame["closed"].to_numpy() - start) / 60e9
    pnl = np.cumsum(frame["pnl"].to_numpy()) / 100.0
    ax.step(np.r_[0, minutes], np.r_[0, pnl], where="post", color=colour, linewidth=2, label=long_name)
    ax.annotate(f"{name} {pnl[-1]:+,.0f}", xy=(minutes[-1], pnl[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=TEXT, fontsize=8)
ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT)
ax.axhline(0, color=AXIS, linewidth=1)
ax.set_xlabel("Minutes of trading", color=MUTED)
ax.set_ylabel("Profit, price units (10 shares a trade)", color=MUTED)
ax.margins(x=0.12)
title(ax, "Live against paper, on the same market data")
tidy(ax)

ax = axes[1]
runs = [("paper, training recording (out of sample)", "paper, the model's own hour", AQUA),
        ("paper, this run's recording", "paper, this run", ORANGE), ("live", "live", BLUE)]
parts = [("gross_bps", "the mid's move"), ("entry_cost_bps", "cost to get in"), ("exit_cost_bps", "cost to get out"),
         ("pnl_bps", "made per trip")]
height = 0.24
for k, (run, label, colour) in enumerate(runs):
    row = comparison[comparison["run"] == run]
    if row.empty:
        continue
    values = [float(row[column].iloc[0]) for column, _ in parts]
    y = np.arange(len(parts)) + (k - 1) * height
    ax.barh(y, values, height=height * 0.9, color=colour, label=f"{label} ({int(row['round_trips'].iloc[0])} trips)")
ax.set_yticks(range(len(parts)))
ax.set_yticklabels([name for _, name in parts], color=TEXT)
ax.set_ylim(len(parts) - 0.5, -0.6)
ax.axvline(0, color=AXIS, linewidth=1)
ax.set_xlabel("Average per trip, bps of the mid when it began", color=MUTED)
ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.36, 0.49), labelcolor=TEXT)
title(ax, "Where each trip's edge went")
tidy(ax, "x")
caption(fig, "Same model and strategy throughout. Made per trip = the mid's move - cost to get in - cost to get out;\n"
             "a cost is half the spread, plus slippage, plus the move while the order was on its way.")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(folder, "live_trading.png"), facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ how late the trader decided; how slowly the exchange answered

lag = read("live_lag.csv")
before_path = os.path.join(folder, "live_lag_before.csv")
orders = read("live_orders.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), dpi=150)
fig.patch.set_facecolor("white")

ax = axes[0]
curves = [(lag, BLUE, "after")]
if os.path.exists(before_path):
    curves.insert(0, (pd.read_csv(before_path), ORANGE, "before"))
for frame, colour, name in curves:
    worst = frame["lag_ms"].iloc[-1]
    ax.step(frame["lag_ms"], frame["share_later"], where="post", color=colour, linewidth=2,
            label=f"{name}, worst {worst:,.0f} ms")
ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=TEXT)
ax.set_xscale("log")
ax.set_yscale("log")
ax.axvline(100, color=AXIS, linewidth=1, linestyle="--")
ax.annotate("one grid step", xy=(100, float(lag["share_later"].min())), xytext=(4, 0), textcoords="offset points",
            va="bottom", color=MUTED, fontsize=8)
ax.set_xlabel("Decision lag: grid time to the decision, ms", color=MUTED)
ax.set_ylabel("Share of grid steps at least this late", color=MUTED)
title(ax, "Decision lag, before and after clearing the trading thread")
tidy(ax)

ax = axes[1]
answered = orders.dropna(subset=["ack_us", "feed_quiet_ms"])
ack_ms = answered["ack_us"].to_numpy() / 1e3
quiet = answered["feed_quiet_ms"].to_numpy()
ax.scatter(ack_ms, quiet, s=14, color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
low, high = 0.1, max(2_000.0, float(np.nanmax(np.r_[ack_ms, quiet])) * 1.5)
ax.plot([low, high], [low, high], color=AXIS, linewidth=1, linestyle="--")
ax.annotate("silent as long as it waited", xy=(300, 300), xytext=(-6, 8), textcoords="offset points", rotation=38,
            ha="right", color=MUTED, fontsize=8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(low, high)
ax.set_ylim(5, high)
ax.set_xlabel("Order sent to acknowledgement, ms", color=MUTED)
ax.set_ylabel("Longest market data silence meanwhile, ms", color=MUTED)
title(ax, "Slow answers came with a silent feed")
tidy(ax)
caption(fig, "Left: every 100 ms grid step. Before: a 2-minute smoke run with everything on the trading thread; after: "
             "the 40-minute run.\nRight: every order of the 40-minute run; the feed normally sends a frame every 50 ms.")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(folder, "live_latency.png"), facecolor="white")
plt.close(fig)
print("wrote live_trading.png and live_latency.png")
