"""The trading dashboard: one self-contained HTML file, no server.

While the trader runs it rewrites ``DATA/live/<session>/dashboard.html`` every few seconds, and
the page reloads itself, so opening the file in a browser shows the run as it goes. Nothing listens
on a port and nothing leaves the machine. After the run, ``quantlab live report`` writes the final
version from the full event log.

Charts are drawn here as inline SVG (no chart library, no network), with a small script for the
hover read-out. Colours come from CSS variables with light and dark values; the three symbols take
the first three slots of a categorical palette that stays distinguishable with colour blindness,
and every series is also named in a legend and labelled directly, so colour never carries meaning
alone.
"""

from __future__ import annotations

import html
import json
import math
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..lob.features import SECOND

W, H = 860, 230
PAD = {"left": 64, "right": 92, "top": 26, "bottom": 30}
SLOTS = ["var(--series-1)", "var(--series-2)", "var(--series-3)"]


@dataclass
class View:
    title: str
    subtitle: str
    state: str
    decimals: int = 2
    symbols: dict = field(default_factory=dict)
    equity: pd.DataFrame | None = None        # t (ns), equity (ticks x shares)
    positions: pd.DataFrame | None = None     # t (ns), one column per symbol name: shares
    calibration: pd.DataFrame | None = None   # expected, realized (bps), rows
    trips: pd.DataFrame | None = None
    risk: pd.DataFrame | None = None          # t (ns), what, detail
    tiles: list = field(default_factory=list)  # (label, value, note)
    tables: list = field(default_factory=list)  # (heading, DataFrame, note)
    refresh_s: int | None = None


def _ticks(low: float, high: float, n: int = 4) -> list[float]:
    if not math.isfinite(low) or not math.isfinite(high):
        return [0.0]
    if high <= low:
        high = low + 1.0
    raw = (high - low) / n
    step = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * step:
            step *= m
            break
    first = math.ceil(low / step) * step
    return [first + k * step for k in range(int((high - first) / step + 1e-9) + 1)]


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}".rstrip("0").rstrip(".") if v != 0 else "0"


def _time_chart(chart_id: str, x: np.ndarray, series: list, y_label: str, unit: str, step: bool = False) -> str:
    """Lines over time. ``series``: (name, colour, values) with values aligned on ``x`` (ns)."""
    if len(x) < 2:
        return f'<p class="empty">Not enough data yet for this chart.</p>'
    left, right, top, bottom = PAD["left"], W - PAD["right"], PAD["top"], H - PAD["bottom"]
    values = np.concatenate([np.asarray(v, dtype=float) for _, _, v in series])
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    low, high = min(low, 0.0), max(high, 0.0)
    pad = (high - low) * 0.08 or 1.0
    low, high = low - pad, high + pad
    x0, x1 = float(x[0]), float(x[-1])

    def sx(v):
        return left + (v - x0) / (x1 - x0) * (right - left)

    def sy(v):
        return bottom - (v - low) / (high - low) * (bottom - top)

    parts = [f'<svg id="{chart_id}" viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(y_label)}">']
    for t in _ticks(low, high):
        parts.append(f'<line class="grid" x1="{left}" x2="{right}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                     f'<text class="axis" x="{left - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{_fmt(t)}</text>')
    if low < 0 < high:
        parts.append(f'<line class="zero" x1="{left}" x2="{right}" y1="{sy(0):.1f}" y2="{sy(0):.1f}"/>')
    span = (x1 - x0) / SECOND
    every = next((s for s in (10, 30, 60, 300, 600, 900, 1800, 3600) if span / s <= 7), 7200)
    first = math.ceil(x0 / (every * SECOND)) * every * SECOND
    for t in np.arange(first, x1 + 1, every * SECOND):
        label = time.strftime("%H:%M:%S" if every < 60 else "%H:%M", time.gmtime(t / 1e9))
        parts.append(f'<text class="axis" x="{sx(t):.1f}" y="{bottom + 18}" text-anchor="middle">{label}</text>')
    parts.append(f'<text class="axis" x="4" y="{top - 12}">{html.escape(unit)}</text>')     # above the axis, never cut off
    labels = []
    for name, colour, v in series:
        v = np.asarray(v, dtype=float)
        points = []
        for k in range(len(x)):
            if not math.isfinite(v[k]):
                continue
            if step and points:
                points.append(f"{sx(x[k]):.1f},{points[-1].split(',')[1]}")
            points.append(f"{sx(x[k]):.1f},{sy(v[k]):.1f}")
        parts.append(f'<polyline class="line" style="stroke:{colour}" points="{" ".join(points)}"/>')
        last = next((v[k] for k in range(len(v) - 1, -1, -1) if math.isfinite(v[k])), None)
        if last is not None:
            labels.append([sy(last), name, colour])
    labels.sort()
    for k in range(1, len(labels)):                         # keep direct labels from overlapping
        labels[k][0] = max(labels[k][0], labels[k - 1][0] + 14)
    for yy, name, colour in labels:
        parts.append(f'<text class="label" x="{right + 8}" y="{yy + 4:.1f}">'
                     f'<tspan style="fill:{colour}">●</tspan> {html.escape(name)}</text>')
    parts.append(f'<line class="cursor" x1="0" x2="0" y1="{top}" y2="{bottom}" visibility="hidden"/></svg>')
    data = {"x0": x0, "x1": x1, "left": left, "right": right, "unit": unit,
            "x": [int(v) for v in x], "series": [[name, [None if not math.isfinite(float(u)) else round(float(u), 4)
                                                        for u in v]] for name, _, v in series]}
    parts.append(f'<script type="application/json" data-chart="{chart_id}">{json.dumps(data)}</script>')
    return "".join(parts)


def _calibration_chart(frame: pd.DataFrame) -> str:
    """Average realized move against the predicted one, by bucket of the prediction."""
    if frame is None or len(frame) < 2:
        return '<p class="empty">Not enough data yet for this chart.</p>'
    left, right, top, bottom = PAD["left"], W - PAD["right"], PAD["top"], H - PAD["bottom"]
    xs, ys = frame["expected"].to_numpy(float), frame["realized"].to_numpy(float)
    low, high = float(min(xs.min(), ys.min(), 0)), float(max(xs.max(), ys.max(), 0))
    pad = (high - low) * 0.08 or 1.0
    low, high = low - pad, high + pad

    def sx(v):
        return left + (v - low) / (high - low) * (right - left)

    def sy(v):
        return bottom - (v - low) / (high - low) * (bottom - top)

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Predicted against realized move">']
    for t in _ticks(low, high):
        parts.append(f'<line class="grid" x1="{left}" x2="{right}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                     f'<text class="axis" x="{left - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{_fmt(t)}</text>'
                     f'<text class="axis" x="{sx(t):.1f}" y="{bottom + 18}" text-anchor="middle">{_fmt(t)}</text>')
    parts.append(f'<line class="reference" x1="{sx(low):.1f}" y1="{sy(low):.1f}" x2="{sx(high):.1f}" y2="{sy(high):.1f}"/>'
                 f'<text class="label" x="{right + 8}" y="{sy(high) + 12:.1f}">perfect</text>')
    parts.append(f'<text class="axis" x="4" y="{top - 12}">realized, bps</text>'
                 f'<text class="axis" x="{right}" y="{bottom - 6}" text-anchor="end">predicted, bps</text>')
    for row in frame.itertuples(index=False):
        parts.append(f'<circle class="dot" cx="{sx(row.expected):.1f}" cy="{sy(row.realized):.1f}" r="5">'
                     f'<title>predicted {row.expected:+.2f} bps, realized {row.realized:+.2f} bps '
                     f'({row.rows:,} rows)</title></circle>')
    parts.append("</svg>")
    return "".join(parts)


def _cell(v) -> tuple[str, bool]:
    """A table cell's text, and whether it is a number (numbers are right-aligned, and so are
    texts that are numbers with a unit, like "61%")."""
    if isinstance(v, (float, np.floating)):
        return ("" if math.isnan(v) else f"{v:,.2f}"), True
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{v:,}", True
    text = str(v)
    return text, bool(re.fullmatch(r"[+-]?[\d,]*\.?\d+ ?(%|bps|ms|µs|s)?", text.strip()))


def _table(frame: pd.DataFrame, limit: int = 15) -> str:
    if frame is None or frame.empty:
        return '<p class="empty">None.</p>'
    rows = [[_cell(v) for v in row] for row in frame.head(limit).itertuples(index=False)]
    numeric = [all(number for text, number in column if text) for column in zip(*rows)]
    head = "".join(f'<th{" class=num" if number else ""}>{html.escape(str(c))}</th>'
                   for c, number in zip(frame.columns, numeric))
    body = "".join("<tr>" + "".join(f'<td class="num">{html.escape(text)}</td>' if number
                                     else f"<td>{html.escape(text)}</td>" for text, number in row) + "</tr>"
                   for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


STYLE = """
:root { color-scheme: light; --surface-0:#f6f6f4; --surface-1:#ffffff; --text-primary:#191919;
  --text-secondary:#666666; --grid:#e6e6e3; --rule:#d9d9d6; --series-1:#257de0; --series-2:#f47230;
  --series-3:#00b894; --good:#0aac23; --critical:#dc3c3d; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark;
  --surface-0:#111111; --surface-1:#191919; --text-primary:#efefef; --text-secondary:#9c9c9c; --grid:#2c2c2c;
  --rule:#3a3a3a; --series-1:#338ced; --series-2:#e76624; --series-3:#00a888; } }
:root[data-theme="dark"] { color-scheme: dark; --surface-0:#111111; --surface-1:#191919; --text-primary:#efefef;
  --text-secondary:#9c9c9c; --grid:#2c2c2c; --rule:#3a3a3a; --series-1:#338ced; --series-2:#e76624;
  --series-3:#00a888; }
* { box-sizing: border-box; }
body { margin:0; background:var(--surface-0); color:var(--text-primary);
  font:14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 960px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 28px 0 8px; }
.sub { color: var(--text-secondary); margin: 0 0 16px; }
.state { display:inline-block; padding:2px 10px; border-radius:999px; border:1px solid var(--rule); font-weight:600; }
.state.halted { color: var(--critical); border-color: var(--critical); }
.tiles { display:grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; }
.tile { background:var(--surface-1); border:1px solid var(--rule); border-radius:10px; padding:10px 12px; }
.tile .label { color:var(--text-secondary); font-size:12px; } .tile .value { font-size:22px; font-weight:600; }
.tile .note { color:var(--text-secondary); font-size:12px; }
.card { background:var(--surface-1); border:1px solid var(--rule); border-radius:10px; padding:10px; position:relative; }
svg { width:100%; height:auto; display:block; }
.grid { stroke: var(--grid); stroke-width: 1; } .zero { stroke: var(--text-secondary); stroke-width: 1; }
.reference { stroke: var(--text-secondary); stroke-width: 1; stroke-dasharray: 4 4; }
.axis { fill: var(--text-secondary); font-size: 11px; } .label { fill: var(--text-primary); font-size: 12px; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; } .dot { fill: var(--series-1); stroke: var(--surface-1); stroke-width: 2; }
.cursor { stroke: var(--text-secondary); stroke-width: 1; }
.tip { position:absolute; pointer-events:none; background:var(--surface-1); border:1px solid var(--rule);
  border-radius:6px; padding:6px 8px; font-size:12px; white-space:nowrap; display:none; }
.scroll { overflow-x:auto; } table { border-collapse: collapse; width:100%; font-size:13px; background:var(--surface-1); }
th, td { padding: 5px 8px; border-bottom: 1px solid var(--grid); text-align:left; } td.num, th.num { text-align:right; font-variant-numeric: tabular-nums; }
.empty, .note-line { color: var(--text-secondary); }
footer { margin-top: 32px; color: var(--text-secondary); font-size: 12px; }
"""

SCRIPT = """
document.querySelectorAll('script[data-chart]').forEach(function (node) {
  var data = JSON.parse(node.textContent), svg = document.getElementById(node.dataset.chart);
  var card = svg.parentNode, tip = document.createElement('div'), cursor = svg.querySelector('.cursor');
  tip.className = 'tip'; card.appendChild(tip);
  svg.addEventListener('mousemove', function (e) {
    var box = svg.getBoundingClientRect(), x = (e.clientX - box.left) / box.width * 860;
    if (x < data.left || x > data.right) { tip.style.display = 'none'; cursor.setAttribute('visibility', 'hidden'); return; }
    var t = data.x0 + (x - data.left) / (data.right - data.left) * (data.x1 - data.x0), lo = 0, hi = data.x.length - 1;
    while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (data.x[mid] < t) lo = mid; else hi = mid; }
    var k = Math.abs(data.x[lo] - t) < Math.abs(data.x[hi] - t) ? lo : hi;
    var px = data.left + (data.x[k] - data.x0) / (data.x1 - data.x0) * (data.right - data.left);
    cursor.setAttribute('x1', px); cursor.setAttribute('x2', px); cursor.setAttribute('visibility', 'visible');
    var when = new Date(data.x[k] / 1e6).toISOString().substr(11, 8) + ' UTC';
    tip.innerHTML = '<b>' + when + '</b>' + data.series.map(function (s) {
      var v = s[1][k]; return '<br>' + s[0] + ': ' + (v === null ? '-' : v.toLocaleString(undefined, {maximumFractionDigits: 2})) + ' ' + data.unit;
    }).join('');
    tip.style.display = 'block';
    var left = px / 860 * box.width + 12; if (left + tip.offsetWidth > box.width) left -= tip.offsetWidth + 24;
    tip.style.left = left + 'px'; tip.style.top = '12px';
  });
  svg.addEventListener('mouseleave', function () { tip.style.display = 'none'; cursor.setAttribute('visibility', 'hidden'); });
});
"""


def render(view: View) -> str:
    scale = 10 ** view.decimals
    refresh = f'<meta http-equiv="refresh" content="{view.refresh_s}">' if view.refresh_s else ""
    state_class = "state halted" if view.state.startswith("HALTED") else "state"
    tiles = "".join(f'<div class="tile"><div class="label">{html.escape(label)}</div>'
                    f'<div class="value">{html.escape(value)}</div><div class="note">{html.escape(note)}</div></div>'
                    for label, value, note in view.tiles)
    sections = []
    if view.equity is not None and len(view.equity) > 1:
        e = view.equity
        sections.append(("Profit and loss", "Cash plus positions at the mid, after every cost; no fees.",
                         _time_chart("pnl", e["t"].to_numpy(), [("P&L", "var(--series-1)",
                                                                 e["equity"].to_numpy(float) / scale)], "P&L", "")))
    if view.positions is not None and len(view.positions) > 1:
        pos = view.positions
        series = [(name, SLOTS[k % 3], pos[name].to_numpy(float)) for k, name in enumerate(c for c in pos.columns if c != "t")]
        sections.append(("Positions", "Shares held in each symbol.",
                         _time_chart("positions", pos["t"].to_numpy(), series, "Positions", "shares", step=True)))
    sections.append(("Predicted against realized", "Every prediction bucketed by size: the average move the "
                     "model predicted, and the average move of the mid over the horizon that followed.",
                     _calibration_chart(view.calibration)))
    body = "".join(f'<h2>{html.escape(h)}</h2><p class="note-line">{html.escape(n)}</p><div class="card">{c}</div>'
                   for h, n, c in sections)
    for heading, frame, note in view.tables:
        body += f'<h2>{html.escape(heading)}</h2>' + (f'<p class="note-line">{html.escape(note)}</p>' if note else "")
        body += _table(frame)
    updated = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
{refresh}<title>Live trading dashboard</title><style>{STYLE}</style></head>
<body><main>
<h1>{html.escape(view.title)} <span class="{state_class}">{html.escape(view.state)}</span></h1>
<p class="sub">{html.escape(view.subtitle)}</p>
<div class="tiles">{tiles}</div>
{body}
<footer>Written {updated} by quantlab. This page is a file: nothing is served, nothing leaves the machine.</footer>
</main><script>{SCRIPT}</script></body></html>
"""
