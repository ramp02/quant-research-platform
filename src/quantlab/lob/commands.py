"""``quantlab lob``: record the exchange, simulate markets, check recordings, and research
order-book features and models on them.

    quantlab lob record --seconds 3600                   record the exchange's market data feed
    quantlab lob simulate zi --minutes 30                a synthetic session (zi or noise)
    quantlab lob sessions                                every recording
    quantlab lob quality                                 what the feed got wrong, what was missed
    quantlab lob ic                                      each feature's IC, 1, 5 and 30 seconds ahead
    quantlab lob audit                                   replay cut short: no feature may change
    quantlab lob train lightgbm --horizon 5              walk-forward, scored out of sample, in MLflow

Recordings live in ``DATA/lob``. Commands that read one take a session name; the default is the
most recently started.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from ..models import MLP, FeatureModel, LightGBM, Ridge, WalkForward, walk_forward
from . import evaluate, quality
from .features import FEATURES, dataset, replay, truncation_audit
from .recorder import Recorder
from .store import LobStore
from .synthetic import MARKETS, simulate

#: Models for order books, with settings for a few thousand rows per fold rather than a million.
LOB_MODELS = {
    "imbalance": lambda: FeatureModel("imbalance_1"),
    "microprice": lambda: FeatureModel("micro_offset_bps"),
    "ridge": lambda: Ridge(alpha=10.0),
    "lightgbm": lambda: LightGBM(trees=500, learning_rate=0.03, leaves=15, min_leaf=200, patience=50),
    "mlp": lambda: MLP(hidden=(32, 16), epochs=40, batch=512, patience=8),
}
HORIZONS = (1.0, 5.0, 30.0)


def add_parser(sub) -> None:
    p = sub.add_parser("lob", help="record the exchange's order books; research features and models on them")
    lsub = p.add_subparsers(dest="action", required=True)
    q = lsub.add_parser("record", help="record the exchange's market data feed")
    q.add_argument("--url", default="ws://localhost:8080/ws")
    q.add_argument("--seconds", type=float, default=None, help="stop after this long (default: until Ctrl+C)")
    q.add_argument("--rotate", type=float, default=600.0, help="seconds of frames per raw file")
    q = lsub.add_parser("simulate", help="write a synthetic session: a noise or zero-intelligence market")
    q.add_argument("kind", choices=list(MARKETS))
    q.add_argument("--minutes", type=float, default=30.0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--symbols", type=int, default=3)
    lsub.add_parser("sessions", help="every recording, with its size and gaps")
    readers = [lsub.add_parser("quality", help="what the feed got wrong and what the recording missed"),
               lsub.add_parser("ic", help="how well each feature predicts the mid, 1, 5 and 30 seconds ahead"),
               lsub.add_parser("audit", help="replay the session cut short and check that no feature changes")]
    train = lsub.add_parser("train", help="walk-forward training on a session, scored out of sample, in MLflow")
    train.add_argument("model", choices=list(LOB_MODELS))
    readers.append(train)
    for q in readers:
        q.add_argument("session", nargs="?", default=None, help="default: the most recently started")
        q.add_argument("--grid", type=int, default=100, help="milliseconds between feature rows")
    readers[2].add_argument("--cuts", type=int, default=4)
    train.add_argument("--horizon", type=float, default=5.0, help="seconds ahead to predict the mid")
    train.add_argument("--every", type=int, default=3000, help="grid steps between retrains (3000 = 5 minutes)")
    train.add_argument("--min-train", type=int, default=9000, help="grid steps before the first prediction")
    train.add_argument("--stride", type=int, default=10, help="train on every Nth grid step")
    train.add_argument("--save", default=None, help="also write the experiment to this directory")
    train.add_argument("--no-track", action="store_true", help="do not record the run in MLflow")
    train.add_argument("--experiment", default="lob", help="MLflow experiment")


def _latest(store: LobStore) -> str | None:
    sessions = store.sessions()
    return max(sessions, key=lambda s: store.info(s).started_ns) if sessions else None


def run(args: argparse.Namespace) -> int:
    root = Path(args.data) / "lob"
    store = LobStore(root)
    if args.action == "record":
        logging.getLogger("quantlab").setLevel(logging.INFO)
        recorder = Recorder(args.url, root, rotate_seconds=args.rotate)
        print(f"Recording {args.url} into {root} " + (f"for {args.seconds:g} s" if args.seconds else "until Ctrl+C"))
        info = recorder.run(seconds=args.seconds)
        print(f"Session {info.session}: {info.frames} frames, {info.bytes / 1e6:.1f} MB, "
              f"{info.connections} connection(s), {len(info.gaps)} gap(s), {info.members} gzip members "
              f"({info.recompressed} failed their check and were compressed again)")
        return 0
    if args.action == "simulate":
        info = simulate(root, args.kind, args.minutes, seed=args.seed, symbols=args.symbols)
        print(f"Session {info.session}: {info.frames} frames of a {args.kind} market")
        return 0
    if args.action == "sessions":
        rows = []
        for name in store.sessions():
            info = store.info(name)
            end = info.ended_ns or info.started_ns
            rows.append({"session": name, "source": info.url, "minutes": (end - info.started_ns) / 60e9,
                         "frames": info.frames, "MB": info.bytes / 1e6, "connections": info.connections,
                         "gaps": len(info.gaps), "finished": info.ended_ns is not None})
        if not rows:
            print(f"No sessions in {root}: try 'quantlab lob record' or 'quantlab lob simulate zi'.")
            return 0
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1f}"))
        return 0

    name = args.session or _latest(store)
    if name is None or name not in store.sessions():
        print(f"No session {name or ''} in {root}.".replace("  ", " "), file=sys.stderr)
        return 1
    session = store.load(name)
    if args.action == "quality":
        minutes = (session.end_ns - session.start_ns) / 60e9
        print(f"Session {name}: {minutes:.1f} minutes, {len(session.frames)} frames, {len(session.books)} books, "
              f"{len(session.trades)} trades ({session.counts.get('trades_repeated', 0)} repeats dropped), "
              f"{session.frames['segment'].nunique()} segment(s) with nothing missing")
        problems = quality.check(session)
        print("No problems found." if problems.empty else problems.to_string(index=False))
        late = quality.latency(session)
        if len(late):
            print(f"Exchange to recorder, ms: median {late['median']:.1f}, p90 {late['p90']:.1f}, "
                  f"p99 {late['p99']:.1f}, max {late['max']:.1f} (over {late['trades']:.0f} trades)")
        return 0
    if args.action == "audit":
        table = truncation_audit(session, cuts=args.cuts, grid_ms=args.grid)
        print(table.to_string(index=False))
        clean = (table["values_changed"] == 0).all()
        print("No feature changed when later frames were removed." if clean else "A feature used later frames.")
        return 0 if clean else 1

    samples = replay(session, grid_ms=args.grid)
    if samples.empty:
        print("The session is too short for the features' 30-second warm-up.", file=sys.stderr)
        return 1
    if args.action == "ic":
        tables = []
        for h in HORIZONS:
            data = dataset(samples, h, args.grid)
            table = evaluate.ic_table(data.frame, FEATURES, h).set_index("feature")[["ic", "t"]]
            tables.append(table.add_suffix(f"_{h:g}s"))
            fit = evaluate.microprice_fit(data.frame)
            print(f"{h:g}s ahead: mid change on microprice offset, slope {fit['slope']:.2f}, R2 {fit['r2']:.3f}")
        table = pd.concat(tables, axis=1).sort_values(f"t_{HORIZONS[0]:g}s", key=abs, ascending=False)
        print(table.to_string(float_format=lambda v: f"{v:+.3f}"))
        return 0

    data = dataset(samples, args.horizon, args.grid, info={"session": name})
    model = LOB_MODELS[args.model]()
    walk = WalkForward(every=args.every, min_train=args.min_train)
    try:
        experiment = walk_forward(model, data, walk, features=samples[FEATURES], stride=args.stride, scale="zscore")
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    labels = data.frame[["label"]]
    scores = evaluate.score(experiment.predictions, labels, args.horizon)
    edge = evaluate.edge_vs_spread(experiment.predictions, labels, samples["spread_bps"])
    info = experiment.info
    print(f"{model.label} on {name}, mid {args.horizon:g}s ahead\n{info['folds']} folds, retrained every "
          f"{args.every} steps; out-of-sample from {info['first_prediction']} to {info['last_prediction']}")
    print(f"IC per minute {scores['ic']:+.4f} (Newey-West t {scores['ic_t']:+.2f}), positive in "
          f"{scores['ic_positive']:.0%} of {scores['minutes']} minutes; hit rate {scores['hit_rate']:.1%}")
    print("Trading the strongest predictions by crossing the spread:")
    print(edge.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    if not experiment.importance.empty:
        top = experiment.importance.mean().sort_values(ascending=False).head(5)
        print("Inputs that drove the predictions most: " + ", ".join(top.index))
    if args.save:
        print(f"Saved to {experiment.save(args.save)}")
    if args.no_track:
        return 0
    from ..models.tracking import Tracker

    tracker = Tracker(Path(args.data) / "mlflow", args.experiment)
    params = {"model": model.name, **{f"model.{k}": v for k, v in model.params().items()}, "session": name,
              "label": data.info["label_name"], "fingerprint": data.info["fingerprint"], "scale": "zscore",
              "walk_forward": {"every": args.every, "min_train": args.min_train, "stride": args.stride,
                               "grid_ms": args.grid}, "inputs": info["inputs"]}
    best = edge.iloc[-1]
    run_id = tracker.log(model.label, params, {**scores, "top1_gross_bps": best["gross_bps"],
                                               "top1_net_bps": best["net_bps"]},
                         tables={"predictions": experiment.predictions, "folds": experiment.folds, "edge": edge})
    print(f"Tracked as run {run_id[:8]} in MLflow experiment '{args.experiment}' ({tracker.uri})")
    return 0
