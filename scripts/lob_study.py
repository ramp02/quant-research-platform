"""The Stage 5 numbers in the README: one recorded session of the exchange, from the raw frames to
out-of-sample models, next to two synthetic markets whose answers are known.

    python scripts/lob_study.py --data DIR [--session NAME] [--out docs]

Writes the docs/lob_*.csv tables that the README quotes and scripts/plot_lob.py draws, and tracks
every model in MLflow (DIR/mlflow, experiment "lob").
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import pandas as pd

from quantlab.lob import evaluate, quality
from quantlab.lob.commands import LOB_MODELS
from quantlab.lob.features import FEATURES, dataset, replay, truncation_audit
from quantlab.lob.store import LobStore
from quantlab.lob.synthetic import simulate
from quantlab.models import WalkForward, walk_forward
from quantlab.models.tracking import Tracker

HORIZONS = (1.0, 5.0, 30.0)
MODEL_HORIZONS = (1.0, 5.0)
WALK = WalkForward(every=3000, min_train=9000)        # retrain every 5 minutes, after 15 minutes of history
STRIDE = 10


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def models(samples: pd.DataFrame, name: str, horizon: float, chosen, tracker: Tracker | None) -> tuple[list, dict]:
    data = dataset(samples, horizon, info={"session": name})
    rows, runs = [], {}
    for key in chosen:
        model = LOB_MODELS[key]()
        started = time.perf_counter()
        run = walk_forward(model, data, WALK, features=samples[FEATURES], stride=STRIDE, scale="zscore")
        seconds = time.perf_counter() - started
        scores = evaluate.score(run.predictions, data.frame, horizon)
        edge = evaluate.edge_vs_spread(run.predictions, data.frame, samples["spread_bps"])
        rows.append({"session": name, "horizon_s": horizon, "model": key, **scores, "folds": run.info["folds"],
                     "seconds": round(seconds, 1), "gross_bps_all": edge["gross_bps"].iloc[0],
                     "gross_bps_top10": edge.loc[edge["top"] == "10%", "gross_bps"].item(),
                     "spread_bps_top10": edge.loc[edge["top"] == "10%", "spread_bps"].item(),
                     "net_bps_top10": edge.loc[edge["top"] == "10%", "net_bps"].item()})
        runs[key] = (run, edge, data)
        log(f"  {name} {horizon:g}s {key:10} IC {scores['ic']:+.4f} t {scores['ic_t']:+.2f} "
            f"hit {scores['hit_rate']:.3f} ({seconds:.0f} s)")
        if tracker is not None:
            tracker.log(model.label, {"model": key, **{f"model.{k}": v for k, v in model.params().items()},
                                      "session": name, "label": data.info["label_name"], "scale": "zscore",
                                      "walk_forward": {"every": WALK.every, "min_train": WALK.min_train,
                                                       "stride": STRIDE}},
                        {**scores, "net_bps_top10": rows[-1]["net_bps_top10"]},
                        tables={"folds": run.folds, "edge": edge})
    return rows, runs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--session", default=None)
    parser.add_argument("--out", default="docs")
    args = parser.parse_args()
    out = Path(args.out)
    store = LobStore(Path(args.data) / "lob")
    name = args.session or max(store.sessions(), key=lambda s: store.info(s).started_ns)
    tracker = Tracker(Path(args.data) / "mlflow", "lob")

    # ---------------------------------------------------------------- the recording
    started = time.perf_counter()
    session = store.load(name, rebuild=True)
    parse_seconds = time.perf_counter() - started
    info = session.info
    raw = sum(p.stat().st_size for p in store.raw_files(name))
    late = quality.latency(session)
    problems = quality.check(session)
    problems.to_csv(out / "lob_quality.csv", index=False)
    started = time.perf_counter()
    samples = replay(session)
    replay_seconds = time.perf_counter() - started
    recording = {
        "session": name, "minutes": (session.end_ns - session.start_ns) / 60e9, "frames": len(session.frames),
        "connections": info.connections, "gaps": len(info.gaps), "raw_mb": raw / 1e6,
        "gzip_members": info.members, "members_recompressed": info.recompressed,
        "holes": session.counts.get("holes", 0), "segments": session.frames["segment"].nunique(),
        "wire_mb": info.bytes / 1e6, "books": len(session.books), "trades": len(session.trades),
        "trades_repeated": session.counts.get("trades_repeated", 0), "parse_seconds": parse_seconds,
        "replay_seconds": replay_seconds, "rows": len(samples),
        "frames_per_second_replayed": len(session.frames) / replay_seconds,
        **{f"latency_{k}": v for k, v in late.items()},
        **{f"spread_bps_{s}": v for s, v in samples.groupby(level="symbol")["spread_bps"].mean().items()},
        **{f"mid_moves_per_second_{s}": v * 10 for s, v in
           samples.groupby(level="symbol")["mid"].apply(lambda m: (m.diff() != 0).mean()).items()},
        "problems": len(problems),
    }
    pd.Series(recording).to_csv(out / "lob_recording.csv", header=["value"])
    log(f"{name}: {recording['minutes']:.1f} min, {recording['frames']} frames, {recording['trades']} trades, "
        f"{len(problems)} problems; parsed in {parse_seconds:.1f} s, replayed in {replay_seconds:.1f} s")

    audit = truncation_audit(session, cuts=4)
    audit.to_csv(out / "lob_audit.csv", index=False)
    log(f"truncation audit: {int(audit['values_changed'].sum())} values changed over {len(audit)} cuts")

    # ---------------------------------------------------------------- features
    ic_rows, bucket_rows, micro_rows = [], [], []
    for h in HORIZONS:
        data = dataset(samples, h)
        table = evaluate.ic_table(data.frame, FEATURES, h)
        ic_rows.append(table.assign(horizon_s=h))
        fit = evaluate.microprice_fit(data.frame)
        micro_rows.append({"horizon_s": h, **fit})
        if h in MODEL_HORIZONS:
            for column in ("imbalance_1", "micro_offset_bps"):
                bucket_rows.append(evaluate.buckets(data.frame, column).reset_index().assign(horizon_s=h, feature=column))
        log(f"IC {h:g}s: " + ", ".join(f"{r.feature} {r.ic:+.3f} (t {r.t:+.1f})" for r in table.head(4).itertuples()))
    pd.concat(ic_rows).to_csv(out / "lob_ic.csv", index=False)
    pd.concat(bucket_rows).to_csv(out / "lob_buckets.csv", index=False)
    pd.DataFrame(micro_rows).to_csv(out / "lob_microprice.csv", index=False)

    # ---------------------------------------------------------------- models, walk-forward
    rows, edges, importance, minute = [], [], [], []
    for h in MODEL_HORIZONS:
        found, runs = models(samples, name, h, list(LOB_MODELS), tracker)
        rows += found
        for key, (run, edge, data) in runs.items():
            edges.append(edge.assign(horizon_s=h, model=key))
            if not run.importance.empty:
                importance.append(run.importance.mean().rename("importance").reset_index()
                                  .rename(columns={"index": "input"}).assign(horizon_s=h, model=key))
            shares = evaluate.minute_ic(pd.concat({"prediction": run.predictions, "label": data.frame["label"]},
                                                  axis=1, join="inner").dropna(), ["prediction"], scale=False)
            minute.append(shares["prediction"].rename("ic").reset_index().assign(horizon_s=h, model=key))
    pd.DataFrame(rows).to_csv(out / "lob_models.csv", index=False)
    pd.concat(edges).to_csv(out / "lob_edge.csv", index=False)
    pd.concat(importance).to_csv(out / "lob_importance.csv", index=False)
    pd.concat(minute).to_csv(out / "lob_model_minutes.csv", index=False)

    # ---------------------------------------------------------------- controls with known answers
    controls = []
    minutes = recording["minutes"]
    with tempfile.TemporaryDirectory() as folder:
        for kind in ("noise", "zi"):
            simulated = simulate(folder, kind, minutes, seed=7, symbols=3)
            fake = replay(LobStore(folder).load(simulated.session))
            for h in MODEL_HORIZONS:
                table = evaluate.ic_table(dataset(fake, h).frame, FEATURES, h)
                found, _ = models(fake, simulated.session, h, ["ridge", "lightgbm"], None)
                for r in found:
                    controls.append({"market": kind, "horizon_s": h, "model": r["model"], "ic": r["ic"],
                                     "ic_t": r["ic_t"], "hit_rate": r["hit_rate"],
                                     "strongest_feature": table["feature"].iloc[0], "strongest_t": table["t"].iloc[0],
                                     "features_t_over_3": int((table["t"].abs() > 3).sum())})
    pd.DataFrame(controls).to_csv(out / "lob_controls.csv", index=False)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
