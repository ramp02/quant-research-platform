"""Stage 4's numbers on real data: validation schemes, models against baselines, what drove them.

    .venv/Scripts/python scripts/model_study.py --data DATA_DIR

Writes to ``--out`` (default ``docs``):

    model_validation.csv   one model under four validation schemes, and a model free to memorise
    model_results.csv      every model walk-forward from 2006: out-of-sample IC and two backtests each
    model_ic_by_year.csv   each model's average information coefficient per year
    model_equity.csv       month-end growth of $1, long-only books and the baselines
    model_importance.csv   LightGBM's mean absolute SHAP value per input, averaged over the folds
    model_exposure.csv     how closely each model's predictions follow each input (rank correlation)

Then ``python scripts/plot_models.py docs`` draws the charts. With ``--track DIR`` every backtest
is also logged to MLflow there.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from quantlab.backtest import Backtest, BuyAndHold, CostModel, DataFeed, EqualWeight, RankStrategy, Signals
from quantlab.backtest.metrics import deflated_sharpe, sharpe_ratio
from quantlab.data.catalog import Catalog
from quantlab.dataset import build
from quantlab.evaluate import daily_ic
from quantlab.features import default_features, load_panel
from quantlab.labels import LabelSpec
from quantlab.models import (LSTM, MLP, Experiment, FeatureModel, LightGBM, PurgedKFold, Ridge, ShuffledKFold,
                             WalkForward, cross_sectional_ranks, cross_validate, default_inputs, walk_forward)

HORIZON = 21
WALK = WalkForward(every=252, min_train=1260)      # retrain yearly, after five years of history
STRIDE = 5                                         # every model trains on every fifth date
SETTINGS = dict(capital=1_000_000, costs=CostModel(), benchmark="SPY")


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def backtest(feed: DataFeed, signals: Signals, top: int, bottom: int, start, end=None):
    strategy = RankStrategy("prediction", top=top, bottom=bottom, every=21)
    return Backtest(feed, strategy, signals=signals, start=start, end=end, **SETTINGS).run()


def summary(result) -> dict:
    m = result.metrics()
    return {k: m[k] for k in ("cagr", "sharpe", "sharpe_before_costs", "max_drawdown", "turnover", "costs_per_year",
                              "beta")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="docs")
    parser.add_argument("--track", default=None, help="also log every backtest to MLflow in this directory")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with Catalog(args.data) as cat:
        panel = load_panel(cat)
    features = default_features()
    computed = features.compute(panel, benchmark="SPY")
    data = build(panel, features, LabelSpec("demeaned", HORIZON), benchmark="SPY", features=computed)
    labels = data.frame["label"]
    feed = DataFeed(panel)
    log(f"{len(data):,} labelled rows, {data.info['start']} to {data.info['end']}")

    def signals(experiment) -> Signals:
        return Signals(experiment.signals(), feed)

    # ------------------------------------------------------------------ A. validation schemes
    schemes = {
        "shuffled k-fold": ShuffledKFold(5),
        "k-fold by date": PurgedKFold(5, purge=False),
        "purged k-fold": PurgedKFold(5, embargo=HORIZON),
        "walk-forward": WALK,
    }
    variants = {"LightGBM": LightGBM(), "LightGBM free to memorise": LightGBM(trees=300, leaves=31, min_leaf=20,
                                                                             patience=0)}
    rows, start = [], None
    for variant, model in variants.items():
        runs = {}
        for scheme, splitter in schemes.items():
            started = time.time()
            if isinstance(splitter, WalkForward):
                runs[scheme] = walk_forward(model, data, splitter, features=computed)
            else:
                runs[scheme] = cross_validate(model, data, splitter, features=computed)
            log(f"A {variant}, {scheme}: {time.time() - started:.0f} s")
        start = runs["walk-forward"].info["first_prediction"]
        for scheme, experiment in runs.items():
            scores = experiment.score(labels, HORIZON)
            book = backtest(feed, signals(experiment), 6, 6, start, data.info["end"])
            rows.append({"model": variant, "scheme": scheme, "ic": scores["ic"], "ic_t": scores["ic_t"],
                         "ic_positive_years": scores["ic_positive_years"], **summary(book)})
    pd.DataFrame(rows).to_csv(out / "model_validation.csv", index=False)
    log("A done")

    # ------------------------------------------------------------------ B. models, walk-forward
    models = {
        "Momentum (no learning)": FeatureModel("mom_12_1"),
        "Ridge": Ridge(),
        "LightGBM": LightGBM(),
        "MLP": MLP(),
        "LSTM": LSTM(),
    }
    experiments = {}
    for name, model in models.items():
        started = time.time()
        experiments[name] = walk_forward(model, data, WALK, features=computed, stride=STRIDE)
        log(f"B {name}: {time.time() - started:.0f} s")
    learned = ["Ridge", "LightGBM", "MLP", "LSTM"]
    frame = pd.concat({name: experiments[name].predictions for name in learned}, axis=1).dropna()
    ensemble = cross_sectional_ranks(frame).mean(axis=1).rename("prediction")
    start = experiments["Ridge"].info["first_prediction"]
    experiments["Ensemble (average rank)"] = Experiment(ensemble, pd.DataFrame(), pd.DataFrame(), {"model": "ensemble"})

    results, books, by_year = [], {}, {}
    for name, experiment in experiments.items():
        scores = experiment.score(labels, HORIZON)
        ic = experiment.daily_ic(labels)
        by_year[name] = ic.groupby(ic.index.year).mean()
        for side, (top, bottom) in {"long only": (6, 0), "long-short": (6, 6)}.items():
            result = backtest(feed, signals(experiment), top, bottom, start)
            books[(name, side)] = result
            results.append({"model": name, "book": side, "ic": scores["ic"], "ic_t": scores["ic_t"],
                            "ic_positive_years": scores["ic_positive_years"],
                            "quartile_spread": scores["quartile_spread"], **summary(result)})
        log(f"B {name}: IC {scores['ic']:+.4f} (t {scores['ic_t']:+.2f})")

    trials = [sharpe_ratio(result.returns) for result in books.values()]
    for row, result in zip(results, books.values()):
        row["deflated_sharpe"] = deflated_sharpe(result.returns, trials)
        row["trials"] = len(trials)

    baselines = {"SPY, buy and hold": BuyAndHold("SPY"), "Equal weight, monthly": EqualWeight(every=21)}
    for name, strategy in baselines.items():
        result = Backtest(feed, strategy, start=start, **SETTINGS).run()
        books[(name, "baseline")] = result
        results.append({"model": name, "book": "baseline", **summary(result)})
    pd.DataFrame(results).to_csv(out / "model_results.csv", index=False)
    pd.DataFrame(by_year).to_csv(out / "model_ic_by_year.csv", index_label="year")

    equity = pd.DataFrame({f"{name}" if side == "baseline" else f"{name}, {side}": r.equity / r.equity.iloc[0]
                           for (name, side), r in books.items() if side in ("long only", "baseline")})
    monthly = pd.concat([equity.iloc[:1], equity.resample("ME").last()])
    monthly.index.name = "date"
    monthly.to_csv(out / "model_equity.csv")

    # ------------------------------------------------------------------ C. what drove the predictions
    importance = experiments["LightGBM"].importance.mean()
    (importance / importance.sum()).sort_values(ascending=False).rename("share").to_csv(
        out / "model_importance.csv", index_label="input")
    inputs = default_inputs(data.features)
    ranks = cross_sectional_ranks(computed[inputs])
    exposure = {}
    for name in ["Momentum (no learning)", *learned, "Ensemble (average rank)"]:
        joined = ranks.join(experiments[name].predictions.rename("model"), how="inner")
        exposure[name] = daily_ic(joined, inputs, "model").mean()
    pd.DataFrame(exposure).to_csv(out / "model_exposure.csv", index_label="input")

    if args.track:
        from quantlab.models.tracking import Tracker

        tracker = Tracker(args.track, "model-study")
        for row, ((name, side), result) in zip(results, books.items()):
            metrics = {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            tracker.log(f"{name}, {side}", {"model": name, "book": side, "label": f"demeaned_{HORIZON}",
                                            "walk_forward": {"every": WALK.every, "min_train": WALK.min_train,
                                                             "stride": STRIDE}},
                        metrics, tables={"returns": result.returns.rename("return")})
        log(f"logged {len(books)} runs to {tracker.uri}")
    log("done")


if __name__ == "__main__":
    main()
