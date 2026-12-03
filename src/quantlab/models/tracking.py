"""Experiment tracking with MLflow, in a local SQLite store (no server, nothing to pay for).

Each run records the model and its parameters, the dataset's fingerprint and label, the walk-forward
settings, the out-of-sample scores and the backtest's metrics, with the predictions and the fold
table as files. ``mlflow ui --backend-store-uri sqlite:///DIR/mlflow.db`` browses and compares them.

The tracker is also the **ledger of trials**. Every model tried on the same data is a trial, and
the deflated Sharpe ratio (Stage 3) needs all of them, not just the ones worth showing; reading
the trial count from the tracker, rather than from memory, is what keeps that honest.
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
import time
from pathlib import Path

import pandas as pd

MAX_PARAM = 6000   # MLflow's limit on a parameter's length


class Tracker:
    def __init__(self, root: str | Path, experiment: str = "quantlab"):
        try:
            import mlflow  # noqa: F401
            from mlflow.tracking import MlflowClient
        except ImportError as error:
            raise ImportError("tracking needs MLflow: pip install -e '.[ml]'") from error
        for name in ("mlflow", "alembic"):
            logging.getLogger(name).setLevel(logging.WARNING)
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.uri = "sqlite:///" + (self.root / "mlflow.db").as_posix()
        self.client = MlflowClient(tracking_uri=self.uri)
        found = self.client.get_experiment_by_name(experiment)
        self.experiment = experiment
        self.experiment_id = found.experiment_id if found else self.client.create_experiment(
            experiment, artifact_location=(self.root / "artifacts").as_uri())

    def log(self, name: str, params: dict, metrics: dict, tables: dict[str, pd.DataFrame | pd.Series] | None = None,
            tags: dict | None = None) -> str:
        """Records one finished run and returns its id. Parameters may be nested (they are
        flattened to ``a.b``); metrics that are not finite numbers are left out."""
        from mlflow.entities import Metric, Param

        run = self.client.create_run(self.experiment_id, run_name=name, tags={k: str(v) for k, v in (tags or {}).items()})
        run_id = run.info.run_id
        try:
            now = int(time.time() * 1000)
            flat = _flatten(params)
            self.client.log_batch(
                run_id,
                metrics=[Metric(k, float(v), now, 0) for k, v in metrics.items() if _finite(v)],
                params=[Param(k, str(v)[:MAX_PARAM]) for k, v in flat.items()],
            )
            if tables:
                with tempfile.TemporaryDirectory() as tmp:
                    for label, table in tables.items():
                        frame = table.to_frame() if isinstance(table, pd.Series) else table
                        target = Path(tmp) / f"{label}.parquet"
                        frame.to_parquet(target)
                        self.client.log_artifact(run_id, str(target))
            self.client.set_terminated(run_id)
        except Exception:
            self.client.set_terminated(run_id, status="FAILED")
            raise
        return run_id

    def runs(self) -> pd.DataFrame:
        """Every finished run, newest first: name, id, start time, then parameters and metrics."""
        rows = []
        for run in self.client.search_runs([self.experiment_id], filter_string="attributes.status = 'FINISHED'",
                                           order_by=["attributes.start_time DESC"], max_results=50_000):
            rows.append({"run": run.info.run_name, "run_id": run.info.run_id,
                         "started": pd.Timestamp(run.info.start_time, unit="ms", tz="UTC"),
                         **{f"params.{k}": v for k, v in run.data.params.items()},
                         **run.data.metrics})
        return pd.DataFrame(rows)

    def trial_sharpes(self, metric: str = "sharpe", periods: int = 252) -> list[float]:
        """Every finished run's Sharpe ratio, per session (``metric`` is annualised), for the
        deflated Sharpe ratio."""
        runs = self.runs()
        if runs.empty or metric not in runs:
            return []
        return [v / math.sqrt(periods) for v in runs[metric].dropna().tolist()]

    def artifact(self, run_id: str, name: str) -> pd.DataFrame:
        """A table logged with a run."""
        with tempfile.TemporaryDirectory() as tmp:
            path = self.client.download_artifacts(run_id, f"{name}.parquet", tmp)
            return pd.read_parquet(path)


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _flatten(params: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        elif isinstance(value, (list, tuple)):
            out[name] = json.dumps(list(value), default=str)
        else:
            out[name] = value
    return out
