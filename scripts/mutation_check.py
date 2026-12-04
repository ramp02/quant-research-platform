"""Plants one realistic bug at a time and checks that the tests catch it.

    python scripts/mutation_check.py              every mutation
    python scripts/mutation_check.py models       only the model pipeline's (or: backtest, lob, live)

A test suite that passes proves little until it has been seen to fail. Each mutation below is a
bug that would quietly flatter results, and the tests must fail for every one. The source is
restored afterwards, even if the run is interrupted.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "quantlab"

BACKTEST = "tests/test_backtest.py"
MODELS = "tests/test_models.py"
LOB = "tests/test_lob.py"
LIVE = "tests/test_live.py"

MUTATIONS = [
    # ---------------------------------------------------------------- Stage 3: the backtester
    ("fills at the decision's close", "backtest/broker.py",
     "reference = feed.open[i, j]", "reference = feed.close[i - 1, j]", BACKTEST),
    ("impact from the session's own volume", "backtest/feed.py",
     "adv[rows, j] = lag(rolling_mean(x.dv, self.window), 1)", "adv[rows, j] = rolling_mean(x.dv, self.window)",
     BACKTEST),
    ("waiting orders ignore splits", "backtest/broker.py",
     "order.quantity *= self.feed.split[session, self.feed.column[order.symbol]]", "pass", BACKTEST),
    ("targets ignore splits", "backtest/engine.py",
     "self.targets[j] *= split[j]", "pass", BACKTEST),
    ("shorts do not pay dividends", "backtest/portfolio.py",
     "paid = float(self.shares @ dividend)", "paid = float(np.maximum(self.shares, 0) @ dividend)", BACKTEST),
    ("sales get a better price, not a worse one", "backtest/broker.py",
     "side = 1.0 if quantity > 0 else -1.0", "side = 1.0", BACKTEST),
    ("borrow charged on longs too", "backtest/portfolio.py",
     "short = self.shares < 0", "short = self.shares != 0", BACKTEST),
    # ---------------------------------------------------------------- Stage 4: the model pipeline
    ("k-fold without purging", "models/cv.py",
     "train &= ~overlaps(t0, end, first, horizon)", "train &= True", MODELS),
    ("no embargo after the test fold", "models/cv.py",
     "train &= ~((t0 > horizon) & (t0 <= after[-1]))", "train &= True", MODELS),
    ("walk-forward trains on labels not yet known", "models/cv.py",
     "mask = final < first", "mask = t0 < first", MODELS),
    ("each fold trains up to the end of its block", "models/experiment.py",
     "train = splitter.train_mask(x.t0, x.end, first, x.calendar)",
     "train = splitter.train_mask(x.t0, x.end, last, x.calendar)", MODELS),
    ("target ranked against labels not yet final", "models/experiment.py",
     'target = cross_sectional_ranks(frame[["label"]])["label"].to_numpy()',
     'target = cross_sectional_ranks(self.frame[["label"]])["label"].to_numpy()[rows]', MODELS),
    ("sample weights from every label in the data", "models/experiment.py",
     "w = window_weights(self.entry[rows], self.t1[rows], self.symbols[rows], self.calendar)",
     'w = self.frame["weight"].to_numpy()[rows]', MODELS),
    ("early stopping on rows that overlap the fit", "models/preprocess.py",
     "return self.take(self.end < first), self.take(self.t0 >= first)",
     "return self.take(self.t0 < first), self.take(self.t0 >= first)", MODELS),
    ("LSTM windows reach one day ahead", "models/neural.py",
     "np.arange(1 - self.lookback, 1)", "np.arange(2 - self.lookback, 2)", MODELS),
    # ---------------------------------------------------------------- Stage 5: order books
    ("a row sees a frame that arrived after it", "lob/features.py",
     "while grid < t:", "while grid < t - 50_000_000:", LOB),
    ("order flow at the ask counted the wrong way", "lob/features.py",
     "- (aq if ask <= pa else 0) + (paq if ask >= pa else 0)", "+ (aq if ask <= pa else 0) - (paq if ask >= pa else 0)",
     LOB),
    ("z-scores fitted on the rows being predicted too", "models/experiment.py",
     "context = zscores(self.raw, self.raw.iloc[self.rows[rows]])", "context = zscores(self.raw, self.raw)", LOB),
    ("trades resent in a snapshot counted twice", "lob/store.py",
     'trades = (trades.drop_duplicates(["symbol", "id"], keep="first")', "trades = (trades", LOB),
    ("features run on across frames that were lost", "lob/store.py",
     "here = segment + (lost or connection != last_connection)", "here = segment + (connection != last_connection)",
     LOB),
    ("a gzip member written without its check", "lob/recorder.py",
     "if zlib.decompress(member, 31) == data:", "if True:", LOB),
    # ---------------------------------------------------------------- Stage 6: live trading
    ("a live grid step sees the frame after it", "live/feed.py",
     "        else:\n            self.sample_before(t, on_grid)\n        self._apply(t, frame)\n",
     "        self._apply(t, frame)\n        if not started:\n            self.sample_before(t, on_grid)\n", LIVE),
    ("live features count a resent trade twice", "live/feed.py",
     "if key in self.seen:", "if False:", LIVE),
    ("paper fills at the mid, not across the spread", "live/trader.py",
     "touch = request.ask if request.side > 0 else request.bid", "touch = request.mid", LIVE),
    ("fills booked with the cash the wrong way", "live/trader.py",
     "self.cash -= side * m.price * m.quantity", "self.cash += side * m.price * m.quantity", LIVE),
    ("a halt that does not flatten", "live/trader.py",
     "self.flatten(self.now, reason)", "pass", LIVE),
    ("an exit that keeps missing never goes at market", "live/trader.py",
     'if why == "flatten" or position.misses >= s.exit_tries:', 'if why == "flatten":', LIVE),
    ("buying more counts as getting out", "live/risk.py",
     "reduces = here.position != 0 and side == -_sign(here.position) and quantity <= abs(here.position)",
     "reduces = here.position != 0 and quantity <= abs(here.position)", LIVE),
    ("stale market data checked in the wrong unit", "live/risk.py",
     "if data_age_ms > limits.stale_ms:", "if data_age_ms > limits.stale_ms * 1000:", LIVE),
    ("a failed disk goes unnoticed", "live/runner.py",
     "self.failed = str(error)", "pass", LIVE),
    ("the dashboard's path hidden by its module's name", "live/commands.py",
     "from .dashboard import render  # noqa: F401", "from . import dashboard  # noqa: F401", LIVE),
]


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    chosen = [m for m in MUTATIONS if only is None or only in m[4]]
    missed = 0
    for name, file, old, new, tests in chosen:
        path = SOURCE / file
        original = path.read_text(encoding="utf-8")
        if original.count(old) != 1:
            print(f"{name}: the code to mutate has changed, update this script")
            return 2
        path.write_text(original.replace(old, new), encoding="utf-8")
        try:
            run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", tests],
                                 cwd=ROOT, capture_output=True, text=True)
        finally:
            path.write_text(original, encoding="utf-8")
        failed = next((line[7:].split(" - ")[0] for line in run.stdout.splitlines() if line.startswith("FAILED")), "")
        caught = run.returncode != 0
        missed += not caught
        print(f"{'caught' if caught else 'MISSED':7} {name:46} {failed}", flush=True)
    print(f"{len(chosen) - missed} of {len(chosen)} planted bugs caught")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
