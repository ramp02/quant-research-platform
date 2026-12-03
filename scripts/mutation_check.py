"""Plants one bookkeeping bug at a time in the backtester and checks that the tests catch it.

    python scripts/mutation_check.py

A test suite that passes proves little until it has been seen to fail: each mutation below is a
realistic bug, and the backtest tests must fail for every one. The source is restored afterwards.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "quantlab" / "backtest"

MUTATIONS = [
    ("fills at the decision's close", "broker.py",
     "reference = feed.open[i, j]", "reference = feed.close[i - 1, j]"),
    ("impact from the session's own volume", "feed.py",
     "adv[rows, j] = lag(rolling_mean(x.dv, self.window), 1)", "adv[rows, j] = rolling_mean(x.dv, self.window)"),
    ("waiting orders ignore splits", "broker.py",
     "order.quantity *= self.feed.split[session, self.feed.column[order.symbol]]", "pass"),
    ("targets ignore splits", "engine.py",
     "self.targets[j] *= split[j]", "pass"),
    ("shorts do not pay dividends", "portfolio.py",
     "paid = float(self.shares @ dividend)", "paid = float(np.maximum(self.shares, 0) @ dividend)"),
    ("sales get a better price, not a worse one", "broker.py",
     "side = 1.0 if quantity > 0 else -1.0", "side = 1.0"),
    ("borrow charged on longs too", "portfolio.py",
     "short = self.shares < 0", "short = self.shares != 0"),
]


def main() -> int:
    missed = 0
    for name, file, old, new in MUTATIONS:
        path = SOURCE / file
        original = path.read_text(encoding="utf-8")
        if original.count(old) != 1:
            print(f"{name}: the code to mutate has changed, update this script")
            return 2
        path.write_text(original.replace(old, new), encoding="utf-8")
        try:
            run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                                  "tests/test_backtest.py"], cwd=ROOT, capture_output=True, text=True)
        finally:
            path.write_text(original, encoding="utf-8")
        failed = next((line[7:].split(" - ")[0] for line in run.stdout.splitlines() if line.startswith("FAILED")), "")
        caught = run.returncode != 0
        missed += not caught
        print(f"{'caught' if caught else 'MISSED':7} {name:42} {failed}")
    print(f"{len(MUTATIONS) - missed} of {len(MUTATIONS)} planted bugs caught")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
