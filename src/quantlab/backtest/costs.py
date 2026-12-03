"""What trading costs.

* **Commission**, the way a broker bills it: Interactive Brokers' fixed pricing is $0.005 a share,
  at least $1 and at most 1% of the trade's value.
* **Half the bid-ask spread**, paid on every trade that crosses it.
* **Market impact**, the square-root law (Almgren et al. 2005, Toth et al. 2011): buying ``Q``
  dollars of a stock that trades ``V`` dollars a day, with daily volatility ``sigma``, moves the
  price against you by about ``impact * sigma * sqrt(Q / V)``. Doubling the trade costs about 41%
  more per share, which is what limits how much money a strategy can run.
* **Borrow fee** on the market value of short positions, charged daily.

The broker evaluates impact with the volatility and average volume *before* the trade's session:
at the open nobody knows how much will trade that day.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CostModel:
    commission_per_share: float = 0.005
    commission_min: float = 1.0
    commission_max_rate: float = 0.01      # of the trade's value
    half_spread_bps: float = 5.0           # large caps at the open; 1 bp = 0.01%
    impact: float = 1.0                    # square-root law coefficient
    borrow_bps: float = 50.0               # per year, on short market value

    @classmethod
    def free(cls) -> "CostModel":
        return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def commission(self, shares: float, value: float) -> float:
        """Commission on a trade of ``shares`` shares worth ``value`` dollars."""
        if shares == 0:
            return 0.0
        fee = max(self.commission_per_share * abs(shares), self.commission_min)
        cap = self.commission_max_rate * abs(value) if self.commission_max_rate else math.inf
        return min(fee, cap)

    def slippage(self, value: float, sigma: float, adv: float) -> tuple[float, float]:
        """Fractions of the price lost to the spread and to market impact on a trade of ``value``
        dollars, given the stock's daily volatility and average daily dollar volume. Impact is NaN
        when it is needed but the stock has no volume history."""
        spread = self.half_spread_bps / 1e4
        if self.impact == 0 or value == 0:
            return spread, 0.0
        if not (sigma >= 0 and adv > 0):
            return spread, math.nan
        return spread, self.impact * sigma * math.sqrt(abs(value) / adv)

    def borrow_rate(self, periods: int = 252) -> float:
        """Fee per session on a dollar of short market value."""
        return self.borrow_bps / 1e4 / periods

    def to_dict(self) -> dict:
        return asdict(self)
