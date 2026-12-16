"""
Strategy 24 on the jumbo book.

Strategy 24 is skew. The forecast is the negative skew of percentage
returns over 60, 120, and 240 days, smoothed, times 33.3, 37.2, and 39.2.
Each forecast is capped at +/-20. The three are averaged, multiplied by
1.26, and capped again. The position is that forecast times the
variable-risk position, divided by 10, then a 10% no-trade buffer.

The book uses the page 142 groups. One set of results fixes the volatility
class at 5.4%. The other gives every asset class the same share. The
multiplier is capped at 2.5. Capital is $50,000,000.

Each weighting is saved with and without the one-month wait, for 1970
through 2022-09-30 and for 2000-2021.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")

import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))
sys.path.insert(0, os.path.join(ROOT, "private/strategy4"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chapter24 import calculate_forecast_for_skew
import window_book

SKEWS = [(60, 33.3), (120, 37.2), (240, 39.2)]
FORECAST_DIVERSIFICATION_MULTIPLIER = 1.26
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Skew horizons 60, 120, and 240, scalars 33.3, 37.2, and 39.2. "
    "Each cap +/-20, equal weights, FDM 1.26, cap +/-20, then a 10%% buffer. "
    "Costs included, rolls excluded. Ran %d instruments."
)


def skew_forecast(adjusted_price, risk):
    parts = [
        calculate_forecast_for_skew(
            adjusted_price=adjusted_price,
            instrument_risk=risk,
            scalar=scalar,
            horizon=horizon,
        )
        for horizon, scalar in SKEWS
    ]
    average = pd.concat(parts, axis=1, sort=True).mean(axis=1)
    return (average * FORECAST_DIVERSIFICATION_MULTIPLIER).clip(-20, 20)


def position_for(average, item):
    optimal = (item["forecast"] * average / 10).reindex(average.index)
    return window_book.buffer_position(optimal, average)


def main():
    prepared = window_book.load_book(require_carry=False)
    for item in prepared:
        item["forecast"] = skew_forecast(item["frame"]["adjusted"], item["risk"])
    window_book.run_books(
        prepared,
        position_for,
        "Strategy 24, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
