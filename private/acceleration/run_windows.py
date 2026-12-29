"""
Acceleration on the jumbo book.

Acceleration is acceleration. The forecast is the change in a scaled EWMAC
over the fast span. The fast spans are 8, 16, 32, and 64, with scalars
1.87, 1.91, 1.98, and 2.05. Each forecast is capped at +/-20. The four are
averaged, multiplied by 1.55, and capped again. The position is that
forecast times the variable-risk position, divided by 10, then a 10%
no-trade buffer.

The book uses the grouped asset classes. One set of results fixes the volatility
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
sys.path.insert(0, os.path.join(ROOT, "private/portfolio_risk"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from acceleration import calculate_forecast_for_accel
import window_loop

ACCELS = [(8, 1.87), (16, 1.91), (32, 1.98), (64, 2.05)]
FORECAST_DIVERSIFICATION_MULTIPLIER = 1.55
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Acceleration on EWMAC fast spans 8, 16, 32, and 64, scalars 1.87, 1.91, 1.98, and 2.05. "
    "Each cap +/-20, equal weights, FDM 1.55, cap +/-20, then a 10%% buffer. "
    "Costs included, rolls excluded. Ran %d instruments."
)


def acceleration_forecast(adjusted_price, risk):
    parts = [
        calculate_forecast_for_accel(
            adjusted_price=adjusted_price,
            stdev_ann_perc=risk,
            scalar=scalar,
            fast_span=span,
        )
        for span, scalar in ACCELS
    ]
    average = pd.concat(parts, axis=1, sort=True).mean(axis=1)
    return (average * FORECAST_DIVERSIFICATION_MULTIPLIER).clip(-20, 20)


def position_for(average, item):
    optimal = (item["forecast"] * average / 10).reindex(average.index)
    return window_loop.buffer_position(optimal, average)


def main():
    prepared = window_loop.load_book(require_carry=False)
    for item in prepared:
        item["forecast"] = acceleration_forecast(item["frame"]["adjusted"], item["risk"])
    window_loop.run_books(
        prepared,
        position_for,
        "Acceleration, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
