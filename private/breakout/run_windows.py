"""
Breakout on the jumbo book.

Breakout is breakout. For horizons 10, 20, 40, 80, 160, and 320 the
forecast is the smoothed distance from the midpoint of the range, times
0.60, 0.67, 0.70, 0.73, 0.74, and 0.74. Each forecast is capped at +/-20.
The six are averaged, multiplied by 1.33, and capped again. The position is
that forecast times the variable-risk position, divided by 10, then a 10%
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

import numpy as np
import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))
sys.path.insert(0, os.path.join(ROOT, "private/portfolio_risk"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from breakout import calculate_forecast_for_breakout
import window_loop

BREAKOUTS = [(10, 0.60), (20, 0.67), (40, 0.70), (80, 0.73), (160, 0.74), (320, 0.74)]
FORECAST_DIVERSIFICATION_MULTIPLIER = 1.33
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Breakout horizons 10, 20, 40, 80, 160, and 320, scalars 0.60, 0.67, 0.70, 0.73, 0.74, and 0.74. "
    "Each cap +/-20, equal weights, FDM 1.33, cap +/-20, then a 10%% buffer. "
    "Costs included, rolls excluded. Ran %d instruments."
)


def breakout_forecast(adjusted_price):
    parts = []
    for horizon, scalar in BREAKOUTS:
        forecast = calculate_forecast_for_breakout(
            adjusted_price=adjusted_price,
            horizon=horizon,
            scalar=scalar,
        )
        forecast = forecast.replace([np.inf, -np.inf], np.nan).clip(-20, 20)
        parts.append(forecast)
    average = pd.concat(parts, axis=1).mean(axis=1)
    return (average * FORECAST_DIVERSIFICATION_MULTIPLIER).clip(-20, 20)


def position_for(average, item):
    optimal = (item["forecast"] * average / 10).reindex(average.index)
    return window_loop.buffer_position(optimal, average)


def main():
    prepared = window_loop.load_book(require_carry=False)
    for item in prepared:
        item["forecast"] = breakout_forecast(item["frame"]["adjusted"])
    window_loop.run_books(
        prepared,
        position_for,
        "Breakout, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
