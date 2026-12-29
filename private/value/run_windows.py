"""
Value on the jumbo book.

Value is value inside a handcraft group. The relative price is the
instrument's normalised price minus the group's normalised price. The
forecast is the negative of that relative price's change over five years,
smoothed over 32 days, times 7.27, and capped at +/-20. The position is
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

import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))
sys.path.insert(0, os.path.join(ROOT, "private/portfolio_risk"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from performance_stats import BUSINESS_DAYS_IN_YEAR
from normalised_price import calculate_normalised_price
from relative_price import relative_price_for_instrument
import window_loop

HORIZON_YEARS = 5
SMOOTH_SPAN = 32
VALUE_SCALAR = 7.27
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Value inside each handcraft group. Negative of the five-year relative outperformance, "
    "smoothed over 32 days, times 7.27, cap +/-20, then a 10%% buffer. "
    "Costs included, rolls excluded. Ran %d instruments."
)


def attach_forecasts(prepared):
    normalised = {}
    groupings = {}
    for item in prepared:
        normalised[item["stub"]] = calculate_normalised_price(
            adjusted_price=item["frame"]["adjusted"],
            instrument_risk=item["risk"],
        )
        groupings.setdefault(item["group"], []).append(item["stub"])
    horizon_days = int(BUSINESS_DAYS_IN_YEAR * HORIZON_YEARS)
    for group, names in groupings.items():
        panel = pd.concat([normalised[stub] for stub in names], axis=1, sort=True).ffill()
        asset_class_price = panel.diff().mean(axis=1).cumsum()
        asset_class_prices = {stub: asset_class_price for stub in names}
        for stub in names:
            relative_price = relative_price_for_instrument(
                instrument_code=stub,
                normalised_price_dict=normalised,
                asset_class_price_dict=asset_class_prices,
            )
            outperformance = (relative_price - relative_price.shift(horizon_days)) / float(horizon_days)
            smoothed = (-outperformance).ewm(span=SMOOTH_SPAN, min_periods=1).mean()
            forecast = (smoothed * VALUE_SCALAR).clip(-20, 20).fillna(0.0)
            for item in prepared:
                if item["stub"] == stub:
                    item["forecast"] = forecast
                    break


def position_for(average, item):
    optimal = (item["forecast"] * average / 10).reindex(average.index)
    return window_loop.buffer_position(optimal, average)


def main():
    prepared = window_loop.load_book(require_carry=False)
    attach_forecasts(prepared)
    window_loop.run_books(
        prepared,
        position_for,
        "Value, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
