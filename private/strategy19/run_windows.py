"""
Strategy 19 on the jumbo book.

Strategy 19 is the cross-sectional trend. Each instrument's normalised
price is the cumulative 100 times its price change divided by its daily
price volatility. The asset-class price is the cumulative average of those
normalised changes inside one handcraft group. The relative price is the
instrument's normalised price minus that asset-class price. For a horizon
of H days the raw forecast is the average outperformance over those days,
then smoothed. The six horizons are 5, 10, 20, 40, 80, and 160 business
days, smoothed with spans 2, 3, 5, 10, 20, and 40. Each smoothed forecast
is scaled so its pooled standard deviation is 10, capped at +/-20, and the
six are averaged with equal weights and an FDM of 1.26, then capped at
+/-20. The position is that forecast times the variable-risk position,
divided by 10, then a 10% no-trade buffer. Profits use the adjusted price.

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

import numpy as np
import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))
sys.path.insert(0, os.path.join(ROOT, "private/strategy4"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chapter17 import calculate_normalised_price
from chapter18 import get_normalised_price_for_asset_class
from chapter19 import relative_price_for_instrument
import window_book

HORIZONS = [(5, 2), (10, 3), (20, 5), (40, 10), (80, 20), (160, 40)]
FORECAST_DIVERSIFICATION_MULTIPLIER = 1.26
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Relative outperformance over 5, 10, 20, 40, 80, and 160 days, smoothed with spans 2, 3, 5, 10, 20, and 40. "
    "Equal weights, FDM 1.26, cap +/-20, then a 10%% buffer. Profits use the adjusted price. "
    "Costs included, rolls excluded. Ran %d instruments."
)


def average_outperformance(relative_price, horizon, smooth):
    raw = (relative_price - relative_price.shift(horizon)) / float(horizon)
    return raw.ewm(span=smooth, min_periods=1).mean()


def attach_forecasts(prepared):
    normalised = {}
    groupings = {}
    for item in prepared:
        normalised[item["stub"]] = calculate_normalised_price(
            adjusted_price=item["frame"]["adjusted"],
            instrument_risk=item["risk"],
        )
        groupings.setdefault(item["group"], []).append(item["stub"])
    rules = {}
    for group in groupings:
        asset_class_price = get_normalised_price_for_asset_class(
            asset_class=group,
            normalised_price_dict=normalised,
            asset_class_groupings=groupings,
        )
        asset_class_prices = {stub: asset_class_price for stub in groupings[group]}
        for stub in groupings[group]:
            relative_price = relative_price_for_instrument(
                instrument_code=stub,
                normalised_price_dict=normalised,
                asset_class_price_dict=asset_class_prices,
            )
            rules[stub] = dict(
                [
                    (horizon, average_outperformance(relative_price, horizon, smooth))
                    for horizon, smooth in HORIZONS
                ]
            )
    scalars = {}
    for horizon, _smooth in HORIZONS:
        pooled = np.concatenate(
            [
                rules[item["stub"]][horizon].dropna().to_numpy()
                for item in prepared
                if rules[item["stub"]][horizon].notna().any()
            ]
        )
        scalars[horizon] = 10.0 / float(np.std(pooled, ddof=1))
    for item in prepared:
        scaled = []
        for horizon, _smooth in HORIZONS:
            scaled.append((rules[item["stub"]][horizon] * scalars[horizon]).clip(-20, 20))
        average = pd.concat(scaled, axis=1, sort=False).mean(axis=1)
        item["forecast"] = (average * FORECAST_DIVERSIFICATION_MULTIPLIER).clip(-20, 20)


def position_for(average, item):
    optimal = (item["forecast"] * average / 10).reindex(average.index)
    return window_book.buffer_position(optimal, average)


def main():
    prepared = window_book.load_book(require_carry=True)
    attach_forecasts(prepared)
    window_book.run_books(
        prepared,
        position_for,
        "Strategy 19, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
