"""
Asset-class normalised price on the jumbo book.

Asset-class normalised price follows the asset-class trend. Each instrument's normalised
price is the cumulative 100 times its price change divided by its daily
price volatility. The asset-class price is the cumulative average of those
normalised changes inside one handcraft group. The forecast is an equal
mix of EWMAC speeds 2, 4, 8, 16, 32, and 64 on that asset-class price,
divided by the instrument's own daily price volatility, scaled by 1.26,
and capped at +/-20. The position is that forecast times the variable-risk
position, divided by 10, then a 10% no-trade buffer. Profits use the
adjusted futures price.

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

from trading_costs import ewmac
from normalised_price import calculate_normalised_price
from asset_class_normalised_price import get_normalised_price_for_asset_class
import window_loop

FAST_SPANS = [2, 4, 8, 16, 32, 64]
FORECAST_SCALAR = {64: 1.91, 32: 2.79, 16: 4.1, 8: 5.95, 4: 8.53, 2: 12.1}
FORECAST_DIVERSIFICATION_MULTIPLIER = 1.26
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "EWMAC 2, 4, 8, 16, 32, and 64 on the asset-class normalised price, divided by the instrument's own daily volatility. "
    "FDM 1.26, cap +/-20, then a 10%% buffer. Profits use the adjusted price. "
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
    class_ewmac = {}
    for group in groupings:
        asset_class_price = get_normalised_price_for_asset_class(
            asset_class=group,
            normalised_price_dict=normalised,
            asset_class_groupings=groupings,
        )
        class_ewmac[group] = dict(
            [
                (span, ewmac(asset_class_price, fast_span=span, slow_span=span * 4))
                for span in FAST_SPANS
            ]
        )
    for item in prepared:
        daily_vol = item["risk"].daily_risk_price_terms()
        scaled = []
        for span in FAST_SPANS:
            risk_adjusted = class_ewmac[item["group"]][span] / daily_vol
            scaled.append((risk_adjusted * FORECAST_SCALAR[span]).clip(-20, 20))
        average = pd.concat(scaled, axis=1, sort=False).mean(axis=1)
        item["forecast"] = (average * FORECAST_DIVERSIFICATION_MULTIPLIER).clip(-20, 20)


def position_for(average, item):
    optimal = (item["forecast"] * average / 10).reindex(average.index)
    return window_loop.buffer_position(optimal, average)


def main():
    prepared = window_loop.load_book(require_carry=True)
    attach_forecasts(prepared)
    window_loop.run_books(
        prepared,
        position_for,
        "Asset-class normalised price, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
