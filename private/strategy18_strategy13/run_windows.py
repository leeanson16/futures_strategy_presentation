"""
Strategy 18 with the strategy 13 volatility attenuation, on the jumbo book.

The forecast is the strategy 18 asset-class trend: EWMAC 2, 4, 8, 16, 32,
and 64 on the handcraft group price, divided by the instrument's own daily
price volatility. Strategy 13 then multiplies each of those EWMAC values by
2 - 1.5 times the expanding quantile of the instrument's volatility over its
ten-year average, smoothed over 10 days. The scalar and the +/-20 cap come
after that scaling. The six speeds are averaged, multiplied by 1.26, and
capped at +/-20. The position is that forecast times the variable-risk
position, divided by 10, then a 10% no-trade buffer.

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

import chapter13
from chapter5 import ewmac
from chapter17 import calculate_normalised_price
from chapter18 import get_normalised_price_for_asset_class
import window_book

FAST_SPANS = [2, 4, 8, 16, 32, 64]
FORECAST_SCALAR = {64: 1.91, 32: 2.79, 16: 4.1, 8: 5.95, 4: 8.53, 2: 12.1}
FORECAST_DIVERSIFICATION_MULTIPLIER = 1.26
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Strategy 18 EWMAC 2, 4, 8, 16, 32, and 64 on the asset-class normalised price, divided by the instrument's own daily volatility. "
    "Each EWMAC is multiplied by the strategy 13 attenuation, 2 - 1.5 times the expanding volatility quantile over ten years, smoothed over 10 days, before the forecast scalar. "
    "FDM 1.26, cap +/-20, then a 10%% buffer. Profits use the adjusted price. "
    "Costs included, rolls excluded. Ran %d instruments."
)


def quantile_of_points_in_data_series(data_series):
    # The chapter 13 scan is too slow on the jumbo book. Same ranks, counted as the series grows.
    values = np.asarray(data_series, dtype=float)
    valid_idx = np.flatnonzero(~np.isnan(values))
    valid = values[valid_idx]
    order = np.argsort(valid, kind="mergesort")
    rank_of_sorted = np.empty(len(valid), dtype=np.int64)
    rank = 0
    previous = None
    for position, value in enumerate(valid[order]):
        if previous is None or value != previous:
            rank += 1
            previous = value
        rank_of_sorted[position] = rank
    ranks = np.empty(len(valid), dtype=np.int64)
    ranks[order] = rank_of_sorted
    tree = np.zeros(rank + 1, dtype=np.int64)
    results = np.zeros(len(values), dtype=float)
    seen = 0
    for row, value in enumerate(values):
        if np.isnan(value):
            continue
        current_rank = int(ranks[seen])
        count_below = 0
        index = current_rank - 1
        while index > 0:
            count_below += tree[index]
            index -= index & -index
        results[row] = count_below / (row + 1)
        index = current_rank
        while index < len(tree):
            tree[index] += 1
            index += index & -index
        seen += 1
    return pd.Series(results, index=data_series.index)


chapter13.quantile_of_points_in_data_series = quantile_of_points_in_data_series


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
        attenuation = chapter13.get_attenuation(item["risk"])
        scaled = []
        for span in FAST_SPANS:
            risk_adjusted = class_ewmac[item["group"]][span] / daily_vol
            attenuated = risk_adjusted * attenuation.reindex(risk_adjusted.index).ffill()
            scaled.append((attenuated * FORECAST_SCALAR[span]).clip(-20, 20))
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
        "Strategy 18 with strategy 13 volatility attenuation, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
