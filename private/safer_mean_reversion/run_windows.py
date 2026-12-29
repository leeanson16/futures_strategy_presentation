"""
Safer mean reversion on the jumbo book.

The equilibrium is an exponentially weighted average of the adjusted price
with centre of mass 5. The raw forecast is 9.3 times the gap between that
equilibrium and the price, divided by the daily price standard deviation.
The forecast is set to zero when its sign disagrees with EWMAC 16, then
multiplied by the risk regime volatility attenuation, and capped at +/-20.
A position whose sign disagrees with EWMAC 16 is closed. The position is
that forecast times the variable-risk position, divided by 10, then a 10%
no-trade buffer. The example uses hourly bars. This book has daily prices,
so the forecast is marked to the daily close.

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

from performance_stats import BUSINESS_DAYS_IN_YEAR
from forecast_strength import calculate_forecast_for_ewmac
from buffering import apply_buffer_single_period
from risk_regime import get_attenuation
import risk_regime
import window_loop

FORECAST_SCALAR = 9.3
EQUILIBRIUM_COM = 5
EWMAC_SPAN = 16
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Fast mean reversion, centre of mass 5, scalar 9.3. Zero when the sign disagrees with EWMAC 16, "
    "then the risk regime vol attenuation, cap +/-20. A position that fights EWMAC 16 is closed, "
    "then a 10%% buffer. Marked on the daily close. Costs included, rolls excluded. Ran %d instruments."
)


def _quantile_of_points_in_data_series(data_series):
    # Same definition as risk regime: past values strictly below the current
    # value, divided by the number of points so far. NaNs never count as lower.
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


risk_regime.quantile_of_points_in_data_series = _quantile_of_points_in_data_series


def _flat_if_against_trend(position, trend_sign):
    if position == 0 or pd.isna(trend_sign):
        return position
    if trend_sign == 0 or np.sign(position) != trend_sign:
        return 0.0
    return position


def buffer_position(optimal_position, average_position, trend_sign, buffer_size=0.10):
    buffer = average_position.abs() * buffer_size
    upper = (optimal_position + buffer).ffill().round()
    lower = (optimal_position - buffer).ffill().round()
    use_optimal = optimal_position.ffill()
    signs = trend_sign.reindex(optimal_position.index).ffill()
    current = use_optimal.iloc[0]
    if pd.isna(current):
        current = 0.0
    current = _flat_if_against_trend(current, signs.iloc[0])
    buffered = [current]
    upper_values = upper.to_numpy()
    lower_values = lower.to_numpy()
    sign_values = signs.to_numpy()
    for idx in range(1, len(optimal_position)):
        current = apply_buffer_single_period(current, upper_values[idx], lower_values[idx])
        current = _flat_if_against_trend(current, sign_values[idx])
        buffered.append(current)
    return pd.Series(buffered, index=optimal_position.index)


def mean_reversion_forecast(adjusted_price, current_price, risk):
    price = adjusted_price.dropna()
    spot = current_price.reindex(price.index).ffill()
    vol = pd.Series(risk).reindex(price.index).ffill()
    equilibrium = price.ewm(com=EQUILIBRIUM_COM).mean()
    sigma_p = vol * spot / (BUSINESS_DAYS_IN_YEAR ** 0.5)
    gap = equilibrium - price
    scaled = gap / sigma_p.replace(0.0, np.nan) * FORECAST_SCALAR
    raw = scaled.replace([np.inf, -np.inf], np.nan)
    ewmac = calculate_forecast_for_ewmac(
        adjusted_price=price, stdev_ann_perc=risk, fast_span=EWMAC_SPAN
    )
    ewmac = ewmac.reindex(raw.index).ffill()
    attenuation = get_attenuation(risk).reindex(raw.index).ffill()
    trend_sign = np.sign(ewmac)
    agreed = np.sign(raw) == trend_sign
    overlaid = raw.where(agreed, 0.0) * attenuation
    forecast = overlaid.replace([np.inf, -np.inf], np.nan).clip(-20, 20)
    return forecast, trend_sign


def position_for(average, item):
    optimal = (item["forecast"] * average / 10).reindex(average.index)
    return buffer_position(optimal, average, item["trend_sign"])


def main():
    prepared = window_loop.load_book(require_carry=False)
    for item in prepared:
        forecast, trend_sign = mean_reversion_forecast(
            item["frame"]["adjusted"], item["frame"]["underlying"], item["risk"]
        )
        item["forecast"] = forecast
        item["trend_sign"] = trend_sign
    window_loop.run_books(
        prepared,
        position_for,
        "Safer mean reversion, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
