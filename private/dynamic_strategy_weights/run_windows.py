"""
Dynamic strategy weights on the jumbo book.

Equities use a forecast that is 10% trend and 90% carry. Trend is the equal
mix of EWMAC at speeds 16, 32, and 64. Carry is the equal mix of spans 5, 20,
60, and 120. Every other asset class uses the equal mix of those seven rules.
Each mix is capped at +/-20. The position is that forecast times the
variable-risk position, divided by 10, then a 10% no-trade buffer.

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

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))
sys.path.insert(0, os.path.join(ROOT, "private/portfolio_risk"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from combined import calculate_combined_forecast
import window_loop

CARRY_RULES = [
    dict(function="carry", span=5),
    dict(function="carry", span=20),
    dict(function="carry", span=60),
    dict(function="carry", span=120),
]
EWMAC_RULES = [
    dict(function="ewmac", fast_span=16),
    dict(function="ewmac", fast_span=32),
    dict(function="ewmac", fast_span=64),
]
COMBINED_RULES = CARRY_RULES + EWMAC_RULES
EQUITY_TREND_WEIGHT = 0.10
EQUITY_CARRY_WEIGHT = 0.90
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Equities are 10%% trend and 90%% carry, EWMAC 16, 32, and 64 and carry spans 5, 20, 60, and 120. "
    "Other classes use those seven rules equally, FDM 1.29. Cap +/-20, then a 10%% buffer. "
    "Costs included, rolls excluded. Ran %d instruments."
)


def equity_forecast(item):
    # 10% of the trend forecast and 90% of the carry forecast. Each block
    # is the equal-weight capped mix from combined, including its own FDM.
    trend = calculate_combined_forecast(
        stdev_ann_perc=item["risk"],
        carry_price=item["carry"],
        adjusted_price=item["frame"]["adjusted"],
        rule_spec=EWMAC_RULES,
    )
    carry_forecast = calculate_combined_forecast(
        stdev_ann_perc=item["risk"],
        carry_price=item["carry"],
        adjusted_price=item["frame"]["adjusted"],
        rule_spec=CARRY_RULES,
    )
    return EQUITY_TREND_WEIGHT * trend + EQUITY_CARRY_WEIGHT * carry_forecast


def attach_forecasts(prepared):
    for item in prepared:
        if item["group"] == "Equity":
            item["forecast"] = equity_forecast(item)
        else:
            item["forecast"] = calculate_combined_forecast(
                stdev_ann_perc=item["risk"],
                carry_price=item["carry"],
                adjusted_price=item["frame"]["adjusted"],
                rule_spec=COMBINED_RULES,
            )


def position_for(average, item):
    optimal = (item["forecast"] * average / 10).reindex(average.index)
    return window_loop.buffer_position(optimal, average)


def main():
    prepared = window_loop.load_book(require_carry=True)
    attach_forecasts(prepared)
    window_loop.run_books(
        prepared,
        position_for,
        "Dynamic strategy weights, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
