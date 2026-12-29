"""
Normalised price on the jumbo book.

Normalised price is carry and trend on normalised prices. The trend rules are
EWMAC at speeds 16, 32, and 64, applied to the normalised price. Carry is
the equal mix of spans 5, 20, 60, and 120. The seven rules have equal
weight. The mix uses the seven-rule forecast diversification multiplier
and is capped at +/-20. The position is that forecast times the
variable-risk position, divided by 10, then a 10% no-trade buffer. Profits
use the adjusted futures price.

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
from normalised_price import calculate_normalised_price
import window_loop

RULE_SPEC = [
    dict(function="carry", span=5),
    dict(function="carry", span=20),
    dict(function="carry", span=60),
    dict(function="carry", span=120),
    dict(function="ewmac", fast_span=16),
    dict(function="ewmac", fast_span=32),
    dict(function="ewmac", fast_span=64),
]
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Equal mix of carry spans 5, 20, 60, and 120 and EWMAC 16, 32, and 64 on the normalised price. "
    "FDM 1.29, cap +/-20, then a 10%% buffer. Profits use the adjusted price. "
    "Costs included, rolls excluded. Ran %d instruments."
)


def attach_forecasts(prepared):
    for item in prepared:
        normalised = calculate_normalised_price(
            adjusted_price=item["frame"]["adjusted"],
            instrument_risk=item["risk"],
        )
        item["forecast"] = calculate_combined_forecast(
            stdev_ann_perc=item["risk"],
            carry_price=item["carry"],
            adjusted_price=normalised,
            rule_spec=RULE_SPEC,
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
        "Normalised price, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
