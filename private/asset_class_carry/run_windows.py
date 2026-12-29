"""
Asset-class carry on the jumbo book.

Asset-class carry is relative carry inside a handcraft group. Annualised carry is
smoothed over 90 days. The forecast is that series minus the median of the
same group, times 50, capped at +/-20. The position is the forecast times
the variable-risk position, divided by 10, then a 10% no-trade buffer.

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

from carry import calculate_smoothed_carry
import window_loop

CARRY_SPAN = 90
RELATIVE_CARRY_SCALAR = 50.0
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Relative carry inside each handcraft group. Smoothed span 90, minus the group median, "
    "times 50, cap +/-20, then a 10%% buffer. Costs included, rolls excluded. Ran %d instruments."
)


def attach_forecasts(prepared):
    smoothed = {}
    by_group = {}
    for item in prepared:
        smoothed[item["stub"]] = calculate_smoothed_carry(
            stdev_ann_perc=item["risk"],
            carry_price=item["carry"],
            span=CARRY_SPAN,
        )
        by_group.setdefault(item["group"], []).append(item["stub"])
    for item in prepared:
        names = by_group[item["group"]]
        panel = pd.concat({name: smoothed[name] for name in names}, axis=1, sort=True)
        median = panel.median(axis=1, skipna=True)
        relative = smoothed[item["stub"]] - median.reindex(smoothed[item["stub"]].index)
        item["forecast"] = (relative * RELATIVE_CARRY_SCALAR).clip(-20, 20)


def position_for(average, item):
    optimal = (item["forecast"] * average / 10).reindex(average.index)
    return window_loop.buffer_position(optimal, average)


def main():
    prepared = window_loop.load_book(require_carry=True)
    attach_forecasts(prepared)
    window_loop.run_books(
        prepared,
        position_for,
        "Asset-class carry, jumbo portfolio, grouped handcraft",
        METHOD,
        OUT_DIR,
    )


if __name__ == "__main__":
    main()
