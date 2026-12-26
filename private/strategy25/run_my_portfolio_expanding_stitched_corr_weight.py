"""
Strategy 25 on my portfolio, with expanding calendar-year windows and
correlation weights.

Strategy 25 is dynamic optimisation of the EWMAC 16, 32, and 64 book.
Weights come from the chapter 4 handcraft of in-sample Strategy 4 unit
returns, and those weights stay fixed through the following out-of-sample
year. The optimiser uses the previous week's correlation.
"""

import os
import sys

import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "strategy4"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))

import expanding_later

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "The forecast, risk, FX, and correlation used on a date come from data before that date.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def main():
    book, instruments, skipped = expanding_later.load_costed_book(False)
    prepared, unit_skipped, unit_returns = expanding_later.prepare_units(instruments)
    skipped = skipped + unit_skipped
    price_index = prepared[0]["frame"].index
    for item in prepared[1:]:
        price_index = price_index.union(item["frame"].index)
    prices = pd.DataFrame(index=price_index.sort_values())
    windows, stitched, stitched_precost, warmup_end, first_year, last_year, weight_rows = (
        expanding_later.expanding_strategy25(book, prepared, unit_returns, prices)
    )
    expanding_later.write_later_run(
        book,
        windows,
        stitched,
        stitched_precost,
        warmup_end,
        first_year,
        last_year,
        weight_rows,
        prepared,
        skipped,
        dict(
            out_dir=OUT_DIR,
            strategy="Strategy twenty five, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Strategy 25 my portfolio, stitched expanding calendar years, correlation weights",
            method="Strategy 25 is dynamic optimisation. The unrounded book is an equal mix of EWMAC 16, 32, and 64, capped at +/-20, times the Strategy 4 size. Each day a greedy search adds contracts to minimise tracking error plus 50 times the trade cost, then a 1% tracking-error buffer.",
            rule_line="Dynamic optimisation of EWMAC 16, 32, and 64. Tracking-error buffer 1%, shadow cost 50. Costs included, rolls excluded.",
            costs="jumbo instrument config cash cost for jumbo markets; added-market cash cost is copied spread times multiplier plus commission; both scaled by prior price volatility; no roll costs",
            data_notes=NOTES,
        ),
    )


if __name__ == "__main__":
    main()
