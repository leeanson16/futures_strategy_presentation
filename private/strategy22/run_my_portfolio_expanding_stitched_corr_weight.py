"""
Strategy 22 on my portfolio, with expanding calendar-year windows and
correlation weights.

Strategy 22 is value inside an asset class. Weights come from the chapter 4
handcraft of in-sample Strategy 4 unit returns.
"""

import os
import sys

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "strategy4"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))

import expanding_later

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "The value forecast used on a date comes from the relative price before that date.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def main():
    expanding_later.run_forecast_strategy(
        22,
        OUT_DIR,
        dict(
            out_dir=OUT_DIR,
            strategy="Strategy twenty two, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Strategy 22 my portfolio, stitched expanding calendar years, correlation weights",
            method="Strategy 22 is value. The five-year change in the relative price inside the handcraft group is smoothed over 32 days, multiplied by 7.27, and capped at +/-20. The position uses a 10% no-trade buffer.",
            rule_line="Value, five-year relative price change, span 32, scalar 7.27, cap +/-20, times the position divided by 10, then a 10% no-trade buffer. Costs included, rolls excluded.",
            costs="jumbo instrument config cash cost for jumbo markets; added-market cash cost is copied spread times multiplier plus commission; both scaled by prior price volatility; no roll costs",
            data_notes=NOTES,
        ),
    )


if __name__ == "__main__":
    main()
