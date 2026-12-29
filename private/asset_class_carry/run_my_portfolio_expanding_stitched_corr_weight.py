"""
Asset-class carry on my portfolio, with expanding calendar-year windows and
correlation weights.

Asset-class carry is relative carry inside an asset class. Weights come from the
portfolio handcraft of in-sample Portfolio risk unit returns.
"""

import os
import sys

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))

import expanding_later

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "Relative carry uses the previous day's smoothed carry and the previous day's asset-class median.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def main():
    expanding_later.run_forecast_strategy(
        20,
        OUT_DIR,
        dict(
            out_dir=OUT_DIR,
            strategy="Asset-class carry, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Asset-class carry my portfolio, stitched expanding calendar years, correlation weights",
            method="Asset-class carry is relative carry. Smoothed carry over 90 days is compared with the median of the same handcraft group, multiplied by 50, and capped at +/-20. The position uses a 10% no-trade buffer.",
            rule_line="Relative carry, span 90, scalar 50, cap +/-20, times the position divided by 10, then a 10% no-trade buffer. Costs included, rolls excluded.",
            costs="jumbo instrument config cash cost for jumbo markets; added-market cash cost is copied spread times multiplier plus commission; both scaled by prior price volatility; no roll costs",
            data_notes=NOTES,
        ),
    )


if __name__ == "__main__":
    main()
