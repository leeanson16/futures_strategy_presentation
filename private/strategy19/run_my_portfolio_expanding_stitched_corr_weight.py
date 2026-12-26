"""
Strategy 19 on my portfolio, with expanding calendar-year windows and
correlation weights.

Strategy 19 is cross-sectional trend. Each horizon scalar is estimated from
forecasts known before the out-of-sample year. Weights come from the chapter
4 handcraft of in-sample Strategy 4 unit returns.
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
    "Each horizon scalar is estimated from forecasts known before the out-of-sample year, then held through that year.",
    "Risk, FX, the relative price, and the forecast used on a date come from data before that date.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def main():
    expanding_later.run_forecast_strategy(
        19,
        OUT_DIR,
        dict(
            out_dir=OUT_DIR,
            strategy="Strategy nineteen, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Strategy 19 my portfolio, stitched expanding calendar years, correlation weights",
            method="Strategy 19 is cross-sectional trend inside each handcraft group. Horizons 5, 10, 20, 40, 80, and 160 are scaled from in-sample forecasts so the pooled standard deviation is 10. Equal weights, FDM 1.26, cap +/-20, then a 10% no-trade buffer.",
            rule_line="Cross-sectional trend, horizons 5 to 160, scalar from in-sample forecasts, FDM 1.26, cap +/-20, then a 10% no-trade buffer. Costs included, rolls excluded.",
            costs="jumbo instrument config cash cost for jumbo markets; added-market cash cost is copied spread times multiplier plus commission; both scaled by prior price volatility; no roll costs",
            data_notes=NOTES,
        ),
    )


if __name__ == "__main__":
    main()
