"""
Acceleration on my portfolio, with expanding calendar-year windows and
correlation weights.

Acceleration is acceleration. Weights come from the portfolio handcraft of
in-sample Portfolio risk unit returns.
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
    "The acceleration forecast used on a date comes from prices and volatility before that date.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def main():
    expanding_later.run_forecast_strategy(
        23,
        OUT_DIR,
        dict(
            out_dir=OUT_DIR,
            strategy="Acceleration, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Acceleration my portfolio, stitched expanding calendar years, correlation weights",
            method="Acceleration is acceleration. Fast spans 8, 16, 32, and 64 use the sheet scalars, FDM 1.55, and a cap of +/-20. The position uses a 10% no-trade buffer.",
            rule_line="Acceleration spans 8, 16, 32, and 64, FDM 1.55, cap +/-20, times the position divided by 10, then a 10% no-trade buffer. Costs included, rolls excluded.",
            costs="jumbo instrument config cash cost for jumbo markets; added-market cash cost is copied spread times multiplier plus commission; both scaled by prior price volatility; no roll costs",
            data_notes=NOTES,
        ),
    )


if __name__ == "__main__":
    main()
