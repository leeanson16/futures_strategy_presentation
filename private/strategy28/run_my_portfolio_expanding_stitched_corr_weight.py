"""
Strategy 28 on my portfolio, with expanding calendar-year windows and
correlation weights.

The book is the US 5-year versus US 10-year spread. One instrument has
correlation weight 1.
"""

import os
import sys

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))

import relative_value_expanding as expanding

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    expanding.run_book(
        dict(
            name="1.5us5_minus_us10",
            legs=["us10", "us5"],
            ratios=[-1.0, 1.5],
            start=None,
            rule=dict(function="carry", span=60),
            strategy="Strategy twenty eight, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Strategy 28 my portfolio, stitched expanding calendar years, correlation weights",
            method="Short one US 10-year and long 1.5 US 5-years. Carry 60, cap +/-20, times the position divided by 10, then a 10% no-trade buffer.",
            rule_line="Carry 60, cap +/-20, times the position divided by 10, then a 10% no-trade buffer. Costs included, rolls excluded.",
            data_notes=[
                "US 5-year and US 10-year are already in my portfolio.",
                "The carry forecast used on a date comes from data before that date.",
            ],
        ),
        OUT_DIR,
        "my_portfolio_expanding_stitched_1970_latest_corr",
    )


if __name__ == "__main__":
    main()
