"""
Strategy 29 on my portfolio, with expanding calendar-year windows and
correlation weights.

The book is the US 2-year, 5-year, and 10-year butterfly. EWMAC 16 and
Carry 60 are saved as separate books. One instrument has correlation
weight 1.
"""

import os
import sys

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))

import relative_value_expanding as expanding

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RULES = (
    ("ewmac16", dict(function="ewmac", fast_span=16)),
    ("carry60", dict(function="carry", span=60)),
)


def main():
    for rule_name, rule in RULES:
        expanding.run_book(
            dict(
                name="1.5us2_us5_0.25us10",
                legs=["us5", "us2", "us10"],
                ratios=[-1.0, 1.5, 0.25],
                start=None,
                rule=rule,
                strategy="Strategy twenty nine %s, my portfolio, expanding calendar years, correlation weights, stitched out of sample"
                % rule_name,
                title="Strategy 29 %s my portfolio, stitched expanding calendar years, correlation weights"
                % rule_name,
                method="Short one US 5-year, long 1.5 US 2-years, and long 0.25 US 10-years. %s, cap +/-20, times the position divided by 10, then a 10 percent no-trade buffer."
                % rule_name,
                rule_line="%s, cap +/-20, times the position divided by 10, then a 10 percent no-trade buffer. Costs included, rolls excluded."
                % rule_name,
                data_notes=[
                    "US 2-year, US 5-year, and US 10-year are already in my portfolio.",
                    "The forecast used on a date comes from data before that date.",
                ],
            ),
            OUT_DIR,
            "my_portfolio_expanding_stitched_1970_latest_corr_%s" % rule_name,
        )


if __name__ == "__main__":
    main()
