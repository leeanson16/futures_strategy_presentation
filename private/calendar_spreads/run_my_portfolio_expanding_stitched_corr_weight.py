"""
Calendar spreads on my portfolio, with expanding calendar-year windows and
correlation weights.

The books are the VIX calendar spread and butterfly. EWMAC 16 and Carry 60
are saved separately. One instrument has correlation weight 1. The second
and third VIX months end on 2022-11-03, so the last complete out-of-sample
year is 2021.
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
CALENDARS = (
    dict(
        name="VIX123",
        legs=["vix2", "vix1", "vix3"],
        ratios=[-1.0, 0.5, 0.5],
        start="2008-01-01",
    ),
    dict(
        name="VIX12",
        legs=["vix2", "vix1"],
        ratios=[-1.0, 1.0],
        start=None,
    ),
)


def main():
    for calendar in CALENDARS:
        for rule_name, rule in RULES:
            expanding.run_book(
                dict(
                    name=calendar["name"],
                    legs=calendar["legs"],
                    ratios=calendar["ratios"],
                    start=calendar["start"],
                    rule=rule,
                    strategy="Calendar spreads %s %s, my portfolio, expanding calendar years, correlation weights, stitched out of sample"
                    % (calendar["name"], rule_name),
                    title="Calendar spreads %s %s my portfolio, stitched expanding calendar years, correlation weights"
                    % (calendar["name"], rule_name),
                    method="%s with %s, cap +/-20, times the position divided by 10, then a 10 percent no-trade buffer."
                    % (calendar["name"], rule_name),
                    rule_line="%s %s, cap +/-20, times the position divided by 10, then a 10 percent no-trade buffer. Costs included, rolls excluded."
                    % (calendar["name"], rule_name),
                    data_notes=[
                        "The VIX tenors are the calendar legs. The front month stands in for jumbo VIX in my portfolio.",
                        "The second and third VIX months end on 2022-11-03.",
                        "The forecast used on a date comes from data before that date.",
                    ],
                ),
                OUT_DIR,
                "my_portfolio_expanding_stitched_1970_latest_corr_%s_%s"
                % (calendar["name"], rule_name),
            )


if __name__ == "__main__":
    main()
