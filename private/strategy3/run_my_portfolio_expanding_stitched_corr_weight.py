"""
Strategy 3 on my portfolio, with expanding calendar-year windows and
correlation weights.

Strategy 3 sizes each instrument from the Chapter 3 blend of the 32-day
exponential standard deviation and its ten-year average, measured before
the trading date. Weights come from the chapter 4 handcraft of those
in-sample unit returns, and those handcrafted weights are kept.
"""

import os
import sys

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "strategy4"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))

import expanding_corr

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
strategy = expanding_corr.load_strategy(
    os.path.join(ROOT, "private", "strategy4", "run_jumbo_expanding_stitched_latest.py"),
    "strategy4_jumbo",
)

DATA_NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "sp500_micro uses private/merged_prices/merged/sp500.csv because the root S&P file starts in 2019.",
    "Chapter 3 risk is the blend of the 32-day exponential standard deviation and its ten-year average.",
    "AUD FX starts on 1994-05-27, so SPI 200 and the Australian 10-year have no FX before that date.",
    "EUR FX starts on 1999-09-06, so Euribor and Dutch TTF gas have no FX before that date.",
    "An instrument trades in an out-of-sample year only after its one-month wait has finished by the in-sample end, and only if it still has a price in that year.",
    "2026 is unfinished, so the last scored out-of-sample year is the last complete calendar year.",
    "A missing in-sample correlation is filled with zero before the handcraft. The diagonal is 1.",
]


def main():
    instruments, skipped = expanding_corr.load_book(strategy, with_carry=False)
    prepared, unit_skipped, unit_returns = expanding_corr.prepare_units(
        instruments, strategy.unit_series
    )
    skipped = skipped + unit_skipped
    expanding_corr.write_nocost_run(
        strategy,
        prepared,
        unit_returns,
        skipped,
        dict(
            out_dir=OUT_DIR,
            strategy="Strategy three, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Strategy 3 my portfolio, stitched expanding calendar years, correlation weights",
            method=(
                "Strategy 3 sizes each instrument from the Chapter 3 blend of the 32-day "
                "exponential standard deviation and its ten-year average. The risk and FX "
                "used on a date come from the previous date. Instrument weights come from "
                "the in-sample correlation of those unit returns, clustered by the chapter 4 "
                "handcraft. The handcrafted weights are kept. The out-of-sample years are "
                "stitched into one return series, and the reported figures are the stats of "
                "that series."
            ),
            weighting=(
                "Weights come from the in-sample correlation of Strategy 3 unit returns. "
                "That correlation is clustered into two groups, each group gets equal risk, "
                "and the split repeats until every group has one or two instruments."
            ),
            rule_line="Each instrument holds the Chapter 3 variable-risk position. No forecast and no costs.",
            data_notes=DATA_NOTES,
        ),
    )


if __name__ == "__main__":
    main()
