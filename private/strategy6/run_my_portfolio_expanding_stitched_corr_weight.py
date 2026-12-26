"""
Strategy 6 on my portfolio, with expanding calendar-year windows and
correlation weights.

Strategy 6 holds the Strategy 4 position long while the previous day's
EWMAC(16, 64) is not negative, and short while that trend is negative.
Weights come from the chapter 4 handcraft of in-sample Strategy 4 unit
returns, and those handcrafted weights are kept.
"""

import os
import sys

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "strategy4"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import expanding_corr

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
strategy = expanding_corr.load_strategy(
    os.path.join(OUT_DIR, "run_jumbo_expanding_stitched_latest.py"),
    "strategy6_jumbo",
)

DATA_NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "sp500_micro uses private/merged_prices/merged/sp500.csv because the root S&P file starts in 2019.",
    "AUD FX starts on 1994-05-27, so SPI 200 and the Australian 10-year have no FX before that date.",
    "EUR FX starts on 1999-09-06, so Euribor and Dutch TTF gas have no FX before that date.",
    "An instrument trades in an out-of-sample year only after its one-month wait has finished by the in-sample end, and only if it still has a price in that year.",
    "2026 is unfinished, so the last scored out-of-sample year is the last complete calendar year.",
    "A missing in-sample correlation is filled with zero before the handcraft. The diagonal is 1.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def main():
    instruments, skipped = expanding_corr.load_book(strategy, with_carry=False)
    prepared, unit_skipped, unit_returns = expanding_corr.prepare_book(
        strategy, instruments, "filtered_position"
    )
    skipped = skipped + unit_skipped
    expanding_corr.write_run(
        strategy,
        prepared,
        unit_returns,
        None,
        skipped,
        dict(
            out_dir=OUT_DIR,
            strategy="Strategy six, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Strategy 6 my portfolio, stitched expanding calendar years, correlation weights",
            method=(
                "Strategy 6 holds the Strategy 4 position long while the previous day's "
                "EWMAC(16, 64) is not negative, and short while that trend is negative. "
                "Chapter 3 risk, FX, and the trend filter used on a date come from the "
                "previous date. Instrument weights come from the in-sample correlation of "
                "Strategy 4 unit returns, clustered by the chapter 4 handcraft. The "
                "handcrafted weights are kept. The out-of-sample years are stitched into "
                "one return series, and the reported figures are the after-cost stats of "
                "that series."
            ),
            rule_line="The Strategy 4 position is long while the previous day's EWMAC(16, 64) is not negative, and short while that trend is negative. Costs included, rolls excluded.",
            costs=(
                "jumbo instrument config cash cost for jumbo markets; added-market "
                "cash cost is copied spread times multiplier plus commission; both "
                "scaled by prior price volatility; no roll costs"
            ),
            data_notes=DATA_NOTES,
        ),
    )


if __name__ == "__main__":
    main()
