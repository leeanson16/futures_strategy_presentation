"""
Strategy 15 on my portfolio, with expanding calendar-year windows and
correlation weights.

Strategy 15 is seasonally adjusted carry. The set keeps markets that trade
the nearest contract, drops FX and metals, and requires at least three years
of carry known before the out-of-sample year. Weights come from the chapter 4
handcraft of in-sample Strategy 4 unit returns, and those handcrafted
weights are kept.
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
    os.path.join(OUT_DIR, "run_jumbo_expanding_stitched_latest.py"),
    "strategy15_jumbo",
)

DATA_NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "sp500_micro uses private/merged_prices/merged/sp500.csv and sp500_carry.csv because the root S&P files start in 2019.",
    "The seasonality set keeps nearest-contract markets, drops FX and metals, and waits for three years of carry known before the out-of-sample year.",
    "An out-of-sample year with no eligible instrument is left out of the stitch.",
    "AUD FX starts on 1994-05-27, so SPI 200 and the Australian 10-year have no FX before that date.",
    "EUR FX starts on 1999-09-06, so Euribor and Dutch TTF gas have no FX before that date.",
    "An instrument trades in an out-of-sample year only after its one-month wait has finished by the in-sample end, and only if it still has a price in that year.",
    "2026 is unfinished, so the last scored out-of-sample year is the last complete calendar year.",
    "A missing in-sample correlation is filled with zero before the handcraft. The diagonal is 1.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def seasonality_ok(item, in_sample_end):
    carry_known = item["carry"].loc[:in_sample_end]
    if not strategy.trades_nearest_contract(carry_known):
        return False
    if strategy.carry_history_years(carry_known) < strategy.MIN_CARRY_YEARS:
        return False
    return True


def main():
    instruments, skipped = expanding_corr.load_book(
        strategy,
        with_carry=True,
        carry_reader=strategy.usable_carry,
        exclude_groups=strategy.EXCLUDED_SEASONALITY_GROUPS,
    )
    prepared, unit_skipped, unit_returns = expanding_corr.prepare_book(
        strategy, instruments, "forecast"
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
            strategy="Strategy fifteen, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Strategy 15 my portfolio, stitched expanding calendar years, correlation weights",
            method=(
                "Strategy 15 is seasonally adjusted carry. The set keeps markets that trade "
                "the nearest contract, drops FX and metals, and requires at least three years "
                "of carry known before the out-of-sample year. Volatility-adjusted carry has "
                "its average seasonal pattern removed and the pattern shifted by one roll "
                "added back. The result is smoothed over 20 days, multiplied by 30, and "
                "capped at +/-20. The position is that forecast times the Strategy 4 "
                "position, divided by 10. There is no buffer. Instrument weights come from "
                "the in-sample correlation of Strategy 4 unit returns, clustered by the "
                "chapter 4 handcraft. The handcrafted weights are kept. The out-of-sample "
                "years are stitched into one return series, and the reported figures are "
                "the after-cost stats of that series."
            ),
            rule_line="Seasonally adjusted carry, smoothed over 20 days, scalar 30, cap +/-20, times the position divided by 10. No buffer. Nearest contract, FX and metals excluded, three years of carry. Costs included, rolls excluded.",
            costs=(
                "jumbo instrument config cash cost for jumbo markets; added-market "
                "cash cost is copied spread times multiplier plus commission; both "
                "scaled by prior price volatility; no roll costs"
            ),
            data_notes=DATA_NOTES,
            extra_ok=seasonality_ok,
            skip_empty=True,
        ),
    )


if __name__ == "__main__":
    main()
