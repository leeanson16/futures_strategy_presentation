"""
Strategy 16 on my portfolio, with expanding calendar-year windows and
correlation weights.

Strategy 16 gives equities a forecast that is mostly carry, and every other
asset class the Strategy 11 equal mix of trend and carry. Weights come from
the chapter 4 handcraft of in-sample Strategy 4 unit returns, and those
handcrafted weights are kept.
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
    "strategy16_jumbo",
)

DATA_NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "sp500_micro uses private/merged_prices/merged/sp500.csv and sp500_carry.csv because the root S&P files start in 2019.",
    "AUD FX starts on 1994-05-27, so SPI 200 and the Australian 10-year have no FX before that date.",
    "EUR FX starts on 1999-09-06, so Euribor and Dutch TTF gas have no FX before that date.",
    "An instrument trades in an out-of-sample year only after its one-month wait has finished by the in-sample end, and only if it still has a price in that year.",
    "2026 is unfinished, so the last scored out-of-sample year is the last complete calendar year.",
    "A missing in-sample correlation is filled with zero before the handcraft. The diagonal is 1.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def main():
    instruments, skipped = expanding_corr.load_book(strategy, with_carry=True)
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
            strategy="Strategy sixteen, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Strategy 16 my portfolio, stitched expanding calendar years, correlation weights",
            method=(
                "Strategy 16 gives equities, including equity sectors, a forecast that is "
                "10% trend and 90% carry. Trend is the equal mix of EWMAC at speeds 16, 32, "
                "and 64, with forecast diversification multiplier 1.03. Carry is the equal "
                "mix of spans 5, 20, 60, and 120, with multiplier 1.23. Every other asset "
                "class uses the Strategy 11 equal mix of those seven rules, with multiplier "
                "1.29. Each mix is capped at +/-20. The position is that forecast times the "
                "Strategy 4 position, divided by 10, then a 10% no-trade buffer. Instrument "
                "weights come from the in-sample correlation of Strategy 4 unit returns, "
                "clustered by the chapter 4 handcraft. The handcrafted weights are kept. "
                "The out-of-sample years are stitched into one return series, and the "
                "reported figures are the after-cost stats of that series."
            ),
            rule_line="Equities use 10% trend and 90% carry. Other classes use the equal mix of EWMAC 16, 32, and 64 and carry 5, 20, 60, and 120. Cap +/-20, times the position divided by 10, then a 10% no-trade buffer. Costs included, rolls excluded.",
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
