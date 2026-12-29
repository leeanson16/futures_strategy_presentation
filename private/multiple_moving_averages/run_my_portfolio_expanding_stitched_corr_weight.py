"""
Multiple moving averages on my portfolio, with expanding calendar-year windows and
correlation weights.

Multiple moving averages keeps the EWMAC speeds whose book turnover is inside the cost
limit, weights those forecasts equally, and applies a 10% no-trade buffer.
Weights come from the portfolio handcraft of in-sample Portfolio risk unit
returns, and those handcrafted weights are kept.
"""

import os
import sys

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import expanding_corr

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
strategy = expanding_corr.load_strategy(
    os.path.join(OUT_DIR, "run_jumbo_expanding_stitched_latest.py"),
    "multiple_moving_averages_jumbo",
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
    "Rolls per year use carry contract changes known before the trading date.",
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
            strategy="Multiple moving averages, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Multiple moving averages my portfolio, stitched expanding calendar years, correlation weights",
            method=(
                "Multiple moving averages keeps the EWMAC speeds 2, 4, 8, 16, 32, and 64 whose book "
                "turnover is inside the cost limit measured before the trading date. "
                "The limit is [0.15 - cost per trade x rolls per year] / cost per trade. "
                "Kept forecasts are equally weighted, multiplied by the forecast "
                "diversification multiplier for that count, and capped at +/-20. The "
                "position is that forecast times the Portfolio risk position, divided by 10, "
                "then a 10% no-trade buffer. Instrument weights come from the in-sample "
                "correlation of Portfolio risk unit returns, clustered by the portfolio risk "
                "handcraft. The handcrafted weights are kept. The out-of-sample years "
                "are stitched into one return series, and the reported figures are the "
                "after-cost stats of that series."
            ),
            rule_line="Speeds whose turnover is not inside [0.15 - cost x rolls] / cost are dropped. Kept speeds share equally. FDM follows the number kept. Cap +/-20, times the position divided by 10, then a 10% no-trade buffer. Costs included, rolls excluded.",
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
