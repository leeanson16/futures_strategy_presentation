"""
Asset-class normalised price on my portfolio, with expanding calendar-year windows and
correlation weights.

Asset-class normalised price follows the asset-class trend. Weights come from the portfolio risk
handcraft of in-sample Portfolio risk unit returns, and those handcrafted
weights are kept.
"""

import os
import sys

import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))

import expanding_corr

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
strategy = expanding_corr.load_strategy(
    os.path.join(OUT_DIR, "run_jumbo_expanding_stitched_latest.py"),
    "asset_class_normalised_price_jumbo",
)

DATA_NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "sp500_micro uses private/merged_prices/merged/sp500.csv and sp500_carry.csv because the root S&P files start in 2019.",
    "The asset-class price uses the handcraft group. An instrument joins that price once its own prices exist.",
    "Instruments without a usable carry file stay out, matching the earlier Asset-class normalised price jumbo book.",
    "AUD FX starts on 1994-05-27, so SPI 200 and the Australian 10-year have no FX before that date.",
    "EUR FX starts on 1999-09-06, so Euribor and Dutch TTF gas have no FX before that date.",
    "An instrument trades in an out-of-sample year only after its one-month wait has finished by the in-sample end, and only if it still has a price in that year.",
    "2026 is unfinished, so the last scored out-of-sample year is the last complete calendar year.",
    "A missing in-sample correlation is filled with zero before the handcraft. The diagonal is 1.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def prepare_book(instruments):
    fx_cache = {}
    ready_items = []
    skipped = []
    for item in instruments:
        ready = strategy.prepare_instrument(item, fx_cache)
        if ready["unit_position"].dropna().empty or ready["unit_return"].dropna().empty:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        ready_items.append(ready)
    # The forecast on each date uses prices and volatility through that date.
    # Shift it so the position set on a date uses only the previous date.
    forecasts = strategy.class_forecasts(ready_items)
    prepared = []
    unit_returns = {}
    for ready in ready_items:
        ready["forecast"] = forecasts[ready["stub"]].reindex(ready["frame"].index).shift(1)
        if ready["forecast"].dropna().empty:
            skipped.append(
                dict(
                    market_code=ready["market_code"],
                    name=ready["name"],
                    reason="combined forecast produced no values",
                )
            )
            continue
        unit_returns[ready["stub"]] = ready["unit_return"]
        prepared.append(ready)
    return prepared, skipped, pd.DataFrame(unit_returns).sort_index()


def main():
    instruments, skipped = expanding_corr.load_book(strategy, with_carry=True)
    prepared, unit_skipped, unit_returns = prepare_book(instruments)
    skipped = skipped + unit_skipped
    expanding_corr.write_run(
        strategy,
        prepared,
        unit_returns,
        None,
        skipped,
        dict(
            out_dir=OUT_DIR,
            strategy="Asset-class normalised price, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Asset-class normalised price my portfolio, stitched expanding calendar years, correlation weights",
            method=(
                "Asset-class normalised price follows the asset-class trend. Each instrument's normalised "
                "price is the cumulative sum of 100 times its adjusted-price change divided "
                "by its daily price volatility. The asset-class price is the cumulative "
                "average of those normalised changes inside one of the seven handcraft "
                "groups. The forecast is an equal mix of EWMAC speeds 2, 4, 8, 16, 32, and "
                "64 on that asset-class price, divided by the instrument's own daily price "
                "volatility, scaled by 1.26, and capped at +/-20. Profits use the adjusted "
                "futures price. The position is that forecast times the Portfolio risk position, "
                "divided by 10, then a 10% no-trade buffer. Instrument weights come from the "
                "in-sample correlation of Portfolio risk unit returns, clustered by the portfolio risk "
                "handcraft. The handcrafted weights are kept. The out-of-sample years are "
                "stitched into one return series, and the reported figures are the after-cost "
                "stats of that series."
            ),
            rule_line="EWMAC 2, 4, 8, 16, 32, and 64 on the asset-class normalised price, divided by the instrument's own daily volatility. FDM 1.26, cap +/-20, times the position divided by 10, then a 10% no-trade buffer. Profits use the adjusted price. Costs included, rolls excluded.",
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
