"""
Risk target on my portfolio, with expanding calendar-year windows and
correlation weights.

Risk target sizes each instrument from the standard deviation of the last
30 percentage changes, measured before the trading date. Weights come from
the portfolio handcraft of those in-sample unit returns, and those
handcrafted weights are kept.
"""

import os
import sys

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))

from performance_stats import BUSINESS_DAYS_IN_YEAR, calculate_perc_returns
from risk_target import calculate_position_series_given_fixed_risk
import expanding_corr
import run_jumbo_handcraft as base

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RISK_WINDOW = 30
strategy = expanding_corr.load_strategy(
    os.path.join(ROOT, "private", "portfolio_risk", "run_jumbo_expanding_stitched_latest.py"),
    "portfolio_risk_jumbo",
)

DATA_NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "sp500_micro uses private/merged_prices/merged/sp500.csv because the root S&P file starts in 2019.",
    "Risk target risk on a trading date is the standard deviation of the last 30 percentage changes before that date.",
    "AUD FX starts on 1994-05-27, so SPI 200 and the Australian 10-year have no FX before that date.",
    "EUR FX starts on 1999-09-06, so Euribor and Dutch TTF gas have no FX before that date.",
    "An instrument trades in an out-of-sample year only after its one-month wait has finished by the in-sample end, and only if it still has a price in that year.",
    "2026 is unfinished, so the last scored out-of-sample year is the last complete calendar year.",
    "A missing in-sample correlation is filled with zero before the handcraft. The diagonal is 1.",
    "Capital is 50,000,000, the same book capital as the later portfolio strategies.",
]


def risk_before_trading_date(adjusted_price, current_price):
    # Risk target uses the last 30 percentage changes. The shift keeps the trading date out.
    daily_price_changes = adjusted_price.diff()
    percentage_changes = daily_price_changes / current_price.shift(1)
    recent_daily_std = percentage_changes.rolling(RISK_WINDOW, min_periods=RISK_WINDOW).std()
    return recent_daily_std.shift(1) * (BUSINESS_DAYS_IN_YEAR ** 0.5)


def unit_series(item, fx_cache):
    frame = item["frame"]
    instrument_risk = risk_before_trading_date(frame["adjusted"], frame["underlying"])
    fx = base.fx_for_instrument(item["currency"], frame.index, fx_cache)
    lagged_fx = fx.shift(1)
    position = calculate_position_series_given_fixed_risk(
        capital=base.CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        current_price=frame["underlying"],
        fx=lagged_fx,
        multiplier=item["multiplier"],
        instrument_risk_ann_perc=instrument_risk,
    )
    position, add_on = base.position_after_one_month(position, frame["adjusted"])
    perc = calculate_perc_returns(
        position_contracts_held=position,
        adjusted_price=frame["adjusted"],
        multiplier=item["multiplier"],
        fx_series=fx,
        capital_required=base.CAPITAL,
    )
    return position, perc, instrument_risk, fx, add_on


def main():
    instruments, skipped = expanding_corr.load_book(strategy, with_carry=False)
    prepared, unit_skipped, unit_returns = expanding_corr.prepare_units(instruments, unit_series)
    skipped = skipped + unit_skipped
    expanding_corr.write_nocost_run(
        strategy,
        prepared,
        unit_returns,
        skipped,
        dict(
            out_dir=OUT_DIR,
            strategy="Risk target, my portfolio, expanding calendar years, correlation weights, stitched out of sample",
            title="Risk target my portfolio, stitched expanding calendar years, correlation weights",
            method=(
                "Risk target sizes each instrument from the standard deviation of the last "
                "30 percentage changes. That risk and the FX used on a date come from the "
                "previous date. Instrument weights come from the in-sample correlation of "
                "those unit returns, clustered by the portfolio handcraft. The handcrafted "
                "weights are kept. The out-of-sample years are stitched into one return "
                "series, and the reported figures are the stats of that series."
            ),
            weighting=(
                "Weights come from the in-sample correlation of Risk target unit returns. "
                "That correlation is clustered into two groups, each group gets equal risk, "
                "and the split repeats until every group has one or two instruments."
            ),
            rule_line="Each instrument holds the Risk target risk-sized position. No forecast and no costs.",
            data_notes=DATA_NOTES,
        ),
    )


if __name__ == "__main__":
    main()
