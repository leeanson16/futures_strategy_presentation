"""
Spread carry, the US 5-year versus US 10-year spread.

Short one US 10-year and long 1.5 US 5-years. Volatility is the standard
deviation of spread price changes. The forecast is Carry 60, capped at
+/-20. The position is that forecast times the risk-target size, divided
by 10, then a 10% no-trade buffer.

There is one bond spread, so the 5.4% volatility weight is not applied.
The equal-weight file matches the fixed-weight file. Capital is $2,000,000
and the risk target is 10%.

Each file is saved with and without the one-month wait, for 1970 through
2022-09-30 and for 2000-2021.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.use = lambda *args, **kwargs: None

import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))
sys.path.insert(0, os.path.join(ROOT, "private/portfolio_risk"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import spread_carry
from variable_risk import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
    standardDeviation,
)
from trading_costs import calculate_perc_returns_with_costs
from combined import calculate_combined_forecast
import run_jumbo_handcraft as base
import window_book

CAPITAL = 2_000_000
RISK_TARGET = 0.1
LEGS = ["us10", "us5"]
RATIOS = [-1.0, 1.5]
SPREAD_NAME = "1.5us5_minus_us10"
RULES = [dict(function="carry", span=60)]
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
TITLE = "Spread carry, US 5-year versus US 10-year spread"
METHOD = (
    "Short 1 US 10-year and long 1.5 US 5-years. Carry 60, cap +/-20, then a 10%% buffer. "
    "One bond spread, so the 5.4%% volatility weight is not applied. "
    "Costs included, rolls excluded. Ran %d instrument."
)


def read_frame(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.loc[: base.SAMPLE_END]
    return frame


def cash_cost_per_contract(per_block, percentage, per_trade, price, multiplier):
    return float(per_block) + float(percentage) * float(price) * float(multiplier) + float(per_trade)


def load_leg(stub):
    price_path, _source = base.resolve_price_path(stub)
    carry_path = os.path.join(base.ROOT, "%s_carry.csv" % stub)
    return read_frame(price_path), read_frame(carry_path)


def save_case(perc, precost, start, end, label, wait, fix_volatility):
    aggregate = window_book.window_of(perc, start, end).dropna()
    plain = window_book.window_of(precost, start, end).dropna()
    daily, monthly = window_book.stats_rows(aggregate)
    pre_daily, _pre_monthly = window_book.stats_rows(plain)
    rule = "after one calendar month" if wait else "when the volatility estimate exists"
    summary = dict(
        book="us5_us10_spread",
        fix_volatility_weight=fix_volatility,
        volatility_class_weight=None,
        wait_one_month=wait,
        instruments=1,
        idm_used=1.0,
        sample_start=str(start.date()),
        sample_end=str(end.date()),
        return_start=str(aggregate.index.min().date()),
        return_end=str(aggregate.index.max().date()),
        return_rows=int(aggregate.shape[0]),
        stats_daily_with_costs=daily,
        stats_monthly_with_costs=monthly,
        stats_daily_precost=pre_daily,
    )
    lines = [
        TITLE,
        "=" * len(TITLE),
        "Window %s through %s. Position starts %s." % (start.date(), end.date(), rule),
        "One bond spread, so the 5.4% volatility weight is not applied. IDM 1.",
        METHOD % 1,
        "Returns: %d, %s -> %s. Capital %s."
        % (
            aggregate.shape[0],
            aggregate.index.min().date(),
            aggregate.index.max().date(),
            f"{CAPITAL:,.0f}",
        ),
    ]
    lines.extend(window_book.format_block("With costs", daily, monthly))
    lines.append(
        "Before costs daily: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f"
        % (pre_daily["sharpe_ratio"], pre_daily["ann_mean"], pre_daily["ann_std"])
    )
    warmup = "one_month" if wait else "from_first_vol"
    vol_label = "vol54" if fix_volatility else "vol_equal"
    stem = "spread_%s_%s_%s" % (label, warmup, vol_label)
    window_book.write_result(OUT_DIR, stem, "\n".join(lines) + "\n", summary, aggregate)


def main():
    config = pd.read_csv(
        os.path.join(base.ROOT, "private/jumbo_data/meta/instrument_config_jumbo.csv")
    ).set_index("instrument")
    adjusted = {}
    current = {}
    carry = {}
    multipliers = {}
    fx = {}
    leg_costs = {}
    for stub, ratio in zip(LEGS, RATIOS):
        prices, carry_frame = load_leg(stub)
        adjusted[stub] = prices["adjusted"].astype(float)
        current[stub] = prices["underlying"].astype(float)
        carry[stub] = carry_frame
        mapping = pd.read_csv(base.MAPPING)
        mapped = mapping[mapping.afts_stub == stub].iloc[0]
        multipliers[stub] = float(mapped.multiplier)
        fx[stub] = pd.Series(1.0, index=adjusted[stub].index)
        final_price = current[stub].dropna().iloc[-1]
        row = config.loc[stub]
        leg_costs[stub] = abs(ratio) * cash_cost_per_contract(
            row.per_block_cost,
            row.percentage_cost,
            row.per_trade_cost,
            final_price,
            multipliers[stub],
        )
    spread = spread_carry.transform_into_RV_prices(
        adjusted_prices_dict=adjusted,
        carry_prices_dict=carry,
        multipliers=multipliers,
        fx_series_dict=fx,
        current_prices_dict=current,
        instrument_code_list=LEGS,
        ratio_list=RATIOS,
        rv_instrument_name=SPREAD_NAME,
    )
    name = SPREAD_NAME
    risk = standardDeviation(
        adjusted_price=spread["adjusted_prices_dict"][name],
        current_price=spread["current_prices_dict"][name],
        use_perc_returns=False,
        annualise_stdev=True,
    )
    average = calculate_position_series_given_variable_risk(
        capital=CAPITAL,
        risk_target_tau=RISK_TARGET,
        fx=spread["fx_series_dict"][name],
        multiplier=spread["multipliers"][name],
        instrument_risk=risk,
    )
    forecast = calculate_combined_forecast(
        adjusted_price=spread["adjusted_prices_dict"][name],
        stdev_ann_perc=risk,
        carry_price=spread["carry_prices_dict"][name],
        rule_spec=RULES,
    )
    optimal = forecast.reindex(average.index).ffill() * average / 10
    position = window_book.buffer_position(optimal, average)
    cost_scalar = float(sum(leg_costs.values()))
    price = spread["adjusted_prices_dict"][name]
    for wait in (True, False):
        held = window_book.held_position(position, price, wait)
        perc = calculate_perc_returns_with_costs(
            position_contracts_held=held,
            adjusted_price=price,
            fx_series=spread["fx_series_dict"][name],
            stdev_series=risk,
            multiplier=spread["multipliers"][name],
            capital_required=CAPITAL,
            cost_per_contract=cost_scalar,
        )
        precost = calculate_perc_returns(
            position_contracts_held=held,
            adjusted_price=price,
            multiplier=spread["multipliers"][name],
            fx_series=spread["fx_series_dict"][name],
            capital_required=CAPITAL,
        )
        for start_text, end_text, label in window_book.WINDOWS:
            start = pd.Timestamp(start_text)
            end = pd.Timestamp(end_text)
            for fix_volatility in (True, False):
                save_case(perc, precost, start, end, label, wait, fix_volatility)


if __name__ == "__main__":
    main()
