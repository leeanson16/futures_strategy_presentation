"""
Spread carry, the chapter's US bond spread, on prices through 2021-12-31.

Spread carry builds one relative-value instrument: short one US 10-year and
long 1.5 US 5-years. The spread price is the ratio-weighted sum of the leg
prices. Volatility is the standard deviation of spread price changes, not a
percentage, because the spread level is not a useful denominator. The
forecast is Carry 60: annualised carry divided by the annual price
volatility of the spread, smoothed with an exponential span of 60 days,
multiplied by 30, and capped at ±20. With one rule the forecast
diversification multiplier is 1. The position is that forecast times the
risk-target size, divided by 10, then a 10% no-trade buffer.

There is one instrument, a bond spread, so the 5.4% volatility weight is not
applied. Capital is $2,000,000 and the risk target is 10%, the spread carry
example. Costs are the jumbo cash cost of the two legs, scaled by the
absolute ratios. Rolls are not in the profit. Reported returns run from
2000-01-01 through 2021-12-31.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.use = lambda *args, **kwargs: None

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/private/portfolio_risk")

import trading_costs
import spread_carry
from book_stats import BUSINESS_DAYS_IN_YEAR, calculate_stats
from variable_risk import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
    standardDeviation,
)
from trading_costs import calculate_perc_returns_with_costs
from buffering import apply_buffer_single_period
from combined import calculate_combined_forecast
from scipy.stats import linregress
import run_jumbo_handcraft as base


def _deflated_costs(stddev_series, cost_per_contract):
    # The last point is a position in the series, not a date label.
    stdev_daily_price = stddev_series.daily_risk_price_terms()
    final_stdev = stdev_daily_price.iloc[-1]
    cost_deflator = stdev_daily_price / final_stdev
    return cost_per_contract * cost_deflator


trading_costs.calculate_deflated_costs = _deflated_costs

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
# spread_carry.py __main__: capital 2_000_000 and risk_target_tau 0.1.
CAPITAL = 2_000_000
RISK_TARGET = 0.1
# spread_carry.py: the first leg is short one contract, the second is long 1.5.
LEGS = ["us10", "us5"]
RATIOS = [-1.0, 1.5]
SPREAD_NAME = "1.5us5_minus_us10"
# Carry 60 is the only rule. One rule has a forecast diversification multiplier of 1.
RULES = [dict(function="carry", span=60)]


def read_frame(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.loc[: base.SAMPLE_END]
    return frame


def cash_cost_per_contract(per_block, percentage, per_trade, price, multiplier):
    return float(per_block) + float(percentage) * float(price) * float(multiplier) + float(per_trade)


def buffer_position(optimal_position, average_position, buffer_size=0.10):
    buffer = average_position.abs() * buffer_size
    upper = (optimal_position + buffer).ffill().round()
    lower = (optimal_position - buffer).ffill().round()
    use_optimal = optimal_position.ffill()
    current = use_optimal.iloc[0]
    if pd.isna(current):
        current = 0.0
    buffered = [current]
    upper_values = upper.to_numpy()
    lower_values = lower.to_numpy()
    for idx in range(1, len(optimal_position)):
        current = apply_buffer_single_period(current, upper_values[idx], lower_values[idx])
        buffered.append(current)
    return pd.Series(buffered, index=optimal_position.index)


def load_leg(stub):
    price_path, _source = base.resolve_price_path(stub)
    carry_path = os.path.join(base.ROOT, "%s_carry.csv" % stub)
    prices = read_frame(price_path)
    carry = read_frame(carry_path)
    return prices, carry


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
    average_position = calculate_position_series_given_variable_risk(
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
    optimal = forecast.reindex(average_position.index).ffill() * average_position / 10
    position = buffer_position(optimal, average_position)
    cost_scalar = float(sum(leg_costs.values()))
    perc = calculate_perc_returns_with_costs(
        position_contracts_held=position,
        adjusted_price=spread["adjusted_prices_dict"][name],
        fx_series=spread["fx_series_dict"][name],
        stdev_series=risk,
        multiplier=spread["multipliers"][name],
        capital_required=CAPITAL,
        cost_per_contract=cost_scalar,
    )
    precost = calculate_perc_returns(
        position_contracts_held=position,
        adjusted_price=spread["adjusted_prices_dict"][name],
        multiplier=spread["multipliers"][name],
        fx_series=spread["fx_series_dict"][name],
        capital_required=CAPITAL,
    )
    long_only = calculate_perc_returns_with_costs(
        position_contracts_held=average_position,
        adjusted_price=spread["adjusted_prices_dict"][name],
        fx_series=spread["fx_series_dict"][name],
        stdev_series=risk,
        multiplier=spread["multipliers"][name],
        capital_required=CAPITAL,
        cost_per_contract=cost_scalar,
    )
    sample = (perc.index >= base.SAMPLE_START) & (perc.index <= base.SAMPLE_END)
    perc = perc[sample].dropna()
    precost = precost[(precost.index >= base.SAMPLE_START) & (precost.index <= base.SAMPLE_END)].dropna()
    long_only = long_only[(long_only.index >= base.SAMPLE_START) & (long_only.index <= base.SAMPLE_END)].dropna()
    position = position[(position.index >= base.SAMPLE_START) & (position.index <= base.SAMPLE_END)]

    stats = calculate_stats(perc)
    precost_stats = calculate_stats(precost)
    long_stats = calculate_stats(long_only)
    both = pd.concat([long_only.rename("long_only"), perc.rename("strat28")], axis=1, sort=True).dropna()
    regression = linregress(both["long_only"], both["strat28"])
    windows = {}
    for label, start in (("from_2010", "2010-01-01"), ("from_2015", "2015-01-01")):
        window = perc[perc.index >= start]
        window_stats = calculate_stats(window)
        windows[label] = {
            "sharpe_ratio": float(window_stats["sharpe_ratio"]),
            "ann_mean": float(window_stats["ann_mean"]),
            "ann_std": float(window_stats["ann_std"]),
            "max_drawdown": float(window_stats["max_drawdown"]),
            "rows": int(window.shape[0]),
        }

    summary = dict(
        strategy="Spread carry, US 5-year versus US 10-year spread",
        method=(
            "Short one US 10-year and long 1.5 US 5-years, the spread carry spread. "
            "Volatility is the standard deviation of spread price changes. Forecast is "
            "Carry 60 only, capped at +/-20, with a forecast diversification multiplier "
            "of 1. Times the position divided by 10, then a 10% buffer. One bond spread, "
            "so the 5.4% volatility "
            "weight is not used. Costs are the leg cash costs times the absolute ratios. "
            "Rolls excluded."
        ),
        volatility_weight_applied=False,
        parameters=dict(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            idm=1.0,
            forecast="carry60",
            carry_span=60,
            legs=LEGS,
            ratios=RATIOS,
            multiplier=spread["multipliers"][name],
            cost_per_spread=cost_scalar,
            leg_costs=leg_costs,
            use_perc_returns=False,
            sample_start=str(base.SAMPLE_START.date()),
            sample_end=str(base.SAMPLE_END.date()),
        ),
        aggregate_with_costs={key: float(value) for key, value in stats.items()},
        aggregate_precost={key: float(value) for key, value in precost_stats.items()},
        long_spread_with_costs={key: float(value) for key, value in long_stats.items()},
        regression_vs_long_spread=dict(
            beta=float(regression.slope),
            annual_alpha=float(regression.intercept * BUSINESS_DAYS_IN_YEAR),
        ),
        aggregate_windows=windows,
        rows=int(perc.shape[0]),
        start=str(perc.index.min().date()),
        end=str(perc.index.max().date()),
        average_abs_position=float(position.dropna().abs().mean()),
    )
    with open(os.path.join(OUT_DIR, "spread_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    perc.rename("aggregate_perc_return").to_csv(os.path.join(OUT_DIR, "spread_returns.csv"))
    pd.DataFrame(
        [
            dict(
                spread=name,
                legs=" ".join("%s*%s" % (ratio, leg) for leg, ratio in zip(LEGS, RATIOS)),
                weight=1.0,
                cost_per_spread=cost_scalar,
                rows=int(perc.shape[0]),
                start=str(perc.index.min().date()),
                end=str(perc.index.max().date()),
                ann_mean=float(stats["ann_mean"]),
                ann_std=float(stats["ann_std"]),
                sharpe_ratio=float(stats["sharpe_ratio"]),
                max_drawdown=float(stats["max_drawdown"]),
                average_abs_position=float(position.dropna().abs().mean()),
            )
        ]
    ).to_csv(os.path.join(OUT_DIR, "spread_instrument_stats.csv"), index=False)

    row = summary["aggregate_with_costs"]
    pre = summary["aggregate_precost"]
    lines = [
        "Spread carry, US 5-year versus US 10-year spread",
        "===============================================",
        "Sample: 2000-01-01 through 2021-12-31.",
        "Spread: short 1 US 10-year (ZN) and long 1.5 US 5-year (ZF).",
        "One bond spread, so the 5.4% volatility weight is not applied.",
        "Forecast: Carry 60 only.",
        "Capital %s, risk target %.0f%%, IDM 1."
        % (f"{CAPITAL:,.0f}", RISK_TARGET * 100),
        "Cash cost of one spread unit: %.4f (US10 %.4f, 1.5 x US5 %.4f)."
        % (cost_scalar, leg_costs["us10"], leg_costs["us5"]),
        "",
        "With costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
        % (row["sharpe_ratio"], row["ann_mean"], row["ann_std"], row["max_drawdown"]),
        "Before costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
        % (pre["sharpe_ratio"], pre["ann_mean"], pre["ann_std"], pre["max_drawdown"]),
        "Long spread with costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
        % (
            float(long_stats["sharpe_ratio"]),
            float(long_stats["ann_mean"]),
            float(long_stats["ann_std"]),
            float(long_stats["max_drawdown"]),
        ),
        "Regression versus the long spread: beta=%.4f, annual alpha=%.2f%%."
        % (regression.slope, 100 * regression.intercept * BUSINESS_DAYS_IN_YEAR),
        "Return rows: %d, %s -> %s. Average absolute position %.1f."
        % (int(perc.shape[0]), str(perc.index.min().date()), str(perc.index.max().date()), position.dropna().abs().mean()),
        "From 2010 Sharpe=%.4f. From 2015 Sharpe=%.4f."
        % (windows["from_2010"]["sharpe_ratio"], windows["from_2015"]["sharpe_ratio"]),
    ]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "spread_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
