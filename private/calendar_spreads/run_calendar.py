"""
Calendar spreads, the chapter's VIX calendar trades, through 2021-12-31.

Calendar spreads builds two relative-value instruments from the first three VIX
tenors. VIX123 is short one second month, long 0.5 of the front month, and
long 0.5 of the third month, from 2008-01-01. VIX12 is short one second month
and long one front month. Each price is the ratio-weighted sum of the tenor
prices. Volatility is the standard deviation of those price changes. The
butterfly block sets that explicitly. The spread block omits the flag, but
spread carry says percentage volatility breaks a relative-value price, so both
calendars use price changes.

EWMAC 16 and Carry 60 are each run on their own, on each calendar. That is
four books. One rule has a forecast diversification multiplier of 1, and the
forecast is capped at ±20. The position is that forecast times the
risk-target size, divided by 10, then a 10% no-trade buffer.

Both legs are VIX, so there is no other asset class to give the remaining
weight to, and the 5.4% volatility weight is not applied. Capital is
$2,000,000 and the risk target is 10%, the calendar spreads example. Costs are the
jumbo VIX cash cost times the absolute ratios. Rolls are not in the profit.
The tenors begin in November 2006, so the reported sample cannot start in
2000. Returns are cut at 2021-12-31.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.use = lambda *args, **kwargs: None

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
# calendar_spreads.py __main__: capital 2_000_000 and risk_target_tau 0.1.
CAPITAL = 2_000_000
RISK_TARGET = 0.1
# Jumbo config cash cost of the VIX future. All three tenors are that contract.
VIX_COST = 2.38
# Each rule is a separate backtest. One rule has a forecast diversification multiplier of 1.
RULES = [
    ("ewmac16", [dict(function="ewmac", fast_span=16)]),
    ("carry60", [dict(function="carry", span=60)]),
]
CALENDARS = [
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
]


def read_frame(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.loc[: base.SAMPLE_END]
    return frame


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
    price_path = os.path.join(base.ROOT, "%s.csv" % stub)
    carry_path = os.path.join(base.ROOT, "%s_carry.csv" % stub)
    return read_frame(price_path), read_frame(carry_path)


def trade_calendar(spec, rule_name, rule_spec, adjusted, current, carry):
    legs = spec["legs"]
    ratios = spec["ratios"]
    multipliers = {stub: 1000.0 for stub in legs}
    fx = {stub: pd.Series(1.0, index=adjusted[stub].index) for stub in legs}
    built = spread_carry.transform_into_RV_prices(
        adjusted_prices_dict={stub: adjusted[stub] for stub in legs},
        carry_prices_dict={stub: carry[stub] for stub in legs},
        multipliers=multipliers,
        fx_series_dict=fx,
        current_prices_dict={stub: current[stub] for stub in legs},
        instrument_code_list=legs,
        ratio_list=ratios,
        rv_instrument_name=spec["name"],
        start_date=None if spec["start"] is None else pd.Timestamp(spec["start"]).to_pydatetime(),
    )
    name = spec["name"]
    risk = standardDeviation(
        adjusted_price=built["adjusted_prices_dict"][name],
        current_price=built["current_prices_dict"][name],
        use_perc_returns=False,
        annualise_stdev=True,
    )
    average_position = calculate_position_series_given_variable_risk(
        capital=CAPITAL,
        risk_target_tau=RISK_TARGET,
        fx=built["fx_series_dict"][name],
        multiplier=built["multipliers"][name],
        instrument_risk=risk,
    )
    forecast = calculate_combined_forecast(
        adjusted_price=built["adjusted_prices_dict"][name],
        stdev_ann_perc=risk,
        carry_price=built["carry_prices_dict"][name],
        rule_spec=rule_spec,
    )
    optimal = forecast.reindex(average_position.index).ffill() * average_position / 10
    position = buffer_position(optimal, average_position)
    cost_scalar = float(sum(abs(ratio) for ratio in ratios) * VIX_COST)
    perc = calculate_perc_returns_with_costs(
        position_contracts_held=position,
        adjusted_price=built["adjusted_prices_dict"][name],
        fx_series=built["fx_series_dict"][name],
        stdev_series=risk,
        multiplier=built["multipliers"][name],
        capital_required=CAPITAL,
        cost_per_contract=cost_scalar,
    )
    precost = calculate_perc_returns(
        position_contracts_held=position,
        adjusted_price=built["adjusted_prices_dict"][name],
        multiplier=built["multipliers"][name],
        fx_series=built["fx_series_dict"][name],
        capital_required=CAPITAL,
    )
    long_only = calculate_perc_returns_with_costs(
        position_contracts_held=average_position,
        adjusted_price=built["adjusted_prices_dict"][name],
        fx_series=built["fx_series_dict"][name],
        stdev_series=risk,
        multiplier=built["multipliers"][name],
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
    paired = pd.concat([long_only.rename("long_only"), perc.rename(name)], axis=1, sort=True).dropna()
    regression = linregress(paired["long_only"], paired[name])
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
    result = dict(
        name=name,
        rule=rule_name,
        run="%s_%s" % (name, rule_name),
        legs=legs,
        ratios=ratios,
        cost_per_calendar=cost_scalar,
        with_costs={key: float(value) for key, value in stats.items()},
        precost={key: float(value) for key, value in precost_stats.items()},
        long_calendar_with_costs={key: float(value) for key, value in long_stats.items()},
        regression_vs_long_calendar=dict(
            beta=float(regression.slope),
            annual_alpha=float(regression.intercept * BUSINESS_DAYS_IN_YEAR),
        ),
        windows=windows,
        rows=int(perc.shape[0]),
        start=str(perc.index.min().date()),
        end=str(perc.index.max().date()),
        average_abs_position=float(position.dropna().abs().mean()),
    )
    return result, perc


def main():
    needed = ["vix1", "vix2", "vix3"]
    adjusted = {}
    current = {}
    carry = {}
    for stub in needed:
        prices, carry_frame = load_leg(stub)
        adjusted[stub] = prices["adjusted"].astype(float)
        current[stub] = prices["underlying"].astype(float)
        carry[stub] = carry_frame

    results = []
    returns = {}
    for spec in CALENDARS:
        for rule_name, rule_spec in RULES:
            result, perc = trade_calendar(spec, rule_name, rule_spec, adjusted, current, carry)
            results.append(result)
            returns[result["run"]] = perc

    summary = dict(
        strategy="Calendar spreads, VIX calendar spread and butterfly",
        method=(
            "VIX123 is short one VIX second month, long 0.5 front month, and long 0.5 "
            "third month, from 2008-01-01. VIX12 is short one second month and long one "
            "front month. EWMAC 16 and Carry 60 are separate forecasts on each calendar, "
            "four books. Each forecast has a diversification multiplier of 1, is capped "
            "at +/-20, times the position divided by 10, then a 10% buffer. Volatility is "
            "the standard deviation of calendar price changes. Both "
            "calendars are VIX, so the 5.4% volatility weight is not used. Costs are the "
            "jumbo VIX cash cost times the absolute ratios. Rolls excluded."
        ),
        volatility_weight_applied=False,
        parameters=dict(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            idm=1.0,
            forecasts=["ewmac16", "carry60"],
            vix_cost_per_contract=VIX_COST,
            use_perc_returns=False,
            sample_start=str(base.SAMPLE_START.date()),
            sample_end=str(base.SAMPLE_END.date()),
            tenor_history_start="2006-11-13",
        ),
        calendars=results,
    )
    with open(os.path.join(OUT_DIR, "calendar_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    pd.DataFrame(returns).sort_index().to_csv(os.path.join(OUT_DIR, "calendar_returns.csv"))
    pd.DataFrame(
        [
            dict(
                run=result["run"],
                calendar=result["name"],
                rule=result["rule"],
                legs=" ".join("%s*%s" % (ratio, leg) for leg, ratio in zip(result["legs"], result["ratios"])),
                weight=1.0,
                cost_per_calendar=result["cost_per_calendar"],
                rows=result["rows"],
                start=result["start"],
                end=result["end"],
                ann_mean=result["with_costs"]["ann_mean"],
                ann_std=result["with_costs"]["ann_std"],
                sharpe_ratio=result["with_costs"]["sharpe_ratio"],
                max_drawdown=result["with_costs"]["max_drawdown"],
                average_abs_position=result["average_abs_position"],
            )
            for result in results
        ]
    ).to_csv(os.path.join(OUT_DIR, "calendar_instrument_stats.csv"), index=False)

    lines = [
        "Calendar spreads, VIX calendar spread and butterfly",
        "==============================================",
        "Requested sample: 2000-01-01 through 2021-12-31.",
        "The three VIX tenors start on 2006-11-13, so there is no 2000-2006 history.",
        "VIX123: short 1 second month, long 0.5 front month, long 0.5 third month, from 2008-01-01.",
        "VIX12: short 1 second month and long 1 front month.",
        "Four separate books: VIX123 and VIX12, each with EWMAC 16 alone and Carry 60 alone.",
        "Each forecast has a diversification multiplier of 1. Both calendars are VIX, so the 5.4% volatility weight is not applied.",
        "Capital %s, risk target %.0f%%, IDM 1. VIX cash cost %.2f per contract."
        % (f"{CAPITAL:,.0f}", RISK_TARGET * 100, VIX_COST),
    ]
    for result in results:
        row = result["with_costs"]
        pre = result["precost"]
        long_stats = result["long_calendar_with_costs"]
        regression = result["regression_vs_long_calendar"]
        lines.extend(
            [
                "",
                result["run"],
                "Cash cost of one calendar unit: %.4f." % result["cost_per_calendar"],
                "With costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
                % (row["sharpe_ratio"], row["ann_mean"], row["ann_std"], row["max_drawdown"]),
                "Before costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
                % (pre["sharpe_ratio"], pre["ann_mean"], pre["ann_std"], pre["max_drawdown"]),
                "Long calendar with costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
                % (
                    long_stats["sharpe_ratio"],
                    long_stats["ann_mean"],
                    long_stats["ann_std"],
                    long_stats["max_drawdown"],
                ),
                "Regression versus the long calendar: beta=%.4f, annual alpha=%.2f%%."
                % (regression["beta"], 100 * regression["annual_alpha"]),
                "Return rows: %d, %s -> %s. Average absolute position %.1f."
                % (result["rows"], result["start"], result["end"], result["average_abs_position"]),
                "From 2010 Sharpe=%.4f. From 2015 Sharpe=%.4f."
                % (result["windows"]["from_2010"]["sharpe_ratio"], result["windows"]["from_2015"]["sharpe_ratio"]),
            ]
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "calendar_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
