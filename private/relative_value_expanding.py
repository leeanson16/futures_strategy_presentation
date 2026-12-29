"""
Expanding calendar-year runs for strategies 28 to 30 on my portfolio.

Each relative-value book is one relative-value instrument. The legs are already in
my portfolio, so the correlation weight is 1 and the instrument
diversification multiplier is 1. Risk, the rule, and the cash cost used on a
date come from data before that date. Weights use in-sample Portfolio risk unit
returns only. Capital is 50,000,000 and the risk target is 20%.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))

import performance_stats
import spread_carry
from performance_stats import MONTH, calculate_perc_returns, calculate_stats

_TRUE_SUM_AT_FREQUENCY = performance_stats.sum_at_frequency


def _sum_at_frequency(perc_return, at_frequency=performance_stats.NATURAL):
    # Pandas no longer accepts the "1M" offset. Month-end is the same bucket.
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return _TRUE_SUM_AT_FREQUENCY(perc_return, at_frequency=at_frequency)


performance_stats.sum_at_frequency = _sum_at_frequency
from variable_risk import standardDeviation
from forecast_strength import calculate_forecast_for_ewmac
from buffering import apply_buffer_single_period
from carry import calculate_forecast_for_carry
import run_jumbo_handcraft as base

base.SAMPLE_END = pd.Timestamp("2026-12-31")

CONFIG = os.path.join(ROOT, "private/jumbo_data/meta/instrument_config_jumbo.csv")
STAT_KEYS = (
    "ann_mean",
    "ann_std",
    "sharpe_ratio",
    "skew",
    "avg_drawdown",
    "max_drawdown",
    "quant_ratio_lower",
    "quant_ratio_upper",
)
CARRY_COLUMNS = ("PRICE", "CARRY", "PRICE_CONTRACT", "CARRY_CONTRACT")


def stats_row(series, at_frequency=performance_stats.NATURAL):
    # The quantile functions write NaN back into the series they are given.
    clean = series.copy()
    performance_stats.sum_at_frequency = _sum_at_frequency
    return {key: float(value) for key, value in calculate_stats(clean, at_frequency).items()}


def year_start(year):
    return pd.Timestamp("%d-01-01" % year)


def year_end(year):
    return pd.Timestamp("%d-12-31" % year)


def read_frame(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame


def resolve_carry_path(stub):
    if stub in base.SHIPPED_SUBSTITUTES:
        stem = base.SHIPPED_SUBSTITUTES[stub][0].replace(".csv", "")
        shipped = os.path.join(ROOT, "%s_carry.csv" % stem)
        if os.path.exists(shipped):
            return shipped
    jumbo = os.path.join(ROOT, "private/jumbo_data/prices", "%s_carry.csv" % stub)
    if os.path.exists(jumbo):
        return jumbo
    root = os.path.join(ROOT, "%s_carry.csv" % stub)
    if os.path.exists(root):
        return root
    return None


def resolve_leg_price(stub):
    if stub in ("vix1", "vix2", "vix3"):
        path = os.path.join(ROOT, "%s.csv" % stub)
        if os.path.exists(path):
            return path
        raise ValueError("No price file for %s" % stub)
    path, _source = base.resolve_price_path(stub)
    if path is None:
        raise ValueError("No price file for %s" % stub)
    return path


def load_leg(stub):
    prices = read_frame(resolve_leg_price(stub))
    carry_path = resolve_carry_path(stub)
    if carry_path is None:
        raise ValueError("No carry file for %s" % stub)
    carry = read_frame(carry_path)
    missing = [column for column in CARRY_COLUMNS if column not in carry.columns]
    if missing:
        raise ValueError("Carry file for %s is missing %s" % (stub, ", ".join(missing)))
    carry = carry.loc[:, list(CARRY_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    return prices, carry


def cash_cost(row, price, multiplier):
    return (
        float(row.per_block_cost)
        + float(row.percentage_cost) * float(price) * float(multiplier)
        + float(row.per_trade_cost)
    )


def known_on_or_before(series, when):
    known = series.loc[:when].dropna()
    if known.empty:
        return None
    return float(known.iloc[-1])


def apply_buffer(optimal_position, average_position, buffer_size=0.10):
    buffer = average_position.abs() * buffer_size
    upper = (optimal_position + buffer).ffill().round()
    lower = (optimal_position - buffer).ffill().round()
    use_optimal = optimal_position.ffill()
    valid = optimal_position.notna() & average_position.notna()
    if not bool(valid.any()):
        return optimal_position.copy()
    start = int(np.flatnonzero(valid.to_numpy())[0])
    buffered = [np.nan] * len(optimal_position)
    current = float(use_optimal.iloc[start])
    buffered[start] = current
    upper_values = upper.to_numpy()
    lower_values = lower.to_numpy()
    for idx in range(start + 1, len(optimal_position)):
        current = apply_buffer_single_period(current, upper_values[idx], lower_values[idx])
        buffered[idx] = current
    return pd.Series(buffered, index=optimal_position.index)


def build_book(spec):
    config = pd.read_csv(CONFIG).set_index("instrument")
    mapping = pd.read_csv(base.MAPPING)
    adjusted = {}
    current = {}
    carry = {}
    multipliers = {}
    fx = {}
    legs = {}
    for stub, ratio in zip(spec["legs"], spec["ratios"]):
        prices, carry_frame = load_leg(stub)
        usable = prices[["adjusted", "underlying"]].dropna()
        adjusted[stub] = usable["adjusted"].astype(float)
        current[stub] = usable["underlying"].astype(float)
        carry[stub] = carry_frame
        if stub in ("vix1", "vix2", "vix3"):
            multipliers[stub] = 1000.0
            cost_stub = "vix"
        else:
            mapped = mapping[mapping.stub == stub].iloc[0]
            multipliers[stub] = float(mapped.multiplier)
            cost_stub = stub
        fx[stub] = pd.Series(1.0, index=adjusted[stub].index)
        legs[stub] = dict(
            ratio=ratio,
            multiplier=multipliers[stub],
            current=current[stub],
            cost=config.loc[cost_stub],
        )
    built = spread_carry.transform_into_RV_prices(
        adjusted_prices_dict=adjusted,
        carry_prices_dict=carry,
        multipliers=multipliers,
        fx_series_dict=fx,
        current_prices_dict=current,
        instrument_code_list=spec["legs"],
        ratio_list=spec["ratios"],
        rv_instrument_name=spec["name"],
        start_date=None if spec.get("start") is None else pd.Timestamp(spec["start"]).to_pydatetime(),
    )
    name = spec["name"]
    frame = pd.DataFrame(
        dict(
            adjusted=built["adjusted_prices_dict"][name],
            underlying=built["current_prices_dict"][name],
        )
    ).dropna()
    risk = standardDeviation(
        adjusted_price=frame["adjusted"],
        current_price=frame["underlying"],
        use_perc_returns=False,
        annualise_stdev=True,
    )
    # The estimate on each date uses prices through that date.
    # Shift it so the position set on a date uses only the previous date.
    lagged_risk = risk.shift(1)
    multiplier = float(built["multipliers"][name])
    unit_position = (
        base.CAPITAL
        * base.RISK_TARGET
        / (multiplier * lagged_risk)
    )
    unit_position, add_on = base.position_after_one_month(unit_position, frame["adjusted"])
    unit_return = calculate_perc_returns(
        position_contracts_held=unit_position,
        adjusted_price=frame["adjusted"],
        multiplier=multiplier,
        fx_series=pd.Series(1.0, index=frame.index),
        capital_required=base.CAPITAL,
    )
    spread_carry = built["carry_prices_dict"][name].reindex(frame.index)
    if spec["rule"]["function"] == "carry":
        forecast = calculate_forecast_for_carry(
            stdev_ann_perc=risk,
            carry_price=spread_carry,
            span=spec["rule"]["span"],
        )
    else:
        forecast = calculate_forecast_for_ewmac(
            adjusted_price=frame["adjusted"],
            stdev_ann_perc=risk,
            fast_span=spec["rule"]["fast_span"],
        )
    forecast = forecast.reindex(frame.index).shift(1)
    return dict(
        stub=name,
        frame=frame,
        risk=risk,
        multiplier=multiplier,
        unit_position=unit_position,
        unit_return=unit_return,
        forecast=forecast,
        added_on=add_on,
        prior_daily_price_vol=risk.daily_risk_price_terms().shift(1),
        legs=legs,
    )


def last_complete_year(prices, sample_end):
    last_year = min(prices.index.max().year, sample_end.year)
    while last_year >= prices.index.min().year:
        end = year_end(last_year)
        if end <= sample_end and prices.index.max() >= end and end in prices.index:
            return last_year
        last_year -= 1
    raise ValueError("No complete calendar year inside the sample")


def first_in_sample_year(prices, sample_start, sample_end):
    first_price = prices.index.min()
    warmup_end = first_price + pd.DateOffset(years=1)
    year = max(sample_start.year, warmup_end.year)
    if year_start(year) < warmup_end:
        year += 1
    if year_start(year) < sample_start:
        year = sample_start.year
        if year_start(year) < warmup_end:
            year += 1
    last_year = last_complete_year(prices, sample_end)
    if year + 1 > last_year:
        raise ValueError("Sample is too short for one in-sample year and one out-of-sample year")
    return year, warmup_end


def spread_cost(item, in_sample_end):
    total = 0.0
    for stub, leg in item["legs"].items():
        price = known_on_or_before(leg["current"], in_sample_end)
        if price is None:
            raise ValueError("No in-sample price for %s" % stub)
        total += abs(leg["ratio"]) * cash_cost(leg["cost"], price, leg["multiplier"])
    return total


def instrument_returns(item, in_sample_end, through):
    frame = item["frame"].loc[:through]
    average = item["unit_position"].reindex(frame.index)
    optimal = item["forecast"].reindex(frame.index) * average / 10.0
    position = apply_buffer(optimal, average)
    position.loc[position.index < item["added_on"]] = np.nan
    reference_vol = known_on_or_before(item["prior_daily_price_vol"].reindex(frame.index), in_sample_end)
    if reference_vol is None or reference_vol == 0:
        raise ValueError("No in-sample cost reference for %s" % item["stub"])
    cost_scalar = spread_cost(item, in_sample_end)
    prior_vol = item["prior_daily_price_vol"].reindex(frame.index)
    cost_per_contract = cost_scalar * prior_vol / reference_vol
    trades = position.round().diff().abs()
    costs = trades * cost_per_contract
    precost = (
        (frame["adjusted"] - frame["adjusted"].shift(1))
        * position.shift(1)
        * item["multiplier"]
    ) / base.CAPITAL
    with_costs = (precost * base.CAPITAL - costs) / base.CAPITAL
    return with_costs, precost


def run_book(spec, out_dir, stem):
    item = build_book(spec)
    prices = item["frame"]
    sample_start = pd.Timestamp("1970-01-01")
    sample_end = prices.index.max()
    in_sample_year, warmup_end = first_in_sample_year(prices, sample_start, sample_end)
    first_year = in_sample_year
    last_year = last_complete_year(prices, sample_end)
    windows = []
    stitched = []
    stitched_precost = []
    weight_rows = []
    while in_sample_year + 1 <= last_year:
        out_sample_year = in_sample_year + 1
        in_sample_start = year_start(first_year)
        in_sample_end = year_end(in_sample_year)
        out_sample_start = year_start(out_sample_year)
        out_sample_end = year_end(out_sample_year)
        in_sample = item["unit_return"].loc[
            (item["unit_return"].index >= in_sample_start)
            & (item["unit_return"].index <= in_sample_end)
        ].dropna()
        oos_prices = prices.loc[
            (prices.index >= out_sample_start) & (prices.index <= out_sample_end)
        ]
        if item["added_on"] > in_sample_end or in_sample.empty or oos_prices.empty:
            raise ValueError("No eligible spread for out-of-sample year %d" % out_sample_year)
        # One relative-value instrument. The correlation weight is 1 and the IDM is 1.
        with_costs, precost = instrument_returns(item, in_sample_end, out_sample_end)
        reported = with_costs[
            (with_costs.index >= out_sample_start) & (with_costs.index <= out_sample_end)
        ].dropna()
        reported_precost = precost[
            (precost.index >= out_sample_start) & (precost.index <= out_sample_end)
        ].dropna()
        if reported.empty:
            raise ValueError("No out-of-sample return in %d for %s" % (out_sample_year, stem))
        stitched.append(reported)
        stitched_precost.append(reported_precost)
        weight_rows.append(dict(out_sample_year=out_sample_year, weight=1.0))
        windows.append(
            dict(
                in_sample_start=str(in_sample_start.date()),
                in_sample_end=str(in_sample_end.date()),
                in_sample_years=in_sample_year - first_year + 1,
                out_sample_year=out_sample_year,
                out_sample_start=str(reported.index.min().date()),
                out_sample_end=str(reported.index.max().date()),
                out_sample_rows=int(reported.shape[0]),
                instruments=1,
                volatility_weight=None,
                weights={item["stub"]: 1.0},
                idm_raw=1.0,
                idm_used=1.0,
                stats_natural=stats_row(reported),
                stats_monthly=stats_row(reported, MONTH),
                stats_natural_precost=stats_row(reported_precost),
            )
        )
        in_sample_year += 1

    stitched_returns = pd.concat(stitched).sort_index()
    stitched_returns = stitched_returns[~stitched_returns.index.duplicated(keep="last")]
    stitched_plain = pd.concat(stitched_precost).sort_index()
    stitched_plain = stitched_plain[~stitched_plain.index.duplicated(keep="last")]
    daily = stats_row(stitched_returns)
    monthly = stats_row(stitched_returns, MONTH)
    precost_daily = stats_row(stitched_plain)

    rows = []
    for window in windows:
        row = dict(
            in_sample_start=window["in_sample_start"],
            in_sample_end=window["in_sample_end"],
            in_sample_years=window["in_sample_years"],
            out_sample_year=window["out_sample_year"],
            out_sample_rows=window["out_sample_rows"],
            instruments=window["instruments"],
            idm_used=window["idm_used"],
            precost_daily_sharpe=window["stats_natural_precost"]["sharpe_ratio"],
        )
        for key in STAT_KEYS:
            row["daily_" + key] = window["stats_natural"][key]
            row["monthly_" + key] = window["stats_monthly"][key]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, stem + "_windows.csv"), index=False)
    stitched_returns.rename("stitched_perc_return").to_csv(
        os.path.join(out_dir, stem + "_returns.csv")
    )
    pd.DataFrame(weight_rows).to_csv(os.path.join(out_dir, stem + "_weights.csv"), index=False)

    summary = dict(
        strategy=spec["strategy"],
        method=spec["method"],
        weighting="one relative-value instrument, so the correlation weight is 1 and the IDM is 1",
        requested_start="1970-01-01",
        requested_end="latest",
        latest_price=str(sample_end.date()),
        data_start=str(prices.index.min().date()),
        data_end=str(prices.index.max().date()),
        warmup_end=str(warmup_end.date()),
        first_in_sample_year=first_year,
        last_out_sample_year=last_year,
        window_count=len(windows),
        stitched_start=str(stitched_returns.index.min().date()),
        stitched_end=str(stitched_returns.index.max().date()),
        stitched_rows=int(stitched_returns.shape[0]),
        instruments_loaded=1,
        skipped=[],
        capital=base.CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        idm_cap=base.IDM_CAP,
        legs=spec["legs"],
        ratios=spec["ratios"],
        rule=spec["rule"],
        costs="leg cash cost times the absolute ratio, measured at the price known before the in-sample end, then scaled by prior spread price volatility; no roll costs",
        data_notes=spec["data_notes"],
        stitched_out_sample_stats_natural=daily,
        stitched_out_sample_stats_monthly=monthly,
        stitched_out_sample_stats_natural_precost=precost_daily,
        windows=windows,
    )
    with open(os.path.join(out_dir, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        spec["title"],
        "======================================================",
        "Requested window: 1970-01-01 through latest, %s." % sample_end.date(),
        "Spread dates %s -> %s." % (prices.index.min().date(), prices.index.max().date()),
        "One relative-value instrument. Correlation weight 1. IDM 1.",
        "Capital %s, risk target %.0f%%." % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100),
        spec["rule_line"],
        "First in-sample year starts only after one year of prices, on %s." % warmup_end.date(),
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (first_year, first_year + 1, last_year, len(windows)),
        "Risk, the rule, and the cash cost used on a date are measured before that date.",
        "The unfinished latest year is not scored.",
        "Stitched out-of-sample returns: %d, %s -> %s."
        % (
            stitched_returns.shape[0],
            stitched_returns.index.min().date(),
            stitched_returns.index.max().date(),
        ),
        "The figures below are the after-cost stats of the stitched out-of-sample returns.",
        "",
        "Stitched out-of-sample stats (natural / daily):",
    ]
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, daily[key]))
    lines.append("")
    lines.append("Stitched out-of-sample stats (monthly):")
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, monthly[key]))
    lines.append("")
    lines.append(
        "Before costs daily: Sharpe=%.6f, ann_mean=%.6f, ann_std=%.6f"
        % (
            precost_daily["sharpe_ratio"],
            precost_daily["ann_mean"],
            precost_daily["ann_std"],
        )
    )
    lines.append("")
    lines.append("Out-of-sample windows:")
    for window in windows:
        lines.append(
            "  IS %s to %s (%d year%s), OOS %d, instruments 1, IDM 1.000, daily Sharpe %.4f, monthly Sharpe %.4f"
            % (
                window["in_sample_start"],
                window["in_sample_end"],
                window["in_sample_years"],
                "" if window["in_sample_years"] == 1 else "s",
                window["out_sample_year"],
                window["stats_natural"]["sharpe_ratio"],
                window["stats_monthly"]["sharpe_ratio"],
            )
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)
    return summary
