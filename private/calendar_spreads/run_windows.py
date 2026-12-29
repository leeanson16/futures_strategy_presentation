"""
Calendar spreads, the VIX calendar spread and butterfly.

VIX123 is short one second month, long 0.5 of the front month, and long
0.5 of the third month, from 2008-01-01. VIX12 is short one second month
and long one front month. Volatility is the standard deviation of those
price changes. EWMAC 16 and Carry 60 are separate forecasts on each
calendar. Each is capped at +/-20. The position is that forecast times
the risk-target size, divided by 10, then a 10% no-trade buffer.

Both legs are VIX, so the 5.4% volatility weight is not applied. The
equal-weight file matches the fixed-weight file. Capital is $2,000,000
and the risk target is 10%. The tenors begin in November 2006.

Each book is saved with and without the one-month wait, for 1970 through
2022-09-30 and for 2000-2021. A window that starts before the tenors
exist reports returns from the first available date.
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
VIX_COST = 2.38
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
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
TITLE = "Calendar spreads, VIX calendar spread and butterfly"


def read_frame(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.loc[: base.SAMPLE_END]
    return frame


def load_leg(stub):
    price_path = os.path.join(base.ROOT, "%s.csv" % stub)
    carry_path = os.path.join(base.ROOT, "%s_carry.csv" % stub)
    return read_frame(price_path), read_frame(carry_path)


def save_case(calendar_name, rule_name, perc, precost, start, end, label, wait, fix_volatility):
    aggregate = window_book.window_of(perc, start, end).dropna()
    plain = window_book.window_of(precost, start, end).dropna()
    daily, monthly = window_book.stats_rows(aggregate)
    pre_daily, _pre_monthly = window_book.stats_rows(plain)
    rule = "after one calendar month" if wait else "when the volatility estimate exists"
    method = (
        "%s with %s, cap +/-20, then a 10%% buffer. "
        "Both legs are VIX, so the 5.4%% volatility weight is not applied. "
        "Costs included, rolls excluded. Ran 1 instrument."
        % (calendar_name, rule_name)
    )
    summary = dict(
        book="vix_calendar",
        calendar=calendar_name,
        rule=rule_name,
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
        "Calendar %s, rule %s. Both legs are VIX, so the 5.4%% volatility weight is not applied. IDM 1."
        % (calendar_name, rule_name),
        method,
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
    stem = "calendar_%s_%s_%s_%s_%s" % (calendar_name, rule_name, label, warmup, vol_label)
    window_book.write_result(OUT_DIR, stem, "\n".join(lines) + "\n", summary, aggregate)


def main():
    adjusted = {}
    current = {}
    carry = {}
    for stub in ("vix1", "vix2", "vix3"):
        prices, carry_frame = load_leg(stub)
        adjusted[stub] = prices["adjusted"].astype(float)
        current[stub] = prices["underlying"].astype(float)
        carry[stub] = carry_frame
    for spec in CALENDARS:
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
        price = built["adjusted_prices_dict"][name]
        risk = standardDeviation(
            adjusted_price=price,
            current_price=built["current_prices_dict"][name],
            use_perc_returns=False,
            annualise_stdev=True,
        )
        average = calculate_position_series_given_variable_risk(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            fx=built["fx_series_dict"][name],
            multiplier=built["multipliers"][name],
            instrument_risk=risk,
        )
        cost_scalar = float(sum(abs(ratio) for ratio in ratios) * VIX_COST)
        for rule_name, rule_spec in RULES:
            forecast = calculate_combined_forecast(
                adjusted_price=price,
                stdev_ann_perc=risk,
                carry_price=built["carry_prices_dict"][name],
                rule_spec=rule_spec,
            )
            optimal = forecast.reindex(average.index).ffill() * average / 10
            position = window_book.buffer_position(optimal, average)
            for wait in (True, False):
                held = window_book.held_position(position, price, wait)
                perc = calculate_perc_returns_with_costs(
                    position_contracts_held=held,
                    adjusted_price=price,
                    fx_series=built["fx_series_dict"][name],
                    stdev_series=risk,
                    multiplier=built["multipliers"][name],
                    capital_required=CAPITAL,
                    cost_per_contract=cost_scalar,
                )
                precost = calculate_perc_returns(
                    position_contracts_held=held,
                    adjusted_price=price,
                    multiplier=built["multipliers"][name],
                    fx_series=built["fx_series_dict"][name],
                    capital_required=CAPITAL,
                )
                for start_text, end_text, label in window_book.WINDOWS:
                    start = pd.Timestamp(start_text)
                    end = pd.Timestamp(end_text)
                    for fix_volatility in (True, False):
                        save_case(
                            name, rule_name, perc, precost, start, end, label, wait, fix_volatility
                        )


if __name__ == "__main__":
    main()
