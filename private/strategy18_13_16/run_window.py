"""
Strategy 18 with strategy 13, plus strategy 16, on one jumbo book.

The strategy 18 forecast is the asset-class EWMAC mix, with each speed
multiplied by the strategy 13 volatility attenuation before its scalar.
The strategy 16 forecast is unchanged: equities are 10% trend and 90%
carry, and every other class is the equal mix of EWMAC 16, 32, and 64
and carry spans 5, 20, 60, and 120. The two capped forecasts are averaged,
multiplied by the two-rule diversification multiplier 1.02, and capped
at +/-20.

This run is the 1970-01-01 through 2022-09-30 window, with the one-month
wait and the volatility class fixed at 5.4%. Capital is $50,000,000.
"""

import importlib.util
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))
sys.path.insert(0, os.path.join(ROOT, "private/strategy4"))

from chapter1 import MONTH, calculate_stats
from chapter3 import calculate_perc_returns, calculate_position_series_given_variable_risk
from chapter4_static_instrument_selection import div_multiplier_from_np
from chapter5 import calculate_perc_returns_with_costs
from chapter11 import get_fdm
import window_book
import run_jumbo_handcraft as base

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
START = pd.Timestamp("1970-01-01")
END = pd.Timestamp("2022-09-30")
TWO_RULE_FDM = get_fdm(2)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stats_pair(series):
    clean = series.dropna()
    daily = {key: float(value) for key, value in calculate_stats(clean).items()}
    monthly = {key: float(value) for key, value in calculate_stats(clean, MONTH).items()}
    return daily, monthly


def book_returns(prepared, names, weights, idm):
    costs = {}
    plain = {}
    for name in names:
        item = prepared[name]
        average = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL * idm * weights[name],
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        position = window_book.buffer_position(
            (item["forecast"] * average / 10).reindex(average.index), average
        )
        position = window_book.held_position(position, item["frame"]["adjusted"], True)
        costs[name] = calculate_perc_returns_with_costs(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            fx_series=item["fx"],
            stdev_series=item["risk"],
            multiplier=item["multiplier"],
            capital_required=base.CAPITAL,
            cost_per_contract=item["cost"],
        )
        plain[name] = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
    aggregate = window_book.window_of(
        pd.DataFrame(costs).sort_index().sum(axis=1, min_count=1), START, END
    ).dropna()
    precost = window_book.window_of(
        pd.DataFrame(plain).sort_index().sum(axis=1, min_count=1), START, END
    ).dropna()
    daily, monthly = stats_pair(aggregate)
    pre_daily, pre_monthly = stats_pair(precost)
    return aggregate, daily, monthly, pre_daily, pre_monthly


def main():
    strategy18 = load_module(
        "strategy18_with_13",
        os.path.join(ROOT, "private/strategy18_strategy13/run_windows.py"),
    )
    strategy16 = load_module(
        "strategy16_rules",
        os.path.join(ROOT, "private/strategy16/run_windows.py"),
    )
    prepared = window_book.load_book(require_carry=True)
    strategy18.attach_forecasts(prepared)
    for item in prepared:
        item["forecast_18"] = item["forecast"]
    strategy16.attach_forecasts(prepared)
    for item in prepared:
        item["forecast_16"] = item["forecast"]
        pair = pd.concat([item["forecast_18"], item["forecast_16"]], axis=1, sort=False)
        item["forecast"] = (pair.mean(axis=1, skipna=False) * TWO_RULE_FDM).clip(-20, 20)

    by_stub = {item["stub"]: item for item in prepared}
    unit = {}
    for item in prepared:
        position = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL,
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        position = window_book.held_position(position, item["frame"]["adjusted"], True)
        unit[item["stub"]] = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
    alive = [
        item for item in prepared if item["frame"]["adjusted"].dropna().index.min() <= END
    ]
    panel = pd.DataFrame({item["stub"]: unit[item["stub"]] for item in alive}).sort_index()
    panel = panel[(panel.index >= START) & (panel.index <= END)]
    names = [name for name in panel.columns if panel[name].dropna().shape[0] >= base.MIN_ROWS]
    values = panel[names].corr().fillna(0.0).values.copy()
    np.fill_diagonal(values, 1.0)
    weights, vol_weight, class_shares = window_book.grouped_weights(
        [by_stub[name] for name in names], True
    )
    raw_idm = float(div_multiplier_from_np(np.array([weights[name] for name in names]), values))
    idm = min(raw_idm, base.IDM_CAP)

    saved_forecast = {name: by_stub[name]["forecast"] for name in names}
    for name in names:
        by_stub[name]["forecast"] = by_stub[name]["forecast_18"]
    _agg18, daily18, monthly18, pre_daily18, pre_monthly18 = book_returns(
        by_stub, names, weights, idm
    )
    for name in names:
        by_stub[name]["forecast"] = saved_forecast[name]
    aggregate, daily, monthly, pre_daily, pre_monthly = book_returns(
        by_stub, names, weights, idm
    )

    summary = dict(
        book="jumbo",
        strategies="18+13+16",
        forecast_mix="equal weight of the strategy 18+13 forecast and the strategy 16 forecast, times FDM 1.02, cap +/-20",
        fix_volatility_weight=True,
        volatility_class_weight=vol_weight,
        asset_class_weights=class_shares,
        wait_one_month=True,
        instruments=len(names),
        idm_raw=raw_idm,
        idm_used=idm,
        two_rule_fdm=TWO_RULE_FDM,
        sample_start=str(START.date()),
        sample_end=str(END.date()),
        return_start=str(aggregate.index.min().date()),
        return_end=str(aggregate.index.max().date()),
        return_rows=int(aggregate.shape[0]),
        stats_daily_with_costs=daily,
        stats_monthly_with_costs=monthly,
        stats_daily_precost=pre_daily,
        stats_monthly_precost=pre_monthly,
        strategy_18_13_for_comparison=dict(
            stats_daily_with_costs=daily18,
            stats_monthly_with_costs=monthly18,
            stats_daily_precost=pre_daily18,
            stats_monthly_precost=pre_monthly18,
        ),
    )
    with open(os.path.join(OUT_DIR, "jumbo_1970_2022_one_month_vol54_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    aggregate.rename("aggregate_perc_return").to_csv(
        os.path.join(OUT_DIR, "jumbo_1970_2022_one_month_vol54_returns.csv")
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
