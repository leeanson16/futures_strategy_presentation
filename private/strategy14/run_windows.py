"""
Strategy 14 on the jumbo book.

Strategy 14 is trend on a synthetic spot. The spot is the adjusted futures
price minus cumulative carry, so the trend is not paid the roll. The
forecast is an equal mix of EWMAC at speeds 16, 32, and 64, each capped at
+/-20, computed on that spot. The mix uses the three-rule forecast
diversification multiplier and is capped at +/-20. The position is that
forecast times the variable-risk position, divided by 10, then a 10%
no-trade buffer. Profits use the futures price. Costs are the
volatility-scaled cash cost. Rolls are not charged.

The jumbo book uses the page 142 groups. Similar groups, then instruments,
share equally. One set of results fixes the volatility class at 5.4% and
splits the rest across the other classes. The other set gives every asset
class, including volatility, the same share. The multiplier is
1 / sqrt(w' C w), capped at 2.5. Capital is $50,000,000.

Each weighting is saved with and without the one-month wait, for 1970
through 2022-09-30 and for 2000-2021. Prices inside the first month stay
in the volatility estimate when the wait is on.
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
sys.path.insert(0, os.path.join(ROOT, "private/strategy4"))
sys.path.insert(0, os.path.join(ROOT, "private/strategy5"))
sys.path.insert(0, os.path.join(ROOT, "private/strategy7"))
sys.path.insert(0, os.path.join(ROOT, "private/strategy14"))

from chapter1 import MONTH, calculate_stats
from chapter3 import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
)
from chapter4_static_instrument_selection import div_multiplier_from_np
from chapter5 import calculate_perc_returns_with_costs
from chapter8 import apply_buffer_single_period
from chapter11 import calculate_position_with_forecast_applied, get_fdm
from chapter14 import calculate_synthetic_spot
import run_jumbo_grouped_handcraft as grouped
import run_jumbo_handcraft as base

# The shipped S&P file ends on this date.
base.SAMPLE_END = pd.Timestamp("2022-09-30")
base.SAMPLE_START = pd.Timestamp("1970-01-01")

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOWS = (
    ("1970-01-01", "2022-09-30", "1970_2022"),
    ("2000-01-01", "2021-12-31", "2000_2021"),
)
RULE_SPEC = [
    dict(function="ewmac", fast_span=16),
    dict(function="ewmac", fast_span=32),
    dict(function="ewmac", fast_span=64),
]
FORECAST_DIVERSIFICATION_MULTIPLIER = get_fdm(len(RULE_SPEC))


def stats_rows(series):
    clean = series.dropna()
    daily = {key: float(value) for key, value in calculate_stats(clean).items()}
    monthly = {key: float(value) for key, value in calculate_stats(clean, MONTH).items()}
    return daily, monthly


def carry_path_for(stub):
    if stub in base.SHIPPED_SUBSTITUTES:
        stem = base.SHIPPED_SUBSTITUTES[stub][0].replace(".csv", "")
        shipped = os.path.join(base.ROOT, "%s_carry.csv" % stem)
        if os.path.exists(shipped):
            return shipped
    jumbo = os.path.join(base.JUMBO_PRICES, "%s_carry.csv" % stub)
    if os.path.exists(jumbo):
        return jumbo
    shipped = os.path.join(base.ROOT, "%s_carry.csv" % stub)
    if os.path.exists(shipped):
        return shipped
    return None


def read_carry(path):
    if path is None:
        return None
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.loc[: base.SAMPLE_END]
    needed = ["PRICE", "CARRY", "PRICE_CONTRACT", "CARRY_CONTRACT"]
    if any(column not in frame.columns for column in needed):
        return None
    if frame[["PRICE", "CARRY"]].dropna().empty:
        return None
    return frame[needed]


def forecast_position(average, risk, carry, adjusted):
    # The forecast sees the synthetic spot. The position is still marked on the futures price.
    spot = calculate_synthetic_spot(adjusted, carry)
    optimal = calculate_position_with_forecast_applied(
        average_position=average,
        stdev_ann_perc=risk,
        carry_price=carry,
        adjusted_price=spot,
        rule_spec=RULE_SPEC,
    )
    optimal = optimal.reindex(average.index)
    return buffer_position(optimal, average)


def buffer_position(optimal_position, average_position, buffer_size=0.10):
    # Chapter 8 looks up the buffer by row. These series are indexed by date.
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


def held_position(position, prices, wait):
    if not wait:
        return position
    held, _add_on = grouped.position_after_one_month(position, prices)
    return held


def window_of(series, sample_start, sample_end):
    return series[(series.index >= sample_start) & (series.index <= sample_end)]


def write_result(stem, text, summary, aggregate):
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    with open(os.path.join(OUT_DIR, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    aggregate.rename("aggregate_perc_return").to_csv(os.path.join(OUT_DIR, stem + "_returns.csv"))
    print(text)


def format_block(title, daily, monthly):
    return [
        "%s daily: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, skew=%.4f, avg_drawdown=%.4f, max_drawdown=%.4f"
        % (
            title,
            daily["sharpe_ratio"],
            daily["ann_mean"],
            daily["ann_std"],
            daily["skew"],
            daily["avg_drawdown"],
            daily["max_drawdown"],
        ),
        "%s monthly: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, avg_drawdown=%.4f, max_drawdown=%.4f"
        % (
            title,
            monthly["sharpe_ratio"],
            monthly["ann_mean"],
            monthly["ann_std"],
            monthly["avg_drawdown"],
            monthly["max_drawdown"],
        ),
    ]



def load_jumbo():
    config = pd.read_csv(grouped.CONFIG).set_index("instrument")
    mapping = pd.read_csv(base.MAPPING)
    items = []
    for _, row in mapping.iterrows():
        stub = row.afts_stub
        if not isinstance(stub, str) or not stub or stub not in config.index:
            continue
        group = grouped.CLASS_TO_GROUP.get(config.loc[stub, "asset_class"])
        if group is None:
            continue
        path, _source = base.resolve_price_path(stub)
        if path is None:
            continue
        frame = base.read_price_csv(path)
        if len(frame[["adjusted", "underlying"]].dropna()) < base.MIN_ROWS:
            continue
        carry = read_carry(carry_path_for(stub))
        if carry is None:
            continue
        meta = config.loc[stub]
        items.append(
            dict(
                stub=stub,
                market_code=row.market_code,
                name=row.appendix_name,
                currency=str(row.currency).lower(),
                multiplier=float(row.multiplier),
                frame=frame,
                carry=carry,
                group=group,
                per_block=float(meta.per_block_cost),
                percentage=float(meta.percentage_cost),
                per_trade=float(meta.per_trade_cost),
            )
        )
    fx_cache = {}
    prepared = []
    for item in items:
        risk, fx = base.instrument_risk_and_fx(item, fx_cache)
        group, subgroup = grouped.subgroup_of(item["stub"])
        if group != item["group"] or subgroup is None:
            continue
        item["risk"] = risk
        item["fx"] = fx
        item["subgroup"] = subgroup
        price = float(item["frame"]["underlying"].dropna().iloc[-1])
        item["cost"] = (
            item["per_block"] + item["percentage"] * price * item["multiplier"] + item["per_trade"]
        )
        prepared.append(item)
    return prepared


def grouped_weights(prepared, fix_volatility):
    by_group = {}
    for item in prepared:
        by_group.setdefault(item["group"], []).append(item)
    groups = list(by_group)
    if fix_volatility:
        shares = base.group_risk_shares(groups)
    else:
        share = 1.0 / len(groups)
        shares = {group: share for group in groups}
    weights = {}
    for group, members in by_group.items():
        subgroups = {}
        for item in members:
            subgroups.setdefault(item["subgroup"], []).append(item["stub"])
        subgroup_risk = shares[group] / len(subgroups)
        for names in subgroups.values():
            each = subgroup_risk / len(names)
            for name in names:
                weights[name] = each
    return weights, shares.get(base.VOLATILITY_GROUP)


def run_jumbo(prepared):
    by_stub = {item["stub"]: item for item in prepared}
    for wait in (True, False):
        unit = {}
        for item in prepared:
            position = calculate_position_series_given_variable_risk(
                capital=base.CAPITAL,
                risk_target_tau=base.RISK_TARGET,
                fx=item["fx"],
                multiplier=item["multiplier"],
                instrument_risk=item["risk"],
            )
            position = held_position(position, item["frame"]["adjusted"], wait)
            unit[item["stub"]] = calculate_perc_returns(
                position_contracts_held=position,
                adjusted_price=item["frame"]["adjusted"],
                multiplier=item["multiplier"],
                fx_series=item["fx"],
                capital_required=base.CAPITAL,
            )
        for start, end, label in WINDOWS:
            start = pd.Timestamp(start)
            end = pd.Timestamp(end)
            alive = [
                item
                for item in prepared
                if item["frame"]["adjusted"].dropna().index.min() <= end
            ]
            panel = pd.DataFrame({item["stub"]: unit[item["stub"]] for item in alive}).sort_index()
            panel = panel[(panel.index >= start) & (panel.index <= end)]
            names = [name for name in panel.columns if panel[name].dropna().shape[0] >= base.MIN_ROWS]
            values = np.array(panel[names].corr().fillna(0.0).values, dtype=float, copy=True)
            np.fill_diagonal(values, 1.0)
            corr = pd.DataFrame(values, index=names, columns=names)
            for fix_volatility in (True, False):
                run_one(
                    by_stub,
                    names,
                    corr,
                    start,
                    end,
                    label,
                    wait,
                    fix_volatility,
                )


def run_one(by_stub, names, corr, start, end, label, wait, fix_volatility):
    weights, vol_weight = grouped_weights(
        [by_stub[name] for name in names], fix_volatility
    )
    vector = np.array([weights[name] for name in names], dtype=float)
    raw_idm = float(div_multiplier_from_np(vector, corr.loc[names, names].values))
    idm = min(raw_idm, base.IDM_CAP)
    costs = {}
    plain = {}
    for name in names:
        item = by_stub[name]
        average = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL * idm * weights[name],
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        position = forecast_position(
            average,
            item["risk"],
            item["carry"],
            item["frame"]["adjusted"],
        )
        position = held_position(position, item["frame"]["adjusted"], wait)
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
    aggregate = window_of(
        pd.DataFrame(costs).sort_index().sum(axis=1, min_count=1), start, end
    ).dropna()
    precost = window_of(
        pd.DataFrame(plain).sort_index().sum(axis=1, min_count=1), start, end
    ).dropna()
    daily, monthly = stats_rows(aggregate)
    pre_daily, _pre_monthly = stats_rows(precost)
    rule = "after one calendar month" if wait else "when the volatility estimate exists"
    if fix_volatility:
        weight_line = "Volatility class weight %.4f%%, fixed. IDM %.3f (raw %.3f, cap 2.5)."
    else:
        weight_line = "Volatility class weight %.4f%%, equal with the other asset classes. IDM %.3f (raw %.3f, cap 2.5)."
    summary = dict(
        book="jumbo",
        fix_volatility_weight=fix_volatility,
        volatility_class_weight=vol_weight,
        wait_one_month=wait,
        instruments=len(names),
        idm_raw=raw_idm,
        idm_used=idm,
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
        "Strategy 14, jumbo portfolio, grouped handcraft",
        "===============================================",
        "Window %s through %s. Position starts %s." % (start.date(), end.date(), rule),
        weight_line % (100 * vol_weight, idm, raw_idm),
        "EWMAC 16, 32, and 64 on the synthetic spot. FDM %.2f, then a 10%% buffer. Profits use the futures price. Costs included, rolls excluded. Ran %d instruments."
        % (FORECAST_DIVERSIFICATION_MULTIPLIER, len(names)),
        "Returns: %d, %s -> %s. Capital %s."
        % (
            aggregate.shape[0],
            aggregate.index.min().date(),
            aggregate.index.max().date(),
            f"{base.CAPITAL:,.0f}",
        ),
    ]
    lines.extend(format_block("With costs", daily, monthly))
    lines.append(
        "Before costs daily: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f"
        % (pre_daily["sharpe_ratio"], pre_daily["ann_mean"], pre_daily["ann_std"])
    )
    warmup = "one_month" if wait else "from_first_vol"
    vol_label = "vol54" if fix_volatility else "vol_equal"
    stem = "jumbo_%s_%s_%s" % (label, warmup, vol_label)
    write_result(stem, "\n".join(lines) + "\n", summary, aggregate)


def main():
    run_jumbo(load_jumbo())


if __name__ == "__main__":
    main()
