"""
Risk regime on the jumbo book.

Risk regime adds a volatility regime to the combined forecast. The forecast
is an equal mix of carry smoothed over 60 days and EWMAC at speeds 16, 32,
and 64. Each EWMAC forecast is multiplied by 2 - 1.5 times the expanding
quantile of volatility over its ten-year average. Carry is not attenuated.
Each rule is capped at +/-20. The mix uses the four-rule forecast
diversification multiplier and is capped at +/-20. The position is that
forecast times the variable-risk position, divided by 10, then a 10%
no-trade buffer. Costs are the volatility-scaled cash cost. Rolls are not
charged.

The jumbo book uses the grouped asset classes. The volatility class is 5.4%. The
other classes, then similar groups, then instruments, share equally. The
multiplier is 1 / sqrt(w' C w), capped at 2.5. Capital is $50,000,000.

Each book is saved with and without the one-month wait, for 1970 through
2022-09-30 and for 2000-2021. Prices inside the first month stay in the
volatility estimate when the wait is on.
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
sys.path.insert(0, os.path.join(ROOT, "private/portfolio_risk"))
sys.path.insert(0, os.path.join(ROOT, "private/trading_costs"))
sys.path.insert(0, os.path.join(ROOT, "private/forecast_strength"))
sys.path.insert(0, os.path.join(ROOT, "private/risk_regime"))

from performance_stats import MONTH, calculate_stats
from variable_risk import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
    standardDeviation,
)
from static_instrument_selection import div_multiplier_from_np
from trading_costs import calculate_perc_returns_with_costs
from buffering import apply_buffer_single_period
import risk_regime
from combined import get_fdm
from risk_regime import calculate_position_with_forecast_and_vol_scalar_applied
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
    dict(function="carry", span=60),
    dict(function="ewmac", fast_span=16),
    dict(function="ewmac", fast_span=32),
    dict(function="ewmac", fast_span=64),
]
FORECAST_DIVERSIFICATION_MULTIPLIER = get_fdm(len(RULE_SPEC))
risk_regime.APPLY_VOL_REGIME_TO_EWMAC = True
risk_regime.APPLY_VOL_REGIME_TO_CARRY = False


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


def _quantile_of_points_in_data_series(data_series):
    # Past values strictly below the current value, divided by the points so far.
    values = np.asarray(data_series, dtype=float)
    valid_idx = np.flatnonzero(~np.isnan(values))
    valid = values[valid_idx]
    order = np.argsort(valid, kind="mergesort")
    rank_of_sorted = np.empty(len(valid), dtype=np.int64)
    rank = 0
    previous = None
    for position, value in enumerate(valid[order]):
        if previous is None or value != previous:
            rank += 1
            previous = value
        rank_of_sorted[position] = rank
    ranks = np.empty(len(valid), dtype=np.int64)
    ranks[order] = rank_of_sorted
    tree = np.zeros(rank + 1, dtype=np.int64)
    results = np.zeros(len(values), dtype=float)
    seen = 0
    for row, value in enumerate(values):
        if np.isnan(value):
            continue
        current_rank = int(ranks[seen])
        count_below = 0
        index = current_rank - 1
        while index > 0:
            count_below += tree[index]
            index -= index & -index
        results[row] = count_below / (row + 1)
        index = current_rank
        while index < len(tree):
            tree[index] += 1
            index += index & -index
        seen += 1
    return pd.Series(results, index=data_series.index)


def _apply_vol_regime_to_forecast(scaled_forecast, stdev_ann_perc):
    attenuation = risk_regime.get_attenuation(stdev_ann_perc)
    return scaled_forecast * attenuation


risk_regime.quantile_of_points_in_data_series = _quantile_of_points_in_data_series
risk_regime.apply_vol_regime_to_forecast = _apply_vol_regime_to_forecast


def forecast_position(average, risk, carry, adjusted):
    optimal = calculate_position_with_forecast_and_vol_scalar_applied(
        average_position=average,
        stdev_ann_perc=risk,
        carry_price=carry,
        adjusted_price=adjusted,
        rule_spec=RULE_SPEC,
    )
    optimal = optimal.reindex(average.index)
    return buffer_position(optimal, average)


def buffer_position(optimal_position, average_position, buffer_size=0.10):
    # Buffering looks up the buffer by row. These series are indexed by date.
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
        stub = row.stub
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
                name=row.instrument_name,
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


def grouped_weights(prepared):
    by_group = {}
    for item in prepared:
        by_group.setdefault(item["group"], []).append(item)
    shares = base.group_risk_shares(list(by_group))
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
            weights, vol_weight = grouped_weights([by_stub[name] for name in names])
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
                    average, item["risk"], item["carry"], item["frame"]["adjusted"]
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
            summary = dict(
                book="jumbo",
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
                "Risk regime, jumbo portfolio, grouped handcraft",
                "===============================================",
                "Window %s through %s. Position starts %s."
                % (start.date(), end.date(), rule),
                "Volatility class weight %.4f%%. IDM %.3f (raw %.3f, cap 2.5)."
                % (100 * vol_weight, idm, raw_idm),
                "60-day carry plus EWMAC 16, 32, and 64. EWMAC is scaled by the volatility regime. FDM %.2f, then a 10%% buffer. Costs included, rolls excluded. Ran %d instruments."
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
            stem = "jumbo_%s_%s" % (label, "one_month" if wait else "from_first_vol")
            write_result(stem, "\n".join(lines) + "\n", summary, aggregate)


def main():
    run_jumbo(load_jumbo())


if __name__ == "__main__":
    main()
