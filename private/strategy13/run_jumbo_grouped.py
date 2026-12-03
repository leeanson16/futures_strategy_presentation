"""
Strategy 13 on the jumbo portfolio, using the strategy 4 grouped handcraft weights.

Strategy 13 adds a volatility regime to the combined forecast. The forecast is
an equal mix of carry smoothed over 60 days and EWMAC at speeds 16, 32, and
64. Each EWMAC forecast is multiplied by a volatility attenuation of
2 - 1.5 times the expanding quantile of current volatility divided by its
ten-year average. Carry is not attenuated. Each rule is capped at ±20. The mix
is multiplied by the forecast diversification multiplier for four rules, 1.23,
and capped at ±20. The position is that forecast times the strategy 4 size,
divided by 10. A no-trade buffer of 10% of the average position then holds the
last trade while the optimal position stays inside that band. Volatility
instruments take 5.4% of instrument weight. Costs use the jumbo instrument
config and exclude rolls, as in chapter13.py. Reported returns run from
2000-01-01 through 2021-12-31. Capital is $50,000,000 and the risk target is 20%.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/private/strategy4")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chapter1 import BUSINESS_DAYS_IN_YEAR, calculate_stats
from chapter3 import calculate_perc_returns, calculate_position_series_given_variable_risk
from chapter4_static_instrument_selection import div_multiplier_from_np
from chapter5 import calculate_perc_returns_with_costs
from chapter8 import apply_buffer_single_period
import chapter13
from chapter11 import get_fdm
from chapter13 import calculate_position_with_forecast_and_vol_scalar_applied
from scipy.stats import linregress
import chapter5
import run_jumbo_grouped_handcraft as grouped
import run_jumbo_handcraft as base


def _deflated_costs(stddev_series, cost_per_contract):
    # The last point is a position in the series, not a date label.
    stdev_daily_price = stddev_series.daily_risk_price_terms()
    final_stdev = stdev_daily_price.iloc[-1]
    cost_deflator = stdev_daily_price / final_stdev
    return cost_per_contract * cost_deflator


chapter5.calculate_deflated_costs = _deflated_costs

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RULE_SPEC = [
    dict(function="carry", span=60),
    dict(function="ewmac", fast_span=16),
    dict(function="ewmac", fast_span=32),
    dict(function="ewmac", fast_span=64),
]
FORECAST_DIVERSIFICATION_MULTIPLIER = get_fdm(len(RULE_SPEC))

# Chapter 13 sets these only inside its demo, and its attenuation helper
# quantiles the forecast instead of the volatility series it is passed.
chapter13.APPLY_VOL_REGIME_TO_EWMAC = True
chapter13.APPLY_VOL_REGIME_TO_CARRY = False


def _quantile_of_points_in_data_series(data_series):
    # Same definition as chapter 13: past values strictly below the current
    # value, divided by the number of points so far. NaNs never count as lower.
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
    attenuation = chapter13.get_attenuation(stdev_ann_perc)
    return scaled_forecast * attenuation


chapter13.quantile_of_points_in_data_series = _quantile_of_points_in_data_series
chapter13.apply_vol_regime_to_forecast = _apply_vol_regime_to_forecast


def cash_cost_per_contract(per_block, percentage, per_trade, price, multiplier):
    # Scalar cash cost at the sample's last price. Chapter 5 then scales it with volatility.
    return float(per_block) + float(percentage) * float(price) * float(multiplier) + float(per_trade)


def resolve_carry_path(stub):
    if stub in base.SHIPPED_SUBSTITUTES:
        stem = base.SHIPPED_SUBSTITUTES[stub][0].replace(".csv", "")
        shipped = os.path.join(base.ROOT, "%s_carry.csv" % stem)
        if os.path.exists(shipped):
            return shipped
    jumbo = os.path.join(base.JUMBO_PRICES, "%s_carry.csv" % stub)
    if os.path.exists(jumbo):
        return jumbo
    return None


def read_carry(path):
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


def main():
    config = pd.read_csv(grouped.CONFIG)
    asset_class = dict(zip(config.instrument, config.asset_class))
    costs = config.set_index("instrument")[
        ["per_block_cost", "percentage_cost", "per_trade_cost"]
    ]
    mapping = pd.read_csv(base.MAPPING)
    instruments = []
    skipped = []
    for _, row in mapping.iterrows():
        stub = row.afts_stub
        if not isinstance(stub, str) or not stub:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.appendix_name,
                    reason="no price file in the source dataset",
                )
            )
            continue
        if stub == "gas_last":
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.appendix_name,
                    reason="jumbo gas_last was removed and there is no separate shipped last-day gas series",
                )
            )
            continue
        group = grouped.CLASS_TO_GROUP.get(asset_class.get(stub))
        if group is None:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.appendix_name,
                    reason="no suggested asset group for %s" % asset_class.get(stub),
                )
            )
            continue
        path, source = base.resolve_price_path(stub)
        if path is None:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.appendix_name,
                    reason="no price file",
                )
            )
            continue
        frame = base.read_price_csv(path)
        usable = frame[["adjusted", "underlying"]].dropna()
        if len(usable) < base.MIN_ROWS:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.appendix_name,
                    reason="fewer than %d aligned prices" % base.MIN_ROWS,
                )
            )
            continue
        carry_path = resolve_carry_path(stub)
        carry = read_carry(carry_path) if carry_path else None
        if carry is None:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.appendix_name,
                    reason="no carry file",
                )
            )
            continue
        instruments.append(
            dict(
                stub=stub,
                market_code=row.market_code,
                name=row.appendix_name,
                currency=str(row.currency).lower(),
                multiplier=float(row.multiplier),
                source=source,
                frame=frame,
                carry=carry,
                group=group,
                costs=costs.loc[stub],
                note=base.SHIPPED_SUBSTITUTES.get(stub, (None, None))[1],
            )
        )

    fx_cache = {}
    sub_returns = {}
    prepared = []
    for item in instruments:
        risk, fx = base.instrument_risk_and_fx(item, fx_cache)
        position = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL,
            risk_target_tau=base.RISK_TARGET,
            fx=fx,
            multiplier=item["multiplier"],
            instrument_risk=risk,
        )
        perc = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=fx,
            capital_required=base.CAPITAL,
        )
        if position.dropna().empty or perc.dropna().empty:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        item["risk"] = risk
        item["fx"] = fx
        sub_returns[item["stub"]] = perc
        prepared.append(item)

    names = [item["stub"] for item in prepared]
    returns = pd.DataFrame(sub_returns).reindex(columns=names)
    corr = returns.corr().reindex(index=names, columns=names)
    corr_values = np.array(corr.fillna(0.0).values, dtype=float, copy=True)
    np.fill_diagonal(corr_values, 1.0)
    corr_frame = pd.DataFrame(corr_values, index=names, columns=names)

    for item in prepared:
        group, subgroup = grouped.subgroup_of(item["stub"])
        if group != item["group"] or subgroup is None:
            raise RuntimeError("No similar group for %s" % item["stub"])
        item["subgroup"] = subgroup

    by_group = {group: [] for group in grouped.GROUP_MEMBERS}
    for item in prepared:
        by_group[item["group"]].append(item)
    active_groups = [group for group, members in by_group.items() if members]
    group_shares = base.group_risk_shares(active_groups)

    weights = {}
    for group in active_groups:
        members = by_group[group]
        group_risk = group_shares[group]
        subgroups = {}
        for item in members:
            subgroups.setdefault(item["subgroup"], []).append(item["stub"])
        subgroup_risk = group_risk / len(subgroups)
        for subgroup_names in subgroups.values():
            instrument_weight = subgroup_risk / len(subgroup_names)
            for name in subgroup_names:
                weights[name] = instrument_weight

    ordered = [item["stub"] for item in prepared]
    weight_vector = np.array([weights[name] for name in ordered], dtype=float)
    aligned = corr_frame.loc[ordered, ordered].values
    raw_idm = float(div_multiplier_from_np(weight_vector, aligned))
    idm = min(raw_idm, base.IDM_CAP)

    sample_start = base.SAMPLE_START
    sample_end = base.SAMPLE_END
    perc_returns = {}
    precost_returns = {}
    long_only_returns = {}
    per_instrument = []
    for item in prepared:
        name = item["stub"]
        average_position = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL * idm * weights[name],
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        optimal = calculate_position_with_forecast_and_vol_scalar_applied(
            average_position=average_position,
            stdev_ann_perc=item["risk"],
            carry_price=item["carry"],
            adjusted_price=item["frame"]["adjusted"],
            rule_spec=RULE_SPEC,
        )
        position = buffer_position(optimal, average_position)
        final_price = item["frame"]["underlying"].dropna().iloc[-1]
        cost_scalar = cash_cost_per_contract(
            item["costs"].per_block_cost,
            item["costs"].percentage_cost,
            item["costs"].per_trade_cost,
            final_price,
            item["multiplier"],
        )
        perc = calculate_perc_returns_with_costs(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            fx_series=item["fx"],
            stdev_series=item["risk"],
            multiplier=item["multiplier"],
            capital_required=base.CAPITAL,
            cost_per_contract=cost_scalar,
        )
        precost = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
        perc = perc[(perc.index >= sample_start) & (perc.index <= sample_end)]
        precost = precost[(precost.index >= sample_start) & (precost.index <= sample_end)]
        position = position[(position.index >= sample_start) & (position.index <= sample_end)]
        long_only = calculate_perc_returns_with_costs(
            position_contracts_held=average_position,
            adjusted_price=item["frame"]["adjusted"],
            fx_series=item["fx"],
            stdev_series=item["risk"],
            multiplier=item["multiplier"],
            capital_required=base.CAPITAL,
            cost_per_contract=cost_scalar,
        )
        long_only = long_only[(long_only.index >= sample_start) & (long_only.index <= sample_end)]
        perc_returns[name] = perc
        precost_returns[name] = precost
        long_only_returns[name] = long_only
        stats = calculate_stats(perc.dropna())
        valid_position = position.dropna()
        long_fraction = float((valid_position > 0).mean()) if len(valid_position) else None
        short_fraction = float((valid_position < 0).mean()) if len(valid_position) else None
        per_instrument.append(
            dict(
                stub=name,
                market_code=item["market_code"],
                name=item["name"],
                group=item["group"],
                subgroup=item["subgroup"],
                weight=weights[name],
                cost_per_contract=cost_scalar,
                long_fraction=long_fraction,
                short_fraction=short_fraction,
                rows=int(perc.dropna().shape[0]),
                start=str(perc.dropna().index.min().date()) if perc.dropna().shape[0] else "",
                end=str(perc.dropna().index.max().date()) if perc.dropna().shape[0] else "",
                ann_mean=float(stats["ann_mean"]),
                ann_std=float(stats["ann_std"]),
                sharpe_ratio=float(stats["sharpe_ratio"]),
                max_drawdown=float(stats["max_drawdown"]),
                final_position=float(valid_position.iloc[-1]) if len(valid_position) else None,
                note=item["note"],
            )
        )

    aggregate = pd.DataFrame(perc_returns).sort_index().sum(axis=1, min_count=1).dropna()
    precost_aggregate = pd.DataFrame(precost_returns).sort_index().sum(axis=1, min_count=1).dropna()
    long_only_aggregate = pd.DataFrame(long_only_returns).sort_index().sum(axis=1, min_count=1).dropna()
    aggregate_stats = calculate_stats(aggregate)
    precost_stats = calculate_stats(precost_aggregate)
    long_only_stats = calculate_stats(long_only_aggregate)
    both = pd.concat([long_only_aggregate.rename("long_only"), aggregate.rename("strat13")], axis=1).dropna()
    regression = linregress(both["long_only"], both["strat13"])
    aggregate_row = {key: float(value) for key, value in aggregate_stats.items()}
    precost_row = {key: float(value) for key, value in precost_stats.items()}
    windows = {}
    for label, start in (
        ("from_2010", "2010-01-01"),
        ("from_2015", "2015-01-01"),
    ):
        window = aggregate[aggregate.index >= start]
        window_stats = calculate_stats(window)
        windows[label] = {
            "sharpe_ratio": float(window_stats["sharpe_ratio"]),
            "ann_mean": float(window_stats["ann_mean"]),
            "ann_std": float(window_stats["ann_std"]),
            "max_drawdown": float(window_stats["max_drawdown"]),
            "rows": int(window.shape[0]),
        }

    summary = dict(
        strategy="Strategy thirteen, jumbo portfolio, grouped handcrafted weights",
        method="Strategy 4 grouped weights with volatility instruments fixed at 5.4%, then an equal mix of 60-day carry and EWMAC(16, 64), EWMAC(32, 128), and EWMAC(64, 256). EWMAC forecasts are scaled by the volatility regime 2 - 1.5 times the expanding quantile of vol over its ten-year average. Carry is not. FDM 1.23 and a 10% no-trade buffer. Costs included, rolls excluded.",
        enough_data_for_full_appendix_c=False,
        appendix_c_instruments=102,
        instruments_run=len(per_instrument),
        skipped=skipped,
        parameters=dict(
            capital=base.CAPITAL,
            risk_target_tau=base.RISK_TARGET,
            idm_raw=raw_idm,
            idm_used=idm,
            idm_cap=base.IDM_CAP,
            volatility_weight=base.VOLATILITY_WEIGHT,
            rules=RULE_SPEC,
            vol_regime_on_ewmac=True,
            vol_regime_on_carry=False,
            forecast_diversification_multiplier=FORECAST_DIVERSIFICATION_MULTIPLIER,
            buffer=0.10,
            sample_start=str(sample_start.date()),
            sample_end=str(sample_end.date()),
            costs="instrument config cash cost, deflated with volatility; no roll costs",
        ),
        aggregate_with_costs=aggregate_row,
        aggregate_precost=precost_row,
        long_only_with_costs={key: float(value) for key, value in long_only_stats.items()},
        regression_vs_long_only=dict(
            beta=float(regression.slope),
            annual_alpha=float(regression.intercept * BUSINESS_DAYS_IN_YEAR),
        ),
        aggregate_windows=windows,
    )
    with open(os.path.join(OUT_DIR, "jumbo_grouped_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    pd.DataFrame(per_instrument).sort_values("weight", ascending=False).to_csv(
        os.path.join(OUT_DIR, "jumbo_grouped_instrument_stats.csv"), index=False
    )
    aggregate.rename("aggregate_perc_return").to_csv(
        os.path.join(OUT_DIR, "jumbo_grouped_aggregate_returns.csv")
    )

    lines = [
        "Strategy 13 jumbo portfolio, grouped handcrafted weights",
        "========================================================",
        "Sample: 2000-01-01 through 2021-12-31.",
        "Volatility instruments weight 5.4%. The other asset classes share the rest equally.",
        "Equal mix of 60-day carry and EWMAC(16, 64), EWMAC(32, 128), and EWMAC(64, 256). EWMAC is scaled by the volatility regime. Carry is not. FDM %.2f, cap +/-20, times the strategy 4 position divided by 10, then a 10%% no-trade buffer. Costs included, rolls excluded."
        % FORECAST_DIVERSIFICATION_MULTIPLIER,
        "Enough for the full 102-market Appendix C book test: no.",
        "Ran %d instruments. Skipped %d." % (len(per_instrument), len(skipped)),
        "Capital %s, risk target %.0f%%, volatility weight %.1f%%, IDM %.3f (raw %.3f, cap %.1f)."
        % (
            f"{base.CAPITAL:,.0f}",
            base.RISK_TARGET * 100,
            base.VOLATILITY_WEIGHT * 100,
            idm,
            raw_idm,
            base.IDM_CAP,
        ),
        "",
        "With costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
        % (
            aggregate_row["sharpe_ratio"],
            aggregate_row["ann_mean"],
            aggregate_row["ann_std"],
            aggregate_row["max_drawdown"],
        ),
        "Before costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
        % (
            precost_row["sharpe_ratio"],
            precost_row["ann_mean"],
            precost_row["ann_std"],
            precost_row["max_drawdown"],
        ),
        "Long-only with costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
        % (
            float(long_only_stats["sharpe_ratio"]),
            float(long_only_stats["ann_mean"]),
            float(long_only_stats["ann_std"]),
            float(long_only_stats["max_drawdown"]),
        ),
        "Regression versus long-only: beta=%.4f, annual alpha=%.2f%%."
        % (regression.slope, 100 * regression.intercept * BUSINESS_DAYS_IN_YEAR),
        "Return rows: %d, %s -> %s"
        % (int(aggregate.shape[0]), str(aggregate.index.min().date()), str(aggregate.index.max().date())),
        "From 2010 Sharpe=%.4f. From 2015 Sharpe=%.4f."
        % (windows["from_2010"]["sharpe_ratio"], windows["from_2015"]["sharpe_ratio"]),
        "",
        "Skipped:",
    ]
    for row in skipped:
        lines.append("  %s %s: %s" % (row["market_code"], row["name"], row["reason"]))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "jumbo_grouped_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
