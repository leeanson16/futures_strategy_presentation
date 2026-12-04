"""
Four trend rules and both carry rules on the jumbo portfolio.

Each family is combined on its own, capped at ±20, and then the six family
forecasts are equally weighted. The families are EWMAC, breakout,
acceleration, and cross-sectional momentum, plus carry and cross-sectional
carry. A diversification multiplier from the correlation of the six
forecasts is applied, and the result is capped at ±20. The position is that
forecast times the strategy 4 size, divided by 10, then a 10% no-trade
buffer. Volatility instruments take 5.4% of instrument weight. Costs use the
jumbo instrument config and exclude rolls. Reported returns run from
2000-01-01 through 2021-12-31. Capital is $50,000,000 and the risk target
is 20%.
"""

import importlib.util
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/private/strategy4")
sys.path.insert(0, "/workspace/private/strategy9")
sys.path.insert(0, "/workspace/private/strategy19")
sys.path.insert(0, "/workspace/private/strategy20")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chapter1 import BUSINESS_DAYS_IN_YEAR, calculate_stats
from chapter3 import calculate_perc_returns, calculate_position_series_given_variable_risk
from chapter4_static_instrument_selection import div_multiplier_from_np
from chapter5 import calculate_perc_returns_with_costs
from chapter8 import apply_buffer_single_period
from chapter9 import calculate_combined_ewmac_forecast
from chapter10 import calculate_combined_carry_forecast
from chapter17 import calculate_normalised_price
from chapter18 import get_normalised_price_for_asset_class
from chapter19 import relative_price_for_instrument
from chapter21 import calculate_forecast_for_breakout
from chapter23 import calculate_forecast_for_accel
from scipy.stats import linregress
import chapter5
import run_jumbo_grouped_handcraft as grouped
import run_jumbo_handcraft as base


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


strategy9 = _load("strategy9_runner", "/workspace/private/strategy9/run_jumbo_grouped.py")
strategy19 = _load("strategy19_runner", "/workspace/private/strategy19/run_jumbo_grouped.py")
strategy20 = _load("strategy20_runner", "/workspace/private/strategy20/run_jumbo_grouped.py")


def _deflated_costs(stddev_series, cost_per_contract):
    # The last point is a position in the series, not a date label.
    stdev_daily_price = stddev_series.daily_risk_price_terms()
    final_stdev = stdev_daily_price.iloc[-1]
    cost_deflator = stdev_daily_price / final_stdev
    return cost_per_contract * cost_deflator


chapter5.calculate_deflated_costs = _deflated_costs

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CARRY_SPANS = [5, 20, 60, 120]
BREAKOUTS = [(10, 0.60), (20, 0.67), (40, 0.70), (80, 0.73), (160, 0.74), (320, 0.74)]
BREAKOUT_FDM = 1.33
ACCELS = [(8, 1.87), (16, 1.91), (32, 1.98), (64, 2.05)]
ACCEL_FDM = 1.55
FAMILY_NAMES = [
    "ewmac",
    "breakout",
    "acceleration",
    "cross_sectional_momentum",
    "carry",
    "cross_sectional_carry",
]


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


def combine_family(parts, multiplier):
    average = pd.concat(parts, axis=1).mean(axis=1)
    return (average * multiplier).clip(-20, 20)


def ewmac_forecasts(prepared):
    forecasts = {}
    for item in prepared:
        price = item["frame"]["underlying"].dropna()
        price = price[price.index <= base.SAMPLE_END]
        final_price = float(price.iloc[-1])
        vol = item["risk"].dropna()
        vol = vol[vol.index <= base.SAMPLE_END]
        annual_risk = final_price * item["multiplier"] * float(vol.iloc[-1])
        cost = cash_cost_per_contract(
            item["costs"].per_block_cost,
            item["costs"].percentage_cost,
            item["costs"].per_trade_cost,
            final_price,
            item["multiplier"],
        )
        sr_cost = cost / annual_risk if annual_risk > 0 else np.nan
        spans, _max_turnover = strategy9.affordable_spans(sr_cost, strategy9.infer_rolls_per_year(item["carry"]))
        if spans:
            forecasts[item["stub"]] = calculate_combined_ewmac_forecast(
                adjusted_price=item["frame"]["adjusted"],
                stdev_ann_perc=item["risk"],
                fast_spans=spans,
            )
        else:
            forecasts[item["stub"]] = pd.Series(0.0, index=item["frame"]["adjusted"].index)
    return forecasts


def breakout_forecasts(prepared):
    forecasts = {}
    for item in prepared:
        parts = [
            calculate_forecast_for_breakout(
                adjusted_price=item["frame"]["adjusted"],
                horizon=horizon,
                scalar=scalar,
            ).clip(-20, 20)
            for horizon, scalar in BREAKOUTS
        ]
        forecasts[item["stub"]] = combine_family(parts, BREAKOUT_FDM)
    return forecasts


def acceleration_forecasts(prepared):
    forecasts = {}
    for item in prepared:
        parts = [
            calculate_forecast_for_accel(
                adjusted_price=item["frame"]["adjusted"],
                stdev_ann_perc=item["risk"],
                scalar=scalar,
                fast_span=span,
            )
            for span, scalar in ACCELS
        ]
        forecasts[item["stub"]] = combine_family(parts, ACCEL_FDM)
    return forecasts


def cross_sectional_momentum_forecasts(prepared):
    normalised_prices = {}
    groupings = {}
    for item in prepared:
        normalised_prices[item["stub"]] = calculate_normalised_price(
            adjusted_price=item["frame"]["adjusted"],
            instrument_risk=item["risk"],
        )
        groupings.setdefault(item["group"], []).append(item["stub"])
    rules = {}
    for group, names in groupings.items():
        asset_class_price = get_normalised_price_for_asset_class(
            asset_class=group,
            normalised_price_dict=normalised_prices,
            asset_class_groupings=groupings,
        )
        asset_class_prices = {stub: asset_class_price for stub in names}
        for stub in names:
            relative_price = relative_price_for_instrument(
                instrument_code=stub,
                normalised_price_dict=normalised_prices,
                asset_class_price_dict=asset_class_prices,
            )
            rules[stub] = {
                horizon: strategy19.average_outperformance(relative_price, horizon, smooth)
                for horizon, smooth in strategy19.HORIZONS
            }
    scalars = strategy19.forecast_scalars(rules)
    forecasts = {}
    for stub, rule in rules.items():
        index = rule[strategy19.HORIZONS[0][0]].index
        forecasts[stub] = strategy19.forecast_for_instrument(
            rule, scalars, pd.Series(10.0, index=index)
        )
    return forecasts


def family_forecasts(prepared):
    families = {
        "ewmac": ewmac_forecasts(prepared),
        "breakout": breakout_forecasts(prepared),
        "acceleration": acceleration_forecasts(prepared),
        "cross_sectional_momentum": cross_sectional_momentum_forecasts(prepared),
        "carry": {
            item["stub"]: calculate_combined_carry_forecast(
                stdev_ann_perc=item["risk"],
                carry_price=item["carry"],
                carry_spans=CARRY_SPANS,
            )
            for item in prepared
        },
        "cross_sectional_carry": strategy20.relative_carry_forecasts(prepared),
    }
    by_instrument = {}
    for item in prepared:
        name = item["stub"]
        index = item["frame"]["adjusted"].index
        columns = {
            family: families[family][name].reindex(index).ffill()
            for family in FAMILY_NAMES
        }
        by_instrument[name] = pd.DataFrame(columns, index=index)
    return by_instrument


def diversification_multiplier(by_instrument):
    # 1 / sqrt(w' C w) from the average correlation of the six family forecasts.
    matrices = []
    for frame in by_instrument.values():
        usable = frame.dropna()
        if len(usable) < 250:
            continue
        matrices.append(usable.corr().reindex(index=FAMILY_NAMES, columns=FAMILY_NAMES))
    correlation = sum(matrices) / len(matrices)
    weights = np.ones(len(FAMILY_NAMES)) / len(FAMILY_NAMES)
    variance = float(weights @ correlation.to_numpy() @ weights)
    multiplier = min(1.0 / np.sqrt(variance), 2.0)
    return correlation, multiplier


def blended_forecast(frame, multiplier):
    return (frame.mean(axis=1) * multiplier).clip(-20, 20)


def position_from_forecast(forecast, average_position):
    aligned = forecast.reindex(average_position.index).ffill()
    return aligned * average_position / 10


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
    by_instrument = family_forecasts(prepared)
    forecast_correlation, forecast_multiplier = diversification_multiplier(by_instrument)
    forecasts = {
        name: blended_forecast(frame, forecast_multiplier)
        for name, frame in by_instrument.items()
    }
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
        optimal = position_from_forecast(forecasts[name], average_position)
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
    both = pd.concat([long_only_aggregate.rename("long_only"), aggregate.rename("strat10")], axis=1).dropna()
    regression = linregress(both["long_only"], both["strat10"])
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
        strategy="Four trend rules and both carry rules, jumbo portfolio, grouped handcrafted weights",
        method="Strategy 4 grouped weights with volatility instruments fixed at 5.4%. Equal mix of EWMAC, breakout, acceleration, and cross-sectional momentum, plus carry and cross-sectional carry. Each family is capped at +/-20, then the six are combined with a correlation-based diversification multiplier and capped at +/-20. 10% buffer. Costs included, rolls excluded.",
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
            families=FAMILY_NAMES,
            carry_spans=CARRY_SPANS,
            breakouts=[{"horizon": horizon, "scalar": scalar} for horizon, scalar in BREAKOUTS],
            breakout_fdm=BREAKOUT_FDM,
            accelerations=[{"fast_span": span, "scalar": scalar} for span, scalar in ACCELS],
            acceleration_fdm=ACCEL_FDM,
            forecast_correlation={
                row: {col: float(forecast_correlation.loc[row, col]) for col in FAMILY_NAMES}
                for row in FAMILY_NAMES
            },
            forecast_diversification_multiplier=float(forecast_multiplier),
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
        "Four trend rules and both carry rules, jumbo portfolio",
        "=====================================================",
        "Sample: 2000-01-01 through 2021-12-31.",
        "Volatility instruments weight 5.4%. The other asset classes share the rest equally.",
        "Equal mix of EWMAC, breakout, acceleration, and cross-sectional momentum, plus carry and cross-sectional carry. Diversification multiplier %.3f. Cap +/-20, times the strategy 4 position divided by 10, then a 10%% no-trade buffer. Costs included, rolls excluded."
        % forecast_multiplier,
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
