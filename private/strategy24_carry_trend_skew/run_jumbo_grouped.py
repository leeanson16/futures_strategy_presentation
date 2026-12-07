"""
Carry, trend, and skew on the jumbo portfolio.

Carry and skew are convergent, so they share the 40% convergent allocation,
20% each. EWMAC trend is divergent and gets the other 60%. Inside a family
the weight is split equally across the variations that stay inside the 0.15
cost budget. Each variation is capped at ±20. The weighted mix is multiplied
by the forecast diversification multiplier for that number of rules, then
capped at ±20. The position is that forecast times the strategy 4 size,
divided by 10, then a 10% no-trade buffer. Volatility instruments take 5.4%
of instrument weight. Costs use the jumbo instrument config and exclude rolls.
Reported returns run from 2000-01-01 through 2021-12-31. Capital is
$50,000,000 and the risk target is 20%.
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
from chapter11 import calculate_forecast, get_fdm
from chapter24 import calculate_forecast_for_skew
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
# Book turnovers. Skew turnovers are the average forecast turnover on this portfolio.
EWMAC_TURNOVER = [(2, 98.5), (4, 50.2), (8, 25.4), (16, 13.2), (32, 7.6), (64, 5.2)]
CARRY_TURNOVER = [(5, 5.75), (20, 3.12), (60, 1.82), (120, 1.22)]
SKEWS = [(60, 33.3), (120, 37.2), (240, 39.2)]
COST_BUDGET = 0.15
DIVERGENT_WEIGHT = 0.60
CONVERGENT_WEIGHT = 0.40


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


def infer_rolls_per_year(carry):
    # Median number of times the priced contract month changes in a year.
    if carry is None or "PRICE_CONTRACT" not in carry.columns:
        return 4
    contract = pd.to_numeric(carry["PRICE_CONTRACT"], errors="coerce").dropna()
    if contract.empty:
        return 4
    month_id = contract.astype("int64") // 100
    changed = month_id.ne(month_id.shift())
    changed.iloc[0] = False
    counts = changed.groupby(changed.index.year).sum()
    if counts.empty:
        return 4
    rolls = int(round(float(counts.median())))
    if rolls < 1:
        return 1
    if rolls > 12:
        return 12
    return rolls


def turnover_limit(sr_cost, rolls_per_year):
    if sr_cost is None or not np.isfinite(sr_cost) or sr_cost <= 0:
        return None
    return (COST_BUDGET - sr_cost * rolls_per_year) / sr_cost


def affordable(rules, limit):
    # rules are (label, turnover). A missing limit means the market is cheap enough for all of them.
    if limit is None:
        return list(rules)
    return [rule for rule in rules if rule[1] < limit]


def forecast_turnover(forecast):
    change = forecast.diff().abs().dropna()
    if len(change) < 250:
        return np.nan
    return float(change.mean() * BUSINESS_DAYS_IN_YEAR / 10.0)


def skew_rule(adjusted_price, risk, horizon, scalar):
    forecast = calculate_forecast_for_skew(
        adjusted_price=adjusted_price,
        instrument_risk=risk,
        scalar=scalar,
        horizon=horizon,
    )
    return forecast.replace([np.inf, -np.inf], np.nan).clip(-20, 20)


def combined_forecast(item, skew_turnover):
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
    limit = turnover_limit(sr_cost, item["rolls_per_year"])
    ewmac = affordable(EWMAC_TURNOVER, limit)
    carry = affordable(CARRY_TURNOVER, limit)
    skew = affordable(
        [(horizon, skew_turnover[horizon]) for horizon, _scalar in SKEWS],
        limit,
    )
    convergent = []
    if carry:
        convergent.append(("carry", carry))
    if skew:
        convergent.append(("skew", skew))
    divergent = []
    if ewmac:
        divergent.append(("ewmac", ewmac))
    selected = []
    if convergent and divergent:
        convergent_share = CONVERGENT_WEIGHT / len(convergent)
        divergent_share = DIVERGENT_WEIGHT / len(divergent)
    elif convergent:
        convergent_share = 1.0 / len(convergent)
        divergent_share = 0.0
    else:
        convergent_share = 0.0
        divergent_share = 1.0 / len(divergent) if divergent else 0.0
    for name, rules in convergent:
        selected.append((name, convergent_share, rules))
    for name, rules in divergent:
        selected.append((name, divergent_share, rules))
    weighted = []
    labels = {}
    for name, share, rules in selected:
        each = share / len(rules)
        labels[name] = [rule[0] for rule in rules]
        for label, _turnover in rules:
            if name == "ewmac":
                forecast = calculate_forecast(
                    stdev_ann_perc=item["risk"],
                    carry_price=item["carry"],
                    adjusted_price=item["frame"]["adjusted"],
                    rule=dict(function="ewmac", fast_span=label),
                )
            elif name == "carry":
                forecast = calculate_forecast(
                    stdev_ann_perc=item["risk"],
                    carry_price=item["carry"],
                    adjusted_price=item["frame"]["adjusted"],
                    rule=dict(function="carry", span=label),
                )
            else:
                scalar = dict(SKEWS)[label]
                forecast = skew_rule(item["frame"]["adjusted"], item["risk"], label, scalar)
            weighted.append(forecast * each)
    detail = dict(
        sr_cost=None if not np.isfinite(sr_cost) else float(sr_cost),
        max_turnover=None if limit is None else float(limit),
        ewmac=",".join(str(label) for label in labels.get("ewmac", [])),
        skew=",".join(str(label) for label in labels.get("skew", [])),
        carry_rules=",".join(str(label) for label in labels.get("carry", [])),
        rule_count=len(weighted),
        forecast_diversification_multiplier=None,
        cost_per_contract=cost,
    )
    if not weighted:
        empty = pd.Series(0.0, index=item["frame"]["adjusted"].index)
        return empty, detail
    raw = pd.concat(weighted, axis=1, sort=True).sum(axis=1, min_count=1)
    multiplier = get_fdm(len(weighted))
    detail["forecast_diversification_multiplier"] = multiplier
    return (raw * multiplier).clip(-20, 20), detail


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
                rolls_per_year=infer_rolls_per_year(carry),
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
    skew_turns = {horizon: [] for horizon, _scalar in SKEWS}
    for item in prepared:
        for horizon, scalar in SKEWS:
            turn = forecast_turnover(
                skew_rule(item["frame"]["adjusted"], item["risk"], horizon, scalar)
            )
            if np.isfinite(turn):
                skew_turns[horizon].append(turn)
    skew_turnover = {
        horizon: float(np.mean(values)) for horizon, values in skew_turns.items() if values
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
        forecast, detail = combined_forecast(item, skew_turnover)
        item.update(detail)
        optimal = forecast.reindex(average_position.index).ffill() * average_position / 10
        position = buffer_position(optimal, average_position)
        cost_scalar = item["cost_per_contract"]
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
                sr_cost=item["sr_cost"],
                rolls_per_year=item["rolls_per_year"],
                max_turnover=item["max_turnover"],
                ewmac=item["ewmac"],
                skew=item["skew"],
                carry=item["carry_rules"],
                rule_count=item["rule_count"],
                forecast_diversification_multiplier=item["forecast_diversification_multiplier"],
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
    both = pd.concat([long_only_aggregate.rename("long_only"), aggregate.rename("mix")], axis=1).dropna()
    regression = linregress(both["long_only"], both["mix"])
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
        strategy="Carry, trend and skew, jumbo portfolio, grouped handcrafted weights",
        method="Strategy 4 grouped weights with volatility instruments fixed at 5.4%. Carry and skew share the 40% convergent weight, 20% each. EWMAC gets the 60% divergent weight. A family that is too expensive is dropped before the rest is scaled back to 100%. Inside a family the weight is equal across variations under the 0.15 cost budget. Each variation is capped at +/-20, then the general FDM for the rule count is applied and the mix is capped at +/-20. 10% buffer. Costs included, rolls excluded.",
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
            divergent_weight=DIVERGENT_WEIGHT,
            convergent_weight=CONVERGENT_WEIGHT,
            ewmac_turnover=EWMAC_TURNOVER,
            carry_turnover=CARRY_TURNOVER,
            skew_turnover={str(horizon): turnover for horizon, turnover in skew_turnover.items()},
            skews=[{"horizon": horizon, "scalar": scalar} for horizon, scalar in SKEWS],
            cost_budget=COST_BUDGET,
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
        "Carry, trend and skew, jumbo portfolio",
        "=======================================",
        "Sample: 2000-01-01 through 2021-12-31.",
        "Volatility instruments weight 5.4%. The other asset classes share the rest equally.",
        "Carry 20% and skew 20%. EWMAC gets 60%. Variations inside a family are equal weight if their turnover is inside the 0.15 cost budget. Cap +/-20, general FDM by rule count, then a 10% no-trade buffer. Costs included, rolls excluded.",
        "Skew forecast turnover: %s."
        % ", ".join("%d=%.2f" % (horizon, turn) for horizon, turn in sorted(skew_turnover.items())),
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
