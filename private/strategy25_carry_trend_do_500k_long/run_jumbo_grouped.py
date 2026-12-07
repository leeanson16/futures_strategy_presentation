"""
Dynamic optimisation of the diversified carry-and-trend book.

The unrounded book keeps a weight in every live instrument from the jumbo set.
Trend gets 60% of the forecast and carry gets 40%. Inside trend the weight is
split equally across EWMAC 16, 32, and 64. Inside carry it is split equally
across spans 5, 20, 60, and 120. The mix is multiplied by 1.29 and capped at
±20, then times the strategy 4 size divided by 10. Each day a greedy search
adds one contract at a time, in the sign of that unrounded position, to
minimise tracking error plus 50 times the cost of the trade. If the tracking
error of the position already held is inside 1%, the trade is scaled back.
Volatility instruments take 5.4% of instrument weight. Costs use the jumbo
instrument config and exclude rolls. Reported returns use every price through
2021-12-31, including the years before 2000. Capital is $500,000 and the risk
target is 20%.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/private/strategy4")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chapter1 import BUSINESS_DAYS_IN_YEAR, calculate_stats
from chapter3 import calculate_perc_returns, calculate_position_series_given_variable_risk
from chapter4_static_instrument_selection import div_multiplier_from_np
from chapter5 import calculate_perc_returns_with_costs
from chapter11 import calculate_forecast, get_fdm
from correlation_estimate import get_weekly_df_of_percentage_returns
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
CAPITAL = 500_000
CARRY_SPANS = [5, 20, 60, 120]
EWMAC_SPANS = [16, 32, 64]
TREND_WEIGHT = 0.60
CARRY_WEIGHT = 0.40
FORECAST_DIVERSIFICATION_MULTIPLIER = get_fdm(len(CARRY_SPANS) + len(EWMAC_SPANS))
SHADOW_COST = 50.0
TRACKING_ERROR_BUFFER = 0.01


def weighted_forecast(adjusted_price, stdev_ann_perc, carry_price):
    # 60% trend, 40% carry. A rule that is not ready yet drops out and the rest is scaled back to 100%.
    parts = []
    weights = []
    for span in CARRY_SPANS:
        parts.append(
            calculate_forecast(
                adjusted_price=adjusted_price,
                stdev_ann_perc=stdev_ann_perc,
                carry_price=carry_price,
                rule=dict(function="carry", span=span),
            )
        )
        weights.append(CARRY_WEIGHT / len(CARRY_SPANS))
    for span in EWMAC_SPANS:
        parts.append(
            calculate_forecast(
                adjusted_price=adjusted_price,
                stdev_ann_perc=stdev_ann_perc,
                carry_price=carry_price,
                rule=dict(function="ewmac", fast_span=span),
            )
        )
        weights.append(TREND_WEIGHT / len(EWMAC_SPANS))
    frame = pd.concat(parts, axis=1)
    weight_row = np.array(weights, dtype=float)
    available = frame.notna().to_numpy()
    numerator = frame.mul(weight_row, axis=1).sum(axis=1, min_count=1)
    denominator = pd.Series(available @ weight_row, index=frame.index).replace(0.0, np.nan)
    mixed = numerator / denominator
    return (mixed * FORECAST_DIVERSIFICATION_MULTIPLIER).clip(-20, 20)


def cash_cost_per_contract(per_block, percentage, per_trade, price, multiplier):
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


def greedy_weights(optimal, previous, per_contract, cost, covariance):
    # Copies, because the search writes into its working arrays.
    return _greedy_weights(
        np.array(optimal, dtype=np.float64, copy=True),
        np.array(previous, dtype=np.float64, copy=True),
        np.array(per_contract, dtype=np.float64, copy=True),
        np.array(cost, dtype=np.float64, copy=True),
        np.array(covariance, dtype=np.float64, copy=True),
    )


@njit
def _greedy_weights(optimal, previous, per_contract, cost, covariance):
    # One contract at a time, starting from flat, in the sign of the unrounded weight.
    n = optimal.shape[0]
    direction = np.sign(optimal)
    delta = direction * per_contract
    active = np.empty(n, dtype=np.bool_)
    for i in range(n):
        active[i] = (
            np.isfinite(delta[i])
            and delta[i] != 0.0
            and np.isfinite(optimal[i])
            and np.isfinite(cost[i])
        )
    weights = np.zeros(n)
    any_active = False
    for i in range(n):
        if active[i]:
            any_active = True
        else:
            optimal[i] = 0.0
            delta[i] = 0.0
        if not np.isfinite(previous[i]):
            previous[i] = 0.0
        if not np.isfinite(cost[i]):
            cost[i] = 0.0
    if not any_active:
        return weights
    for i in range(n):
        for j in range(n):
            if not np.isfinite(covariance[i, j]):
                covariance[i, j] = 0.0
    gap = weights - optimal
    covariance_gap = covariance @ gap
    quad = 0.0
    for i in range(n):
        quad += gap[i] * covariance_gap[i]
    trades = weights - previous
    cost_total = 0.0
    for i in range(n):
        cost_total += abs(trades[i]) * cost[i]
    best = np.sqrt(max(quad, 0.0)) + SHADOW_COST * cost_total
    diagonal = np.empty(n)
    for i in range(n):
        diagonal[i] = covariance[i, i]
    max_steps = 1
    for i in range(n):
        if active[i] and per_contract[i] != 0.0:
            max_steps += int(np.ceil(abs(optimal[i] / per_contract[i])))
    for _ in range(max_steps):
        best_objective = np.inf
        chosen = -1
        chosen_quad = 0.0
        chosen_cost = 0.0
        for i in range(n):
            if not active[i]:
                continue
            new_quad = (
                quad
                + 2.0 * delta[i] * covariance_gap[i]
                + delta[i] * delta[i] * diagonal[i]
            )
            new_te = np.sqrt(new_quad) if new_quad > 0.0 else 0.0
            new_trade = trades[i] + delta[i]
            new_cost = cost_total - abs(trades[i]) * cost[i] + abs(new_trade) * cost[i]
            objective = new_te + SHADOW_COST * new_cost
            if objective < best_objective:
                best_objective = objective
                chosen = i
                chosen_quad = new_quad
                chosen_cost = new_cost
        if chosen < 0 or not np.isfinite(best_objective) or best_objective >= best - 1e-15:
            break
        step = delta[chosen]
        weights[chosen] += step
        gap[chosen] += step
        for j in range(n):
            covariance_gap[j] += step * covariance[j, chosen]
        quad = chosen_quad
        trades[chosen] += step
        cost_total = chosen_cost
        best = best_objective
    return weights


def buffer_weights(optimised, previous, per_contract, covariance):
    gap = previous - optimised
    variance = float(gap @ covariance @ gap)
    if variance <= 0:
        return previous.copy()
    tracking_error = variance ** 0.5
    excess = tracking_error - TRACKING_ERROR_BUFFER
    factor = max(excess / tracking_error, 0.0)
    if factor <= 0:
        return previous.copy()
    trade = factor * (optimised - previous)
    contracts = np.round(trade / per_contract)
    contracts = np.where(np.isfinite(contracts), contracts, 0.0)
    return previous + contracts * per_contract


def shrunk_correlation(raw):
    # Half the estimated correlation, diagonal left at one. Same shrink as the chapter.
    values = np.array(raw, dtype=float, copy=True)
    shrunk = 0.5 * values
    np.fill_diagonal(shrunk, 1.0)
    return shrunk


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
            capital=CAPITAL,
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
            capital_required=CAPITAL,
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

    sample_start = pd.Timestamp("1970-01-01")
    sample_end = base.SAMPLE_END
    calendar = pd.DatetimeIndex([])
    unrounded = {}
    average_positions = {}
    cost_scalars = {}
    for item in prepared:
        name = item["stub"]
        average_position = calculate_position_series_given_variable_risk(
            capital=CAPITAL * idm * weights[name],
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        forecast = weighted_forecast(
            adjusted_price=item["frame"]["adjusted"],
            stdev_ann_perc=item["risk"],
            carry_price=item["carry"],
        )
        optimal = forecast.reindex(average_position.index).ffill() * average_position / 10
        optimal = optimal[(optimal.index >= sample_start) & (optimal.index <= sample_end)]
        unrounded[name] = optimal
        average_positions[name] = average_position
        final_price = float(item["frame"]["underlying"].dropna().iloc[-1])
        cost_scalars[name] = cash_cost_per_contract(
            item["costs"].per_block_cost,
            item["costs"].percentage_cost,
            item["costs"].per_trade_cost,
            final_price,
            item["multiplier"],
        )
        calendar = calendar.union(optimal.index)

    calendar = calendar.sort_values()
    count = len(ordered)
    dates = len(calendar)
    optimal_contracts = np.full((dates, count), np.nan)
    prices = np.full((dates, count), np.nan)
    fx_rates = np.full((dates, count), np.nan)
    annual_vol = np.full((dates, count), np.nan)
    cost_base = np.full((dates, count), np.nan)
    multipliers = np.array([item["multiplier"] for item in prepared], dtype=float)
    adjusted_prices = {}
    current_prices = {}
    std_dev = {}
    for column, item in enumerate(prepared):
        name = item["stub"]
        optimal_contracts[:, column] = unrounded[name].reindex(calendar).to_numpy()
        underlying = item["frame"]["underlying"].reindex(calendar)
        prices[:, column] = underlying.to_numpy()
        fx_rates[:, column] = item["fx"].reindex(calendar, method="ffill").to_numpy()
        annual_vol[:, column] = pd.Series(item["risk"]).reindex(calendar, method="ffill").to_numpy()
        local_cost = _deflated_costs(item["risk"], cost_scalars[name])
        cost_base[:, column] = (
            local_cost.reindex(calendar, method="ffill") * item["fx"].reindex(calendar, method="ffill")
        ).to_numpy()
        adjusted_prices[name] = item["frame"]["adjusted"]
        current_prices[name] = item["frame"]["underlying"]
        std_dev[name] = item["risk"]

    weekly = get_weekly_df_of_percentage_returns(
        adjusted_prices_dict=adjusted_prices,
        current_prices_dict=current_prices,
    )
    weekly = weekly.reindex(columns=ordered)
    exponential = weekly.ewm(span=25, min_periods=3, ignore_na=True).corr(pairwise=True)
    week_dates = []
    week_corr = []
    for stamp, block in exponential.groupby(level=0):
        matrix = block.droplevel(0).reindex(index=ordered, columns=ordered)
        week_dates.append(pd.Timestamp(stamp))
        week_corr.append(shrunk_correlation(matrix.to_numpy()))
    week_dates = pd.DatetimeIndex(week_dates)
    week_corr = np.stack(week_corr)

    positions = np.zeros((dates, count))
    alive = np.zeros(dates)
    held = np.zeros(count)
    for row, stamp in enumerate(calendar):
        week_index = int(week_dates.searchsorted(stamp, side="left")) - 1
        if week_index < 0:
            positions[row] = held
            continue
        vol = annual_vol[row]
        correlation = week_corr[week_index]
        covariance = correlation * vol[:, None] * vol[None, :]
        per_contract = prices[row] * multipliers * fx_rates[row] / CAPITAL
        usable = (
            np.isfinite(optimal_contracts[row])
            & np.isfinite(per_contract)
            & (per_contract > 0)
            & np.isfinite(vol)
            & (vol > 0)
            & np.isfinite(cost_base[row])
        )
        if np.any(usable):
            index = np.flatnonzero(usable)
            block = correlation[np.ix_(index, index)]
            complete = np.isfinite(block).all(axis=1)
            usable[index[~complete]] = False
        alive[row] = float(np.sum(usable))
        if not np.any(usable):
            held = np.zeros(count)
            positions[row] = held
            continue
        index = np.flatnonzero(usable)
        optimal_weight = optimal_contracts[row, index] * per_contract[index]
        previous_weight = held[index] * per_contract[index]
        cost_weight = (cost_base[row, index] / CAPITAL) / per_contract[index]
        chosen = greedy_weights(
            optimal_weight,
            previous_weight,
            per_contract[index],
            cost_weight,
            covariance[np.ix_(index, index)],
        )
        buffered = buffer_weights(
            chosen,
            previous_weight,
            per_contract[index],
            covariance[np.ix_(index, index)],
        )
        contracts = np.zeros(count)
        contracts[index] = buffered / per_contract[index]
        contracts = np.where(np.isfinite(contracts), np.round(contracts), 0.0)
        held = contracts
        positions[row] = held
        if row % 500 == 0:
            print("optimised %d of %d days" % (row, dates), flush=True)

    position_frame = pd.DataFrame(positions, index=calendar, columns=ordered)
    perc_returns = {}
    precost_returns = {}
    long_only_returns = {}
    unrounded_returns = {}
    per_instrument = []
    for column, item in enumerate(prepared):
        name = item["stub"]
        position = position_frame[name]
        average_position = average_positions[name]
        cost_scalar = cost_scalars[name]
        perc = calculate_perc_returns_with_costs(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            fx_series=item["fx"],
            stdev_series=item["risk"],
            multiplier=item["multiplier"],
            capital_required=CAPITAL,
            cost_per_contract=cost_scalar,
        )
        precost = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=CAPITAL,
        )
        fractional = pd.Series(optimal_contracts[:, column], index=calendar, name=name)
        fractional_return = calculate_perc_returns_with_costs(
            position_contracts_held=fractional,
            adjusted_price=item["frame"]["adjusted"],
            fx_series=item["fx"],
            stdev_series=item["risk"],
            multiplier=item["multiplier"],
            capital_required=CAPITAL,
            cost_per_contract=cost_scalar,
        )
        perc = perc[(perc.index >= sample_start) & (perc.index <= sample_end)]
        precost = precost[(precost.index >= sample_start) & (precost.index <= sample_end)]
        fractional_return = fractional_return[
            (fractional_return.index >= sample_start) & (fractional_return.index <= sample_end)
        ]
        position = position[(position.index >= sample_start) & (position.index <= sample_end)]
        long_only = calculate_perc_returns_with_costs(
            position_contracts_held=average_position,
            adjusted_price=item["frame"]["adjusted"],
            fx_series=item["fx"],
            stdev_series=item["risk"],
            multiplier=item["multiplier"],
            capital_required=CAPITAL,
            cost_per_contract=cost_scalar,
        )
        long_only = long_only[(long_only.index >= sample_start) & (long_only.index <= sample_end)]
        perc_returns[name] = perc
        precost_returns[name] = precost
        long_only_returns[name] = long_only
        unrounded_returns[name] = fractional_return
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
    unrounded_aggregate = pd.DataFrame(unrounded_returns).sort_index().sum(axis=1, min_count=1).dropna()
    aggregate_stats = calculate_stats(aggregate)
    precost_stats = calculate_stats(precost_aggregate)
    long_only_stats = calculate_stats(long_only_aggregate)
    unrounded_stats = calculate_stats(unrounded_aggregate)
    both = pd.concat(
        [long_only_aggregate.rename("long_only"), aggregate.rename("strat25")], axis=1
    ).dropna()
    regression = linregress(both["long_only"], both["strat25"])
    aggregate_row = {key: float(value) for key, value in aggregate_stats.items()}
    precost_row = {key: float(value) for key, value in precost_stats.items()}
    unrounded_row = {key: float(value) for key, value in unrounded_stats.items()}
    sample_rows = (calendar >= sample_start) & (calendar <= sample_end)
    held_count = (np.abs(positions) > 0).sum(axis=1)
    breadth = dict(
        average_instruments_held=float(held_count[sample_rows].mean()),
        maximum_instruments_held=int(held_count[sample_rows].max()),
        average_instruments_with_data=float(alive[sample_rows].mean()),
    )
    windows = {}
    for label, start in (
        ("from_2000", "2000-01-01"),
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
        strategy="Dynamic optimisation of the diversified carry and trend book",
        method="Capital $500,000. The full jumbo set, using every price through 2021-12-31, including the years before 2000. Volatility instruments fixed at 5.4%. Trend gets 60% and carry gets 40%. EWMAC 16, 32, and 64 share the trend weight. Carry spans 5, 20, 60, and 120 share the carry weight. FDM 1.29, cap +/-20, times the strategy 4 position divided by 10. Dynamic optimisation adds one contract at a time to minimise tracking error plus 50 times trade cost, then applies a 1% tracking-error buffer. Costs included, rolls excluded.",
        enough_data_for_full_appendix_c=False,
        appendix_c_instruments=102,
        instruments_run=len(per_instrument),
        skipped=skipped,
        parameters=dict(
            capital=CAPITAL,
            risk_target_tau=base.RISK_TARGET,
            idm_raw=raw_idm,
            idm_used=idm,
            idm_cap=base.IDM_CAP,
            volatility_weight=base.VOLATILITY_WEIGHT,
            carry_spans=CARRY_SPANS,
            ewmac_spans=EWMAC_SPANS,
            trend_weight=TREND_WEIGHT,
            carry_weight=CARRY_WEIGHT,
            forecast_diversification_multiplier=FORECAST_DIVERSIFICATION_MULTIPLIER,
            shadow_cost=SHADOW_COST,
            tracking_error_buffer=TRACKING_ERROR_BUFFER,
            sample_start=str(sample_start.date()),
            sample_end=str(sample_end.date()),
            costs="instrument config cash cost, deflated with volatility; no roll costs",
        ),
        aggregate_with_costs=aggregate_row,
        aggregate_precost=precost_row,
        unrounded_with_costs=unrounded_row,
        breadth=breadth,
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
        "Dynamic optimisation of the diversified carry and trend book",
        "============================================================",
        "Sample: every available price through 2021-12-31, including the years before 2000.",
        "Volatility instruments weight 5.4%. The other asset classes share the rest equally.",
        "Full jumbo set. Trend 60% across EWMAC 16, 32, and 64. Carry 40% across spans 5, 20, 60, and 120. Diversification multiplier 1.29, cap +/-20. Greedy one-contract search, cost penalty 50, then a 1% tracking-error buffer. Costs included, rolls excluded.",
        "Enough for the full 102-market Appendix C book test: no.",
        "Ran %d instruments. Skipped %d." % (len(per_instrument), len(skipped)),
        "Capital %s, risk target %.0f%%, volatility weight %.1f%%, IDM %.3f (raw %.3f, cap %.1f)."
        % (
            f"{CAPITAL:,.0f}",
            base.RISK_TARGET * 100,
            base.VOLATILITY_WEIGHT * 100,
            idm,
            raw_idm,
            base.IDM_CAP,
        ),
        "",
        "Average instruments held: %.2f. Maximum instruments held: %d. Average instruments with data that day: %.2f."
        % (
            breadth["average_instruments_held"],
            breadth["maximum_instruments_held"],
            breadth["average_instruments_with_data"],
        ),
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
        "Unrounded book with costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
        % (
            unrounded_row["sharpe_ratio"],
            unrounded_row["ann_mean"],
            unrounded_row["ann_std"],
            unrounded_row["max_drawdown"],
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
        "From 2000 Sharpe=%.4f. From 2010 Sharpe=%.4f. From 2015 Sharpe=%.4f."
        % (
            windows["from_2000"]["sharpe_ratio"],
            windows["from_2010"]["sharpe_ratio"],
            windows["from_2015"]["sharpe_ratio"],
        ),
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
