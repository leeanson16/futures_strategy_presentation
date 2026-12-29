"""
Expanding correlation-weight runs for the later strategies on my portfolio.

These strategies did not already have a causal expanding jumbo runner.
Risk, FX, and each forecast used on a date come from data before that date.
Weights come from the in-sample correlation of Portfolio risk unit returns.
The cash cost is measured at the price known before the in-sample end, then
scaled by price volatility known before the trade.
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))

from performance_stats import BUSINESS_DAYS_IN_YEAR, MONTH, calculate_perc_returns
from variable_risk import standardDeviation
from buffering import apply_buffer_single_period
from carry import calculate_smoothed_carry
from combined import calculate_combined_forecast
from normalised_price import calculate_normalised_price
from asset_class_normalised_price import get_normalised_price_for_asset_class
from relative_price import relative_price_for_instrument
from breakout import calculate_forecast_for_breakout
from acceleration import calculate_forecast_for_accel
from skew import calculate_forecast_for_skew
import expanding_corr
import run_jumbo_handcraft as base

CONFIG = os.path.join(ROOT, "private/jumbo_data/meta/instrument_config_jumbo.csv")
MARKET_PRICES = os.path.join(ROOT, "private/market_data/prices")

HORIZONS = [(5, 2), (10, 3), (20, 5), (40, 10), (80, 20), (160, 40)]
BREAKOUTS = [(10, 0.60), (20, 0.67), (40, 0.70), (80, 0.73), (160, 0.74), (320, 0.74)]
ACCELS = [(8, 1.87), (16, 1.91), (32, 1.98), (64, 2.05)]
SKEWS = [(60, 33.3), (120, 37.2), (240, 39.2)]
TREND_RULES = [
    dict(function="ewmac", fast_span=16),
    dict(function="ewmac", fast_span=32),
    dict(function="ewmac", fast_span=64),
]


def portfolio_risk():
    return expanding_corr.load_strategy(
        os.path.join(ROOT, "private", "portfolio_risk", "run_jumbo_expanding_stitched_latest.py"),
        "portfolio_risk_jumbo",
    )


def read_carry(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    needed = ["PRICE", "CARRY", "PRICE_CONTRACT", "CARRY_CONTRACT"]
    if any(column not in frame.columns for column in needed):
        return None
    carry = frame.loc[:, needed].apply(pd.to_numeric, errors="coerce")
    if carry[["PRICE", "CARRY"]].dropna().empty:
        return None
    return carry


def resolve_carry_path(book, stub):
    if stub in book.base.SHIPPED_SUBSTITUTES:
        stem = book.base.SHIPPED_SUBSTITUTES[stub][0].replace(".csv", "")
        shipped = os.path.join(ROOT, "%s_carry.csv" % stem)
        if os.path.exists(shipped):
            return shipped
    jumbo = os.path.join(ROOT, "private/jumbo_data/prices", "%s_carry.csv" % stub)
    if os.path.exists(jumbo):
        return jumbo
    market = os.path.join(MARKET_PRICES, "%s_carry.csv" % stub)
    if os.path.exists(market):
        return market
    return None


def load_costed_book(need_carry):
    book = portfolio_risk()
    config = pd.read_csv(CONFIG).set_index("instrument")
    instruments, skipped = expanding_corr.load_book(book, with_carry=need_carry)
    kept = []
    for item in instruments:
        item = dict(item)
        if item["stub"] in config.index:
            row = config.loc[item["stub"]]
            item["per_block"] = float(row.per_block_cost)
            item["percentage"] = float(row.percentage_cost)
            item["per_trade"] = float(row.per_trade_cost)
        if "per_block" not in item:
            raise ValueError("No cash cost for %s" % item["stub"])
        if need_carry:
            path = item.get("carry_path") or resolve_carry_path(book, item["stub"])
            carry = read_carry(path) if path else None
            if carry is None:
                skipped.append(
                    dict(
                        market_code=item["market_code"],
                        name=item["name"],
                        reason="no carry file",
                    )
                )
                continue
            item["carry_path"] = path
            item["carry"] = carry.reindex(item["frame"].index)
        kept.append(item)
    return book, kept, skipped


def prepare_units(instruments):
    fx_cache = {}
    prepared = []
    skipped = []
    unit_returns = {}
    for item in instruments:
        frame = item["frame"]
        instrument_risk = standardDeviation(
            adjusted_price=frame["adjusted"],
            current_price=frame["underlying"],
            use_perc_returns=True,
            annualise_stdev=True,
        )
        lagged_risk = instrument_risk.shift(1)
        fx = base.fx_for_instrument(item["currency"], frame.index, fx_cache)
        lagged_fx = fx.shift(1)
        daily_risk_price_terms = (lagged_risk / (BUSINESS_DAYS_IN_YEAR ** 0.5)) * frame["underlying"]
        unit_position = (
            base.CAPITAL
            * base.RISK_TARGET
            / (
                item["multiplier"]
                * lagged_fx
                * daily_risk_price_terms
                * (BUSINESS_DAYS_IN_YEAR ** 0.5)
            )
        )
        unit_position, add_on = base.position_after_one_month(unit_position, frame["adjusted"])
        unit_return = calculate_perc_returns(
            position_contracts_held=unit_position,
            adjusted_price=frame["adjusted"],
            multiplier=item["multiplier"],
            fx_series=fx,
            capital_required=base.CAPITAL,
        )
        if unit_position.dropna().empty or unit_return.dropna().empty:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        ready = dict(item)
        ready["risk"] = instrument_risk
        ready["fx"] = fx
        ready["added_on"] = add_on
        ready["unit_position"] = unit_position
        ready["prior_daily_price_vol"] = instrument_risk.daily_risk_price_terms().shift(1)
        ready["unit_return"] = unit_return
        unit_returns[ready["stub"]] = unit_return
        prepared.append(ready)
    return prepared, skipped, pd.DataFrame(unit_returns).sort_index()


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


def known_on_or_before(series, when):
    known = series.loc[:when].dropna()
    if known.empty:
        return None
    return float(known.iloc[-1])


def instrument_returns(item, forecast, scale, in_sample_end, through):
    frame = item["frame"].loc[:through]
    average = item["unit_position"].reindex(frame.index) * scale
    optimal = forecast.reindex(frame.index) * average / 10.0
    position = apply_buffer(optimal, average)
    position.loc[position.index < item["added_on"]] = np.nan
    reference_price = known_on_or_before(frame["underlying"], in_sample_end)
    reference_vol = known_on_or_before(item["prior_daily_price_vol"].reindex(frame.index), in_sample_end)
    if reference_price is None or reference_vol is None or reference_vol == 0:
        raise ValueError("No in-sample cost reference for %s" % item["stub"])
    cost_scalar = (
        item["per_block"]
        + item["percentage"] * reference_price * item["multiplier"]
        + item["per_trade"]
    )
    prior_vol = item["prior_daily_price_vol"].reindex(frame.index)
    cost_per_contract = cost_scalar * prior_vol / reference_vol
    trades = position.round().diff().abs()
    costs = trades * cost_per_contract
    fx = item["fx"].reindex(frame.index)
    precost = (
        (frame["adjusted"] - frame["adjusted"].shift(1))
        * position.shift(1)
        * item["multiplier"]
        * fx
    ) / base.CAPITAL
    with_costs = (precost * base.CAPITAL - costs * fx) / base.CAPITAL
    return with_costs, precost


def average_outperformance(relative_price, horizon, smooth):
    raw = (relative_price - relative_price.shift(horizon)) / float(horizon)
    return raw.ewm(span=smooth, min_periods=1).mean()


def relative_rules(prepared):
    normalised = {}
    groupings = {}
    for item in prepared:
        normalised[item["stub"]] = calculate_normalised_price(
            adjusted_price=item["frame"]["adjusted"],
            instrument_risk=item["risk"],
        )
        groupings.setdefault(item["group"], []).append(item["stub"])
    rules = {}
    for group, names in groupings.items():
        asset_class_price = get_normalised_price_for_asset_class(
            asset_class=group,
            normalised_price_dict=normalised,
            asset_class_groupings=groupings,
        )
        asset_class_prices = {stub: asset_class_price for stub in names}
        for stub in names:
            relative_price = relative_price_for_instrument(
                instrument_code=stub,
                normalised_price_dict=normalised,
                asset_class_price_dict=asset_class_prices,
            )
            rules[stub] = dict(
                [
                    (horizon, average_outperformance(relative_price, horizon, smooth))
                    for horizon, smooth in HORIZONS
                ]
            )
    return rules


def forecast_scalars(rules_by_instrument, in_sample_end):
    # One scalar per horizon, from forecasts known before the out-of-sample year.
    scalars = {}
    for horizon, _smooth in HORIZONS:
        values = []
        for rules in rules_by_instrument.values():
            known = rules[horizon].loc[:in_sample_end].dropna()
            if not known.empty:
                values.append(known.to_numpy())
        if not values:
            scalars[horizon] = np.nan
            continue
        pooled = np.concatenate(values)
        sigma = float(np.std(pooled, ddof=1))
        scalars[horizon] = np.nan if sigma == 0 else 10.0 / sigma
    return scalars


def relative_price_forecast(rules, scalars):
    scaled = []
    for horizon, _smooth in HORIZONS:
        scaled.append((rules[horizon] * scalars[horizon]).clip(-20, 20))
    average = pd.concat(scaled, axis=1).mean(axis=1)
    return (average * 1.26).clip(-20, 20).shift(1)


def relative_carry_forecasts(prepared):
    smoothed = {}
    for item in prepared:
        smoothed[item["stub"]] = calculate_smoothed_carry(
            stdev_ann_perc=item["risk"],
            carry_price=item["carry"],
            span=90,
        )
    by_group = {}
    for item in prepared:
        by_group.setdefault(item["group"], []).append(item["stub"])
    forecasts = {}
    for names in by_group.values():
        panel = pd.concat({name: smoothed[name] for name in names}, axis=1, sort=True)
        median = panel.median(axis=1, skipna=True)
        for name in names:
            relative = smoothed[name] - median.reindex(smoothed[name].index)
            forecasts[name] = (relative * 50.0).clip(-20, 20).shift(1)
    return forecasts


def breakout_forecast(adjusted_price):
    parts = []
    for horizon, scalar in BREAKOUTS:
        forecast = calculate_forecast_for_breakout(
            adjusted_price=adjusted_price,
            horizon=horizon,
            scalar=scalar,
        )
        parts.append(forecast.replace([np.inf, -np.inf], np.nan).clip(-20, 20))
    average = pd.concat(parts, axis=1).mean(axis=1)
    return (average * 1.33).clip(-20, 20).shift(1)


def value_forecasts(prepared):
    normalised = {}
    groupings = {}
    for item in prepared:
        normalised[item["stub"]] = calculate_normalised_price(
            adjusted_price=item["frame"]["adjusted"],
            instrument_risk=item["risk"],
        )
        groupings.setdefault(item["group"], []).append(item["stub"])
    horizon_days = int(BUSINESS_DAYS_IN_YEAR * 5)
    forecasts = {}
    for names in groupings.values():
        panel = pd.concat([normalised[stub] for stub in names], axis=1, sort=True).ffill()
        asset_class_price = panel.diff().mean(axis=1).cumsum()
        asset_class_prices = {stub: asset_class_price for stub in names}
        for stub in names:
            relative_price = relative_price_for_instrument(
                instrument_code=stub,
                normalised_price_dict=normalised,
                asset_class_price_dict=asset_class_prices,
            )
            outperformance = (relative_price - relative_price.shift(horizon_days)) / float(horizon_days)
            smoothed = (-outperformance).ewm(span=32, min_periods=1).mean()
            forecasts[stub] = (smoothed * 7.27).clip(-20, 20).shift(1)
    return forecasts


def acceleration_forecast(adjusted_price, risk):
    parts = [
        calculate_forecast_for_accel(
            adjusted_price=adjusted_price,
            stdev_ann_perc=risk,
            scalar=scalar,
            fast_span=span,
        )
        for span, scalar in ACCELS
    ]
    average = pd.concat(parts, axis=1, sort=True).mean(axis=1)
    return (average * 1.55).clip(-20, 20).shift(1)


def skew_forecast(adjusted_price, risk):
    parts = [
        calculate_forecast_for_skew(
            adjusted_price=adjusted_price,
            instrument_risk=risk,
            scalar=scalar,
            horizon=horizon,
        )
        for horizon, scalar in SKEWS
    ]
    average = pd.concat(parts, axis=1, sort=True).mean(axis=1)
    return (average * 1.26).clip(-20, 20).shift(1)


def attach_fixed_forecasts(prepared, kind):
    rules = relative_rules(prepared) if kind == 19 else None
    carry_forecasts = relative_carry_forecasts(prepared) if kind == 20 else None
    value = value_forecasts(prepared) if kind == 22 else None
    kept = []
    skipped = []
    for item in prepared:
        if kind == 19:
            item["rules"] = rules[item["stub"]]
            forecast = item["rules"][5]
            if all(item["rules"][horizon].dropna().empty for horizon, _smooth in HORIZONS):
                skipped.append(
                    dict(
                        market_code=item["market_code"],
                        name=item["name"],
                        reason="forecast produced no values",
                    )
                )
                continue
        elif kind == 20:
            forecast = carry_forecasts[item["stub"]]
            item["forecast"] = forecast
        elif kind == 21:
            forecast = breakout_forecast(item["frame"]["adjusted"])
            item["forecast"] = forecast
        elif kind == 22:
            forecast = value[item["stub"]]
            item["forecast"] = forecast
        elif kind == 23:
            forecast = acceleration_forecast(item["frame"]["adjusted"], item["risk"])
            item["forecast"] = forecast
        elif kind == 24:
            forecast = skew_forecast(item["frame"]["adjusted"], item["risk"])
            item["forecast"] = forecast
        else:
            raise ValueError("No fixed forecast for strategy %s" % kind)
        if kind != 19 and forecast.dropna().empty:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="forecast produced no values",
                )
            )
            continue
        kept.append(item)
    return kept, skipped


def expanding_forecast_windows(book, prepared, unit_returns, prices, kind):
    sample_start = pd.Timestamp("1970-01-01")
    sample_end = prices.index.max()
    prices = prices.loc[prices.index <= sample_end]
    in_sample_year, warmup_end = book.first_in_sample_year(prices, sample_start, sample_end)
    first_year = in_sample_year
    last_year = book.last_complete_year(prices, sample_end)
    windows = []
    stitched = []
    stitched_precost = []
    weight_rows = []
    while in_sample_year + 1 <= last_year:
        out_sample_year = in_sample_year + 1
        in_sample_start = book.year_start(first_year)
        in_sample_end = book.year_end(in_sample_year)
        out_sample_start = book.year_start(out_sample_year)
        out_sample_end = book.year_end(out_sample_year)
        in_sample = unit_returns.loc[
            (unit_returns.index >= in_sample_start) & (unit_returns.index <= in_sample_end)
        ]
        eligible = []
        for item in prepared:
            if item["added_on"] > in_sample_end:
                continue
            if in_sample[item["stub"]].dropna().empty:
                continue
            oos_prices = item["frame"].loc[
                (item["frame"].index >= out_sample_start) & (item["frame"].index <= out_sample_end)
            ]
            if oos_prices.empty:
                continue
            eligible.append(item)
        if not eligible:
            raise ValueError("No instrument is eligible for out-of-sample year %d" % out_sample_year)
        weights, shares, active_groups, vol_weight = expanding_corr.weights_for(eligible, in_sample)
        idm, raw_idm, variance = book.correlation_idm(in_sample, weights)
        scalars = None
        if kind == 19:
            scalars = forecast_scalars(
                {item["stub"]: item["rules"] for item in eligible},
                in_sample_end,
            )
        cost_returns = {}
        plain_returns = {}
        for item in eligible:
            if kind == 19:
                forecast = relative_price_forecast(item["rules"], scalars)
            else:
                forecast = item["forecast"]
            scale = weights[item["stub"]] * idm
            with_costs, precost = instrument_returns(
                item, forecast, scale, in_sample_end, out_sample_end
            )
            cost_returns[item["stub"]] = with_costs
            plain_returns[item["stub"]] = precost
        reported = pd.DataFrame(cost_returns).sort_index().sum(axis=1, min_count=1)
        reported = reported[
            (reported.index >= out_sample_start) & (reported.index <= out_sample_end)
        ].dropna()
        reported_precost = pd.DataFrame(plain_returns).sort_index().sum(axis=1, min_count=1)
        reported_precost = reported_precost[
            (reported_precost.index >= out_sample_start) & (reported_precost.index <= out_sample_end)
        ].dropna()
        stitched.append(reported)
        stitched_precost.append(reported_precost)
        weight_row = dict(out_sample_year=out_sample_year)
        weight_row.update(weights)
        weight_rows.append(weight_row)
        windows.append(
            dict(
                in_sample_start=str(in_sample_start.date()),
                in_sample_end=str(in_sample_end.date()),
                in_sample_years=in_sample_year - first_year + 1,
                out_sample_year=out_sample_year,
                out_sample_start=str(reported.index.min().date()),
                out_sample_end=str(reported.index.max().date()),
                out_sample_rows=int(reported.shape[0]),
                instruments=len(weights),
                active_groups=active_groups,
                group_shares=shares,
                volatility_weight=vol_weight,
                weights=weights,
                idm_raw=raw_idm,
                idm_used=idm,
                correlation_variance=variance,
                stats_natural=book.stats_row(reported),
                stats_monthly=book.stats_row(reported, MONTH),
                stats_natural_precost=book.stats_row(reported_precost),
            )
        )
        in_sample_year += 1
    stitched_returns = pd.concat(stitched).sort_index()
    stitched_returns = stitched_returns[~stitched_returns.index.duplicated(keep="last")]
    stitched_plain = pd.concat(stitched_precost).sort_index()
    stitched_plain = stitched_plain[~stitched_plain.index.duplicated(keep="last")]
    return windows, stitched_returns, stitched_plain, warmup_end, first_year, last_year, weight_rows


def shrunk_correlation(raw):
    values = np.array(raw, dtype=float, copy=True)
    shrunk = 0.5 * values
    np.fill_diagonal(shrunk, 1.0)
    return shrunk


def greedy_weights(optimal, previous, per_contract, cost, covariance):
    direction = np.sign(optimal)
    delta = direction * per_contract
    active = np.isfinite(delta) & (delta != 0) & np.isfinite(optimal) & np.isfinite(cost)
    if not np.any(active):
        return np.zeros(len(optimal))
    covariance = np.nan_to_num(covariance, nan=0.0)
    optimal = np.where(active, optimal, 0.0)
    previous = np.where(np.isfinite(previous), previous, 0.0)
    cost = np.where(np.isfinite(cost), cost, 0.0)
    weights = np.zeros(len(optimal))
    gap = weights - optimal
    covariance_gap = covariance @ gap
    quad = float(gap @ covariance_gap)
    trades = weights - previous
    cost_total = float(np.sum(np.abs(trades) * cost))
    best = np.sqrt(max(quad, 0.0)) + 50.0 * cost_total
    diagonal = np.diag(covariance)
    max_steps = int(np.sum(np.ceil(np.abs(optimal[active] / per_contract[active])))) + 1
    for _ in range(max(max_steps, 1)):
        new_quad = quad + 2.0 * delta * covariance_gap + delta * delta * diagonal
        new_te = np.sqrt(np.maximum(new_quad, 0.0))
        old_abs = np.abs(trades) * cost
        new_abs = np.abs(trades + delta) * cost
        new_cost = cost_total - old_abs + new_abs
        objective = new_te + 50.0 * new_cost
        objective = np.where(active, objective, np.inf)
        chosen = int(np.argmin(objective))
        if not np.isfinite(objective[chosen]) or objective[chosen] >= best - 1e-15:
            break
        step = delta[chosen]
        weights[chosen] += step
        gap[chosen] += step
        covariance_gap = covariance_gap + step * covariance[:, chosen]
        quad = float(new_quad[chosen])
        trades[chosen] += step
        cost_total = float(new_cost[chosen])
        best = float(objective[chosen])
    return weights


def buffer_weights(optimised, previous, per_contract, covariance):
    gap = previous - optimised
    variance = float(gap @ covariance @ gap)
    if variance <= 0:
        return previous.copy()
    tracking_error = variance ** 0.5
    excess = tracking_error - 0.01
    factor = max(excess / tracking_error, 0.0)
    if factor <= 0:
        return previous.copy()
    trade = factor * (optimised - previous)
    contracts = np.round(trade / per_contract)
    contracts = np.where(np.isfinite(contracts), contracts, 0.0)
    return previous + contracts * per_contract


def weekly_correlations(prepared):
    # The shared weekly helper starts in 2000. This sample starts with the prices.
    ordered = [item["stub"] for item in prepared]
    adjusted = {item["stub"]: item["frame"]["adjusted"] for item in prepared}
    current = {item["stub"]: item["frame"]["underlying"] for item in prepared}
    weekly_index = pd.concat(adjusted, axis=1).resample("7D").last().index
    pieces = {}
    for name in ordered:
        weekly_adjusted = adjusted[name].reindex(weekly_index, method="ffill")
        weekly_current = current[name].reindex(weekly_index, method="ffill")
        pieces[name] = weekly_adjusted.diff() / weekly_current.shift(1)
    weekly = pd.DataFrame(pieces).reindex(columns=ordered)
    exponential = weekly.ewm(span=25, min_periods=3, ignore_na=True).corr(pairwise=True)
    week_dates = []
    week_corr = []
    for stamp, block in exponential.groupby(level=0):
        matrix = block.droplevel(0).reindex(index=ordered, columns=ordered)
        week_dates.append(pd.Timestamp(stamp))
        week_corr.append(shrunk_correlation(matrix.to_numpy()))
    return ordered, pd.DatetimeIndex(week_dates), np.stack(week_corr)


def dynamic_optimisation_positions(prepared, weights, idm, calendar, ordered, week_dates, week_corr, held):
    by_name = {item["stub"]: item for item in prepared}
    count = len(ordered)
    dates = len(calendar)
    optimal_contracts = np.full((dates, count), np.nan)
    prices = np.full((dates, count), np.nan)
    fx_rates = np.full((dates, count), np.nan)
    annual_vol = np.full((dates, count), np.nan)
    cost_base = np.full((dates, count), np.nan)
    multipliers = np.array([by_name[name]["multiplier"] for name in ordered], dtype=float)
    for column, name in enumerate(ordered):
        item = by_name[name]
        forecast = item["forecast"].reindex(calendar)
        average = item["unit_position"].reindex(calendar) * weights.get(name, 0.0) * idm
        optimal_contracts[:, column] = (forecast * average / 10.0).to_numpy()
        prices[:, column] = item["frame"]["underlying"].reindex(calendar).to_numpy()
        # FX, volatility, and cost on a date use the values known before that date.
        fx_rates[:, column] = item["fx"].shift(1).reindex(calendar).to_numpy()
        annual_vol[:, column] = pd.Series(item["risk"]).shift(1).reindex(calendar).to_numpy()
        cost_base[:, column] = (
            item["cost_per_contract"].reindex(calendar) * item["fx"].shift(1).reindex(calendar)
        ).to_numpy()
    positions = np.zeros((dates, count))
    held = held.copy()
    name_index = {name: idx for idx, name in enumerate(ordered)}
    held_named = np.zeros(count)
    for name, value in held.items():
        held_named[name_index[name]] = value
    held = held_named
    for row, stamp in enumerate(calendar):
        week_index = int(week_dates.searchsorted(stamp, side="left")) - 1
        if week_index < 0:
            positions[row] = held
            continue
        vol = annual_vol[row]
        correlation = week_corr[week_index]
        covariance = correlation * vol[:, None] * vol[None, :]
        per_contract = prices[row] * multipliers * fx_rates[row] / base.CAPITAL
        usable = (
            np.isfinite(optimal_contracts[row])
            & np.isfinite(per_contract)
            & (per_contract > 0)
            & np.isfinite(vol)
            & (vol > 0)
            & np.isfinite(cost_base[row])
            & np.array([name in weights for name in ordered])
        )
        if np.any(usable):
            index = np.flatnonzero(usable)
            block = correlation[np.ix_(index, index)]
            complete = np.isfinite(block).all(axis=1)
            usable[index[~complete]] = False
        if not np.any(usable):
            positions[row] = held
            continue
        index = np.flatnonzero(usable)
        optimal_weight = optimal_contracts[row, index] * per_contract[index]
        previous_weight = held[index] * per_contract[index]
        cost_weight = (cost_base[row, index] / base.CAPITAL) / per_contract[index]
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
        # Instruments not eligible this year keep the contracts already held.
        held = np.where(usable, contracts, held)
        positions[row] = held
    return pd.DataFrame(positions, index=calendar, columns=ordered), {
        name: float(held[name_index[name]]) for name in ordered
    }


def expanding_dynamic_optimisation(book, prepared, unit_returns, prices):
    for item in prepared:
        item["forecast"] = calculate_combined_forecast(
            adjusted_price=item["frame"]["adjusted"],
            stdev_ann_perc=item["risk"],
            carry_price=pd.DataFrame(),
            rule_spec=TREND_RULES,
        ).reindex(item["frame"].index).shift(1)
    ordered, week_dates, week_corr = weekly_correlations(prepared)
    sample_start = pd.Timestamp("1970-01-01")
    sample_end = prices.index.max()
    in_sample_year, warmup_end = book.first_in_sample_year(prices, sample_start, sample_end)
    first_year = in_sample_year
    last_year = book.last_complete_year(prices, sample_end)
    windows = []
    stitched = []
    stitched_precost = []
    weight_rows = []
    held = {item["stub"]: 0.0 for item in prepared}
    while in_sample_year + 1 <= last_year:
        out_sample_year = in_sample_year + 1
        in_sample_start = book.year_start(first_year)
        in_sample_end = book.year_end(in_sample_year)
        out_sample_start = book.year_start(out_sample_year)
        out_sample_end = book.year_end(out_sample_year)
        in_sample = unit_returns.loc[
            (unit_returns.index >= in_sample_start) & (unit_returns.index <= in_sample_end)
        ]
        eligible = []
        for item in prepared:
            if item["added_on"] > in_sample_end:
                continue
            if in_sample[item["stub"]].dropna().empty:
                continue
            oos_prices = item["frame"].loc[
                (item["frame"].index >= out_sample_start) & (item["frame"].index <= out_sample_end)
            ]
            if oos_prices.empty:
                continue
            eligible.append(item)
        if not eligible:
            raise ValueError("No instrument is eligible for out-of-sample year %d" % out_sample_year)
        weights, shares, active_groups, vol_weight = expanding_corr.weights_for(eligible, in_sample)
        idm, raw_idm, variance = book.correlation_idm(in_sample, weights)
        for item in eligible:
            reference_price = known_on_or_before(item["frame"]["underlying"], in_sample_end)
            reference_vol = known_on_or_before(item["prior_daily_price_vol"], in_sample_end)
            if reference_price is None or reference_vol is None or reference_vol == 0:
                raise ValueError("No in-sample cost reference for %s" % item["stub"])
            cost_scalar = (
                item["per_block"]
                + item["percentage"] * reference_price * item["multiplier"]
                + item["per_trade"]
            )
            item["cost_per_contract"] = cost_scalar * item["prior_daily_price_vol"] / reference_vol
        for item in prepared:
            if "cost_per_contract" not in item:
                item["cost_per_contract"] = pd.Series(np.nan, index=item["frame"].index)
        calendar = pd.DatetimeIndex([])
        for item in eligible:
            calendar = calendar.union(
                item["frame"].index[
                    (item["frame"].index >= out_sample_start) & (item["frame"].index <= out_sample_end)
                ]
            )
        calendar = calendar.sort_values()
        positions, held = dynamic_optimisation_positions(
            prepared, weights, idm, calendar, ordered, week_dates, week_corr, held
        )
        cost_returns = {}
        plain_returns = {}
        for item in eligible:
            frame = item["frame"].loc[:out_sample_end]
            position = positions[item["stub"]].reindex(frame.index)
            position.loc[position.index < item["added_on"]] = np.nan
            trades = position.diff().abs()
            costs = trades * item["cost_per_contract"].reindex(frame.index)
            fx = item["fx"].reindex(frame.index)
            precost = (
                (frame["adjusted"] - frame["adjusted"].shift(1))
                * position.shift(1)
                * item["multiplier"]
                * fx
            ) / base.CAPITAL
            cost_returns[item["stub"]] = (precost * base.CAPITAL - costs * fx) / base.CAPITAL
            plain_returns[item["stub"]] = precost
        reported = pd.DataFrame(cost_returns).sort_index().sum(axis=1, min_count=1)
        reported = reported[
            (reported.index >= out_sample_start) & (reported.index <= out_sample_end)
        ].dropna()
        reported_precost = pd.DataFrame(plain_returns).sort_index().sum(axis=1, min_count=1)
        reported_precost = reported_precost[
            (reported_precost.index >= out_sample_start) & (reported_precost.index <= out_sample_end)
        ].dropna()
        stitched.append(reported)
        stitched_precost.append(reported_precost)
        weight_row = dict(out_sample_year=out_sample_year)
        weight_row.update(weights)
        weight_rows.append(weight_row)
        windows.append(
            dict(
                in_sample_start=str(in_sample_start.date()),
                in_sample_end=str(in_sample_end.date()),
                in_sample_years=in_sample_year - first_year + 1,
                out_sample_year=out_sample_year,
                out_sample_start=str(reported.index.min().date()),
                out_sample_end=str(reported.index.max().date()),
                out_sample_rows=int(reported.shape[0]),
                instruments=len(weights),
                active_groups=active_groups,
                group_shares=shares,
                volatility_weight=vol_weight,
                weights=weights,
                idm_raw=raw_idm,
                idm_used=idm,
                correlation_variance=variance,
                stats_natural=book.stats_row(reported),
                stats_monthly=book.stats_row(reported, MONTH),
                stats_natural_precost=book.stats_row(reported_precost),
            )
        )
        print("dynamic optimisation finished out-of-sample year %d" % out_sample_year, flush=True)
        in_sample_year += 1
    stitched_returns = pd.concat(stitched).sort_index()
    stitched_returns = stitched_returns[~stitched_returns.index.duplicated(keep="last")]
    stitched_plain = pd.concat(stitched_precost).sort_index()
    stitched_plain = stitched_plain[~stitched_plain.index.duplicated(keep="last")]
    return windows, stitched_returns, stitched_plain, warmup_end, first_year, last_year, weight_rows


def write_later_run(book, windows, stitched, stitched_precost, warmup_end, first_year, last_year, weight_rows, prepared, skipped, spec):
    import json

    sample_start = pd.Timestamp("1970-01-01")
    price_index = prepared[0]["frame"].index
    for item in prepared[1:]:
        price_index = price_index.union(item["frame"].index)
    sample_prices = pd.DataFrame(index=price_index.sort_values())
    sample_end = sample_prices.index.max()
    stitched_daily = book.stats_row(stitched)
    stitched_monthly = book.stats_row(stitched, MONTH)
    precost_daily = book.stats_row(stitched_precost)
    out_dir = spec["out_dir"]
    stem = "my_portfolio_expanding_stitched_1970_latest_corr"
    rows = []
    for window in windows:
        row = dict(
            in_sample_start=window["in_sample_start"],
            in_sample_end=window["in_sample_end"],
            in_sample_years=window["in_sample_years"],
            out_sample_year=window["out_sample_year"],
            out_sample_rows=window["out_sample_rows"],
            instruments=window["instruments"],
            volatility_weight=window["volatility_weight"],
            idm_raw=window["idm_raw"],
            idm_used=window["idm_used"],
            precost_daily_sharpe=window["stats_natural_precost"]["sharpe_ratio"],
        )
        for key in book.STAT_KEYS:
            row["daily_" + key] = window["stats_natural"][key]
            row["monthly_" + key] = window["stats_monthly"][key]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, stem + "_windows.csv"), index=False)
    stitched.rename("stitched_perc_return").to_csv(os.path.join(out_dir, stem + "_returns.csv"))
    pd.DataFrame(weight_rows).to_csv(os.path.join(out_dir, stem + "_weights.csv"), index=False)
    summary = dict(
        strategy=spec["strategy"],
        method=spec["method"],
        fix_volatility_class=False,
        volatility_weight_rule="sum of the handcrafted weights of the volatility instruments",
        requested_start=str(sample_start.date()),
        latest_price=str(sample_end.date()),
        data_start=str(sample_prices.index.min().date()),
        data_end=str(sample_prices.index.max().date()),
        warmup_end=str(warmup_end.date()),
        first_in_sample_year=first_year,
        last_out_sample_year=last_year,
        window_count=len(windows),
        stitched_start=str(stitched.index.min().date()),
        stitched_end=str(stitched.index.max().date()),
        stitched_rows=int(stitched.shape[0]),
        instruments_loaded=len(prepared),
        skipped=skipped,
        capital=base.CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        idm_cap=base.IDM_CAP,
        costs=spec["costs"],
        data_notes=spec["data_notes"],
        stitched_out_sample_stats_natural=stitched_daily,
        stitched_out_sample_stats_monthly=stitched_monthly,
        stitched_out_sample_stats_natural_precost=precost_daily,
        windows=windows,
    )
    with open(os.path.join(out_dir, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    lines = [
        spec["title"],
        "======================================================",
        "Requested window: %s through latest, %s." % (sample_start.date(), sample_end.date()),
        "My portfolio dates %s -> %s." % (sample_prices.index.min().date(), sample_prices.index.max().date()),
        "Loaded %d instruments. Skipped %d." % (len(prepared), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM capped at %.1f."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, base.IDM_CAP),
        "The handcrafted weights are kept. When the volatility class is active, its weight is the sum of the handcrafted weights of the volatility instruments.",
        "Weights come from the in-sample correlation of Portfolio risk unit returns. That correlation is clustered into two groups, each group gets equal risk, and the split repeats until every group has one or two instruments.",
        spec["rule_line"],
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (first_year, windows[0]["out_sample_year"], last_year, len(windows)),
        "Risk, FX, and each rule used on a date are measured before that date.",
        "Weights, correlation, and IDM use in-sample Portfolio risk returns only.",
        "Stitched out-of-sample returns: %d, %s -> %s."
        % (stitched.shape[0], stitched.index.min().date(), stitched.index.max().date()),
        "The figures below are the after-cost stats of the stitched out-of-sample returns.",
        "",
        "Stitched out-of-sample stats (natural / daily):",
    ]
    for key in book.STAT_KEYS:
        lines.append("  %s: %.6f" % (key, stitched_daily[key]))
    lines.append("")
    lines.append("Stitched out-of-sample stats (monthly):")
    for key in book.STAT_KEYS:
        lines.append("  %s: %.6f" % (key, stitched_monthly[key]))
    lines.append("")
    lines.append(
        "Before costs daily: Sharpe=%.6f, ann_mean=%.6f, ann_std=%.6f"
        % (precost_daily["sharpe_ratio"], precost_daily["ann_mean"], precost_daily["ann_std"])
    )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)
    return summary


def run_forecast_strategy(kind, out_dir, spec):
    need_carry = kind == 20
    book, instruments, skipped = load_costed_book(need_carry)
    prepared, unit_skipped, unit_returns = prepare_units(instruments)
    prepared, forecast_skipped = attach_fixed_forecasts(prepared, kind)
    skipped = skipped + unit_skipped + forecast_skipped
    unit_returns = unit_returns.reindex(columns=[item["stub"] for item in prepared])
    price_index = prepared[0]["frame"].index
    for item in prepared[1:]:
        price_index = price_index.union(item["frame"].index)
    prices = pd.DataFrame(index=price_index.sort_values())
    windows, stitched, stitched_precost, warmup_end, first_year, last_year, weight_rows = (
        expanding_forecast_windows(book, prepared, unit_returns, prices, kind)
    )
    return write_later_run(
        book,
        windows,
        stitched,
        stitched_precost,
        warmup_end,
        first_year,
        last_year,
        weight_rows,
        prepared,
        skipped,
        spec,
    )
