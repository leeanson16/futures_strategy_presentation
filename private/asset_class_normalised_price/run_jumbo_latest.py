"""
Asset-class normalised price on the jumbo portfolio, as one book from 1970
through the latest price. There is no expanding window.

Jumbo prices start on 1975-04-01, so a requested 1970 start begins when the
first jumbo price exists. The book runs through the latest price in the
jumbo files and the shipped substitutes. The root S&P 500 file now starts
in 2019, so the S&P 500 micro substitute uses the merged S&P 500 series,
which keeps the shipped history and then the updated rows through the
latest merged date.

Asset-class normalised price follows the asset-class trend. Each instrument's normalised
price is the cumulative sum of 100 times its adjusted-price change divided
by its daily price volatility. The asset-class price is the cumulative
average of those normalised changes inside one of the seven handcraft
groups. The forecast is an equal mix of EWMAC speeds 2, 4, 8, 16, 32, and
64 on that asset-class price, divided by the instrument's own daily price
volatility, scaled by 1.26, and capped at +/-20. Profits use the adjusted
futures price. The position is that forecast times the Portfolio risk position,
divided by 10, then a 10% no-trade buffer. variable risk, FX, the
normalised price, the asset-class price, and each rule used on a date come
from data before that date. An instrument is added once its
one-calendar-month wait has finished, and it leaves after its last price.
Instruments without a usable carry file stay out, matching the earlier
Asset-class normalised price jumbo book.

Grouped handcraft weights, the correlation of Portfolio risk unit returns, and
the instrument diversification multiplier are estimated from returns before
the date the active set changes, then held until the next change. IDM is
1 / sqrt(w' C w), capped at 2.5. Capital is 50,000,000 and the risk target
is 20%.

Costs use the jumbo instrument config. The cash cost is measured at the
price and volatility known before the instrument's first trade in this
book, then scaled by price volatility known before the trade. Rolls are
excluded from profit.

Two volatility labels are run. Fixed gives the volatility class 5.4% when
that class is active. Unfixed gives every active asset class, including
volatility, an equal share. Inside a class, similar groups and then
instruments share equally.

Reported figures are the after-cost stats of this one book.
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
from performance_stats import BUSINESS_DAYS_IN_YEAR, MONTH, calculate_perc_returns, calculate_stats
from variable_risk import standardDeviation
from static_instrument_selection import div_multiplier_from_np
from trading_costs import ewmac
from buffering import apply_buffer_single_period
from normalised_price import calculate_normalised_price
from asset_class_normalised_price import get_normalised_price_for_asset_class
import run_jumbo_handcraft as base
import run_jumbo_grouped_handcraft as grouped

# Asset-class normalised price sets the Tk backend. This run writes no interactive plots.
matplotlib.use("Agg")

# The grouped import clips the shared jumbo reader. This run reads the full file.
base.SAMPLE_END = pd.Timestamp("2026-12-31")


def _sum_at_frequency(perc_return, at_frequency=performance_stats.NATURAL):
    # Pandas no longer accepts the "1M" offset. Month-end is the same bucket.
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return performance_stats._sum_at_frequency_original(perc_return, at_frequency=at_frequency)


if not hasattr(performance_stats, "_sum_at_frequency_original"):
    performance_stats._sum_at_frequency_original = performance_stats.sum_at_frequency
performance_stats.sum_at_frequency = _sum_at_frequency

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MERGED_SP500 = os.path.join(ROOT, "private", "merged_prices", "merged", "sp500.csv")
MERGED_SP500_CARRY = os.path.join(ROOT, "private", "merged_prices", "merged", "sp500_carry.csv")
JUMBO_PRICES = os.path.join(ROOT, "private", "jumbo_data", "prices")
CONFIG = os.path.join(ROOT, "private/jumbo_data/meta/instrument_config_jumbo.csv")
FAST_SPANS = [2, 4, 8, 16, 32, 64]
FORECAST_SCALAR = {64: 1.91, 32: 2.79, 16: 4.1, 8: 5.95, 4: 8.53, 2: 12.1}
FORECAST_DIVERSIFICATION_MULTIPLIER = 1.26
CARRY_COLUMNS = ("PRICE", "CARRY", "PRICE_CONTRACT", "CARRY_CONTRACT")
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
SAMPLES = (
    ("1970-01-01", "1970_latest"),
)
VOL_MODES = (
    (True, "vol54", "volatility class fixed at 5.4%"),
    (False, "vol_equal", "volatility class not fixed"),
)


def stats_row(series, at_frequency=performance_stats.NATURAL):
    # The quantile functions write NaN back into the series they are given.
    clean = series.copy()
    return {key: float(value) for key, value in calculate_stats(clean, at_frequency).items()}


def year_end(year):
    return pd.Timestamp("%d-12-31" % year)


def year_start(year):
    return pd.Timestamp("%d-01-01" % year)


def read_price_csv(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame


def resolve_price_path(stub):
    if stub == "sp500_micro":
        # Root sp500.csv now starts in 2019. The merged file keeps the shipped history.
        return MERGED_SP500, "merged_sp500_substitute"
    return base.resolve_price_path(stub)


def read_carry_csv(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame


def resolve_carry_path(stub):
    if stub == "sp500_micro":
        # Root sp500_carry.csv starts in 2019. The merged carry keeps the shipped history.
        return MERGED_SP500_CARRY
    if stub in base.SHIPPED_SUBSTITUTES:
        stem = base.SHIPPED_SUBSTITUTES[stub][0].replace(".csv", "")
        shipped = os.path.join(ROOT, "%s_carry.csv" % stem)
        if os.path.exists(shipped):
            return shipped
    jumbo = os.path.join(JUMBO_PRICES, "%s_carry.csv" % stub)
    if os.path.exists(jumbo):
        return jumbo
    return None


def usable_carry(path):
    if path is None or not os.path.exists(path):
        return None
    frame = read_carry_csv(path)
    if any(column not in frame.columns for column in CARRY_COLUMNS):
        return None
    carry = frame.loc[:, list(CARRY_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if carry[["PRICE", "CARRY"]].dropna().empty:
        return None
    return carry


def carry_on_price_dates(carry, index):
    # Carry dates that are not price dates stay out. Missing price dates stay missing,
    # and the annualised carry is forward filled inside the carry forecast.
    return carry.reindex(index)


def class_forecasts(prepared):
    # The asset-class price uses every loaded instrument in the handcraft group
    # that has a normalised price on that date. Later instruments stay out until
    # their own prices exist.
    normalised = {}
    groupings = {}
    for item in prepared:
        normalised[item["stub"]] = calculate_normalised_price(
            adjusted_price=item["frame"]["adjusted"],
            instrument_risk=item["risk"],
        )
        groupings.setdefault(item["group"], []).append(item["stub"])
    class_ewmac = {}
    for group in groupings:
        asset_class_price = get_normalised_price_for_asset_class(
            asset_class=group,
            normalised_price_dict=normalised,
            asset_class_groupings=groupings,
        )
        class_ewmac[group] = dict(
            [
                (span, ewmac(asset_class_price, fast_span=span, slow_span=span * 4))
                for span in FAST_SPANS
            ]
        )
    forecasts = {}
    for item in prepared:
        daily_vol = item["risk"].daily_risk_price_terms()
        scaled = []
        for span in FAST_SPANS:
            risk_adjusted = class_ewmac[item["group"]][span] / daily_vol
            scaled.append((risk_adjusted * FORECAST_SCALAR[span]).clip(-20, 20))
        average = pd.concat(scaled, axis=1, sort=False).mean(axis=1)
        forecasts[item["stub"]] = (average * FORECAST_DIVERSIFICATION_MULTIPLIER).clip(-20, 20)
    return forecasts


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
    # The first out-of-sample year also has to be a complete calendar year.
    if year + 1 > last_year:
        raise ValueError("Sample is too short for one in-sample year and one out-of-sample year")
    return year, warmup_end


def load_book():
    config = pd.read_csv(CONFIG)
    asset_class = dict(zip(config.instrument, config.asset_class))
    costs = config.set_index("instrument")
    mapping = pd.read_csv(base.MAPPING)
    instruments = []
    skipped = []
    for _, row in mapping.iterrows():
        stub = row.stub
        if not isinstance(stub, str) or not stub:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.instrument_name,
                    reason="no price file in the source dataset",
                )
            )
            continue
        group = grouped.CLASS_TO_GROUP.get(asset_class.get(stub))
        if group is None:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.instrument_name,
                    reason="no suggested asset group for %s" % asset_class.get(stub),
                )
            )
            continue
        path, source = resolve_price_path(stub)
        if path is None:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.instrument_name,
                    reason="no price file",
                )
            )
            continue
        frame = read_price_csv(path)
        usable = frame[["adjusted", "underlying"]].dropna()
        if len(usable) < base.MIN_ROWS:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.instrument_name,
                    reason="fewer than %d aligned prices" % base.MIN_ROWS,
                )
            )
            continue
        carry_path = resolve_carry_path(stub)
        if usable_carry(carry_path) is None:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.instrument_name,
                    reason="no carry file",
                )
            )
            continue
        similar_group, subgroup = grouped.subgroup_of(stub)
        if similar_group != group or subgroup is None:
            raise RuntimeError("No similar group for %s" % stub)
        instruments.append(
            dict(
                stub=stub,
                market_code=row.market_code,
                name=row.instrument_name,
                currency=str(row.currency).lower(),
                multiplier=float(row.multiplier),
                source=source,
                path=path,
                frame=usable,
                group=group,
                subgroup=subgroup,
                per_block=float(costs.loc[stub, "per_block_cost"]),
                percentage=float(costs.loc[stub, "percentage_cost"]),
                per_trade=float(costs.loc[stub, "per_trade_cost"]),
                carry_path=carry_path,
                note=base.SHIPPED_SUBSTITUTES.get(stub, (None, None))[1],
            )
        )
    return instruments, skipped


def prepare_instrument(item, fx_cache):
    frame = item["frame"]
    instrument_risk = standardDeviation(
        adjusted_price=frame["adjusted"],
        current_price=frame["underlying"],
        use_perc_returns=True,
        annualise_stdev=True,
    )
    # The estimate on each date uses prices through that date.
    # Shift it so the position set on a date uses only the previous date.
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
    prior_daily_price_vol = instrument_risk.daily_risk_price_terms().shift(1)
    item = dict(item)
    item["risk"] = instrument_risk
    item["fx"] = fx
    item["added_on"] = add_on
    item["unit_position"] = unit_position
    item["prior_daily_price_vol"] = prior_daily_price_vol
    item["unit_return"] = unit_return
    return item


def apply_buffer(optimal_position, average_position, buffer_size=0.10):
    # Buffering looks up the buffer by row. These series are indexed by date.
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


def class_shares(active_groups, fix_volatility):
    if fix_volatility:
        return base.group_risk_shares(active_groups)
    share = 1.0 / len(active_groups)
    return {group: share for group in active_groups}


def weights_for(prepared, fix_volatility):
    by_group = {}
    for item in prepared:
        by_group.setdefault(item["group"], []).append(item)
    active_groups = [group for group in grouped.GROUP_MEMBERS if group in by_group]
    shares = class_shares(active_groups, fix_volatility)
    weights = {}
    for group in active_groups:
        members = by_group[group]
        subgroups = {}
        for item in members:
            subgroups.setdefault(item["subgroup"], []).append(item["stub"])
        subgroup_risk = shares[group] / len(subgroups)
        for names in subgroups.values():
            each = subgroup_risk / len(names)
            for name in names:
                weights[name] = each
    vol_weight = float(
        sum(weights[item["stub"]] for item in prepared if item["group"] == base.VOLATILITY_GROUP)
    )
    return weights, shares, active_groups, vol_weight if vol_weight else None


def correlation_idm(unit_returns, weights):
    names = list(weights)
    sample = unit_returns.reindex(columns=names)
    corr = sample.corr().reindex(index=names, columns=names)
    corr_values = np.array(corr.fillna(0.0).values, dtype=float, copy=True)
    np.fill_diagonal(corr_values, 1.0)
    weight_vector = np.array([weights[name] for name in names], dtype=float)
    variance = float(weight_vector.dot(corr_values).dot(weight_vector))
    if variance <= 0 or len(names) == 1:
        raw_idm = 1.0 if len(names) == 1 else base.IDM_CAP
    else:
        raw_idm = float(div_multiplier_from_np(weight_vector, corr_values))
    idm = min(raw_idm, base.IDM_CAP)
    return idm, raw_idm, variance


def known_on_or_before(series, when):
    known = series.loc[:when].dropna()
    if known.empty:
        return None
    return float(known.iloc[-1])


def instrument_returns(item, scale, in_sample_end, through):
    frame = item["frame"].loc[:through]
    average = item["unit_position"].reindex(frame.index) * scale
    optimal = item["forecast"].reindex(frame.index) * average / 10.0
    # The buffer is 10% of the scaled average position, and it rounds contracts.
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



def known_before(series, when):
    known = series.loc[series.index < when].dropna()
    if known.empty:
        return None
    return float(known.iloc[-1])


def membership_span(item, calendar):
    # An instrument joins after its one-month wait, once a forecast and a
    # prior Portfolio risk unit return both exist. It leaves after its last price.
    forecasts = item["forecast"].dropna()
    positions = item["unit_position"].dropna()
    returns = item["unit_return"].dropna()
    if forecasts.empty or positions.empty or returns.empty:
        return None
    ready = max(item["added_on"], forecasts.index.min(), positions.index.min())
    starts = calendar[(calendar >= ready) & (calendar > returns.index.min())]
    if len(starts) == 0:
        return None
    start = starts.min()
    end = item["frame"].index.max()
    if start > end:
        return None
    return start, end


def scales_for_book(prepared, unit_returns, calendar, fix_volatility):
    by_stub = {item["stub"]: item for item in prepared}
    spans = {}
    for item in prepared:
        span = membership_span(item, calendar)
        if span is not None:
            spans[item["stub"]] = span
    scales = {stub: pd.Series(np.nan, index=calendar) for stub in by_stub}
    regimes = []
    current_names = None
    current_scales = None
    current_start = None
    current_meta = None
    for when in calendar:
        members = [
            by_stub[stub]
            for stub, span in spans.items()
            if span[0] <= when <= span[1]
        ]
        names = tuple(sorted(item["stub"] for item in members))
        if names != current_names:
            if current_names is not None:
                held = calendar[(calendar >= current_start) & (calendar < when)]
                for stub, scale in current_scales.items():
                    scales[stub].loc[held] = scale
                regimes.append(
                    dict(
                        start=str(current_start.date()),
                        end=str(held.max().date()) if len(held) else str(current_start.date()),
                        instruments=len(current_names),
                        members=list(current_names),
                        **current_meta,
                    )
                )
            current_names = names
            current_start = when
            if not names:
                current_scales = {}
                current_meta = dict(
                    active_groups=[],
                    group_shares={},
                    volatility_weight=None,
                    idm_raw=None,
                    idm_used=None,
                    correlation_variance=None,
                )
            else:
                weights, shares, active_groups, vol_weight = weights_for(members, fix_volatility)
                # Correlation and IDM use Portfolio risk unit returns strictly before this date.
                prior = unit_returns.loc[unit_returns.index < when]
                idm, raw_idm, variance = correlation_idm(prior, weights)
                current_scales = {stub: weights[stub] * idm for stub in weights}
                current_meta = dict(
                    active_groups=active_groups,
                    group_shares=shares,
                    volatility_weight=vol_weight,
                    idm_raw=raw_idm,
                    idm_used=idm,
                    correlation_variance=variance,
                )
    if current_names is not None:
        held = calendar[calendar >= current_start]
        for stub, scale in current_scales.items():
            scales[stub].loc[held] = scale
        regimes.append(
            dict(
                start=str(current_start.date()),
                end=str(calendar.max().date()),
                instruments=len(current_names),
                members=list(current_names),
                **current_meta,
            )
        )
    return scales, regimes


def instrument_book_returns(item, scale, through):
    frame = item["frame"].loc[:through]
    scale = scale.reindex(frame.index)
    average = item["unit_position"].reindex(frame.index) * scale
    optimal = item["forecast"].reindex(frame.index) * average / 10.0
    # The buffer stays chronological while the scaled average position changes.
    position = apply_buffer(optimal, average)
    position.loc[position.index < item["added_on"]] = np.nan
    position.loc[scale.isna()] = np.nan
    held = position.dropna()
    if held.empty:
        empty = pd.Series(dtype=float)
        return empty, empty
    first_trade = held.index.min()
    reference_price = known_before(frame["underlying"], first_trade)
    reference_vol = known_before(item["prior_daily_price_vol"].reindex(frame.index), first_trade)
    if reference_price is None or reference_vol is None or reference_vol == 0:
        raise ValueError("No cost reference before the first trade for %s" % item["stub"])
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


def run_book(prepared, unit_returns, calendar, sample_end, fix_volatility):
    scales, regimes = scales_for_book(prepared, unit_returns, calendar, fix_volatility)
    cost_returns = {}
    plain_returns = {}
    for item in prepared:
        with_costs, precost = instrument_book_returns(item, scales[item["stub"]], sample_end)
        if with_costs.dropna().empty:
            continue
        cost_returns[item["stub"]] = with_costs
        plain_returns[item["stub"]] = precost
    if not cost_returns:
        raise ValueError("No instrument produced a return")
    reported = pd.DataFrame(cost_returns).sort_index().sum(axis=1, min_count=1).dropna()
    reported_precost = pd.DataFrame(plain_returns).sort_index().sum(axis=1, min_count=1).dropna()
    reported = reported.loc[reported.index >= calendar.min()]
    reported_precost = reported_precost.reindex(reported.index)
    return reported, reported_precost, regimes


def forecast_before_trade(prepared, trade_date):
    # Rebuild the class forecast from prices strictly before the trade date.
    truncated = []
    for item in prepared:
        frame = item["frame"].loc[item["frame"].index < trade_date]
        if frame.empty:
            continue
        risk = standardDeviation(
            adjusted_price=frame["adjusted"],
            current_price=frame["underlying"],
            use_perc_returns=True,
            annualise_stdev=True,
        )
        copy = dict(item)
        copy["frame"] = frame
        copy["risk"] = risk
        truncated.append(copy)
    if not truncated:
        return {}
    return class_forecasts(truncated)


def check_forecast_causality(prepared, trade_dates, stubs):
    by_stub = {item["stub"]: item for item in prepared}
    for trade_date in trade_dates:
        prior = forecast_before_trade(prepared, trade_date)
        for stub in stubs:
            item = by_stub.get(stub)
            if item is None:
                continue
            used = item["forecast"].loc[:trade_date].dropna()
            if used.empty or trade_date not in item["forecast"].index:
                continue
            rebuilt = prior.get(stub)
            if rebuilt is None or rebuilt.dropna().empty:
                continue
            before = rebuilt.loc[rebuilt.index < trade_date].dropna()
            if before.empty:
                continue
            left = float(item["forecast"].loc[trade_date])
            right = float(before.iloc[-1])
            if not np.isfinite(left) or not np.isfinite(right):
                continue
            if abs(left - right) > 1e-8:
                raise RuntimeError(
                    "Forecast on %s for %s uses data on or after the trade date: %.8f vs %.8f"
                    % (trade_date.date(), stub, left, right)
                )


def write_run(prepared, unit_returns, prices, skipped, sample_start, sample_end, label, fix_volatility, vol_stem, vol_text):
    calendar = prices.index[(prices.index >= sample_start) & (prices.index <= sample_end)]
    reported, reported_precost, regimes = run_book(
        prepared, unit_returns, calendar, sample_end, fix_volatility
    )
    daily = stats_row(reported)
    monthly = stats_row(reported, MONTH)
    precost = stats_row(reported_precost.dropna())
    stem = "jumbo_%s_%s" % (label, vol_stem)

    rows = []
    for regime in regimes:
        if regime["instruments"] == 0:
            continue
        rows.append(
            dict(
                start=regime["start"],
                end=regime["end"],
                instruments=regime["instruments"],
                volatility_weight=regime["volatility_weight"],
                idm_raw=regime["idm_raw"],
                idm_used=regime["idm_used"],
                active_groups=";".join(regime["active_groups"]),
            )
        )
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, stem + "_regimes.csv"), index=False)
    reported.rename("perc_return").to_csv(os.path.join(OUT_DIR, stem + "_returns.csv"))

    traded = sorted(
        {
            stub
            for regime in regimes
            for stub in regime["members"]
        }
    )
    summary = dict(
        strategy="Asset-class normalised price, jumbo portfolio, one book from 1970 through the latest price",
        method=(
            "Asset-class normalised price follows the asset-class trend. The asset-class price is "
            "the cumulative average normalised price of the handcraft group. The "
            "forecast is an equal mix of EWMAC speeds 2, 4, 8, 16, 32, and 64 on "
            "that price, divided by the instrument's own daily price volatility, "
            "multiplied by 1.26, and capped at +/-20. Profits use the adjusted "
            "futures price. The position is that forecast times the Portfolio risk "
            "position, divided by 10. A 10% no-trade buffer then holds the last "
            "trade while the optimal position stays inside the band. Risk, FX, "
            "the normalised price, the asset-class price, and each rule used on a "
            "date come from data before that date. Grouped handcraft weights, the "
            "correlation of Portfolio risk unit returns, and IDM are estimated from "
            "returns before the date the active set changes, then held until the "
            "next change. Costs use the price and volatility known before the "
            "instrument's first trade in this book, and the volatility known "
            "before the trade. The reported figures are the after-cost stats of "
            "this one book."
        ),
        expanding_window=False,
        fix_volatility_class=fix_volatility,
        volatility_class=vol_text,
        volatility_weight_rule=(
            "5.4% when the volatility class is active"
            if fix_volatility
            else "equal share of each active asset class, including volatility"
        ),
        requested_start=str(sample_start.date()),
        requested_end="latest",
        latest_price=str(sample_end.date()),
        data_start=str(prices.index.min().date()),
        data_end=str(prices.index.max().date()),
        book_start=str(reported.index.min().date()),
        book_end=str(reported.index.max().date()),
        book_rows=int(reported.shape[0]),
        instruments_loaded=len(prepared),
        instruments_traded=len(traded),
        regime_count=len(rows),
        skipped=skipped,
        capital=base.CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        idm_cap=base.IDM_CAP,
        costs="jumbo instrument config cash cost, scaled by prior price volatility; no roll costs",
        data_notes=[
            "Jumbo prices start on 1975-04-01. The requested 1970 start begins there.",
            "sp500_micro uses private/merged_prices/merged/sp500.csv and sp500_carry.csv because the root S&P files start in 2019.",
            "The asset-class price uses the handcraft group. An instrument joins that price once its own prices exist.",
            "us2, us5, us10, eurostx, vix1, and gas come from the root CSVs. vix uses shipped vix1.",
            "FX files end on 2024-03-29. Later non-USD dates hold the last available FX rate.",
            "An instrument trades once its one-month wait has finished, its forecast exists, and a Portfolio risk unit return is already known.",
            "The book runs through the latest price, including the unfinished 2026 year.",
            "Instruments without a usable carry file stay out, matching the earlier Asset-class normalised price jumbo book.",
        ],
        stats_natural=daily,
        stats_monthly=monthly,
        stats_natural_precost=precost,
        regimes=regimes,
    )
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    last = rows[-1] if rows else None
    lines = [
        "Asset-class normalised price jumbo, one book, %s" % vol_text,
        "================================",
        "Requested window: %s through latest, %s." % (sample_start.date(), sample_end.date()),
        "Jumbo portfolio dates %s -> %s. The sample starts on the requested date, or on the first price if prices begin later."
        % (prices.index.min().date(), prices.index.max().date()),
        "Loaded %d instruments. Traded %d. Skipped %d." % (len(prepared), len(traded), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM capped at %.1f."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, base.IDM_CAP),
        (
            "Volatility class fixed at 5.4% when that class is active. The other active classes share the rest equally."
            if fix_volatility
            else "Each active asset class, including volatility, gets an equal share."
        ),
        "Inside a class, similar groups share equally, and instruments share their group equally.",
        "EWMAC 2, 4, 8, 16, 32, and 64 on the asset-class normalised price, divided by the instrument's own daily volatility. FDM 1.26, cap +/-20, times the position divided by 10, then a 10% no-trade buffer. Profits use the adjusted price. Costs included, rolls excluded.",
        "Risk, FX, the normalised price, the asset-class price, and each rule used on a date are measured before that date.",
        "Weights, correlation, and IDM use Portfolio risk returns before the date the active set changes, then stay until the next change.",
        "Book returns: %d, %s -> %s."
        % (reported.shape[0], reported.index.min().date(), reported.index.max().date()),
        "Membership changes: %d." % len(rows),
        "The figures below are the after-cost stats of this one book.",
        "",
        "Stats (natural / daily):",
    ]
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, daily[key]))
    lines.append("")
    lines.append("Stats (monthly):")
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, monthly[key]))
    lines.append("")
    lines.append(
        "Before costs daily: Sharpe=%.6f, ann_mean=%.6f, ann_std=%.6f"
        % (precost["sharpe_ratio"], precost["ann_mean"], precost["ann_std"])
    )
    if last is not None:
        vol = last["volatility_weight"]
        vol_row = "none" if vol is None else "%.4f" % vol
        lines.append("")
        lines.append(
            "Last membership from %s: instruments %d, vol weight %s, IDM %.3f."
            % (last["start"], last["instruments"], vol_row, last["idm_used"])
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)
    return summary


def main():
    instruments, skipped = load_book()
    fx_cache = {}
    prepared = []
    unit_skipped = []
    unit_returns = {}
    ready_items = []
    for item in instruments:
        ready = prepare_instrument(item, fx_cache)
        if ready["unit_position"].dropna().empty or ready["unit_return"].dropna().empty:
            unit_skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        ready_items.append(ready)
    # The forecast on each date uses prices and volatility through that date.
    # Shift it so the position set on a date uses only the previous date.
    forecasts = class_forecasts(ready_items)
    for ready in ready_items:
        ready["forecast"] = forecasts[ready["stub"]].reindex(ready["frame"].index).shift(1)
        if ready["forecast"].dropna().empty:
            unit_skipped.append(
                dict(
                    market_code=ready["market_code"],
                    name=ready["name"],
                    reason="combined forecast produced no values",
                )
            )
            continue
        unit_returns[ready["stub"]] = ready["unit_return"]
        prepared.append(ready)
    skipped = skipped + unit_skipped
    returns = pd.DataFrame(unit_returns).sort_index()
    price_index = prepared[0]["frame"].index
    for item in prepared[1:]:
        price_index = price_index.union(item["frame"].index)
    prices = pd.DataFrame(index=price_index.sort_values())
    sample_end = prices.index.max()

    check_dates = []
    for stub in ("sp500_micro", "us10", "vix"):
        match = [item for item in prepared if item["stub"] == stub]
        if not match:
            continue
        forecast = match[0]["forecast"].dropna()
        if forecast.empty:
            continue
        check_dates.append(forecast.index[len(forecast) // 2])
        check_dates.append(forecast.index[-1])
    check_forecast_causality(prepared, check_dates, ("sp500_micro", "us10", "vix"))

    for sample_start, label in SAMPLES:
        sample_start = pd.Timestamp(sample_start)
        for fix_volatility, vol_stem, vol_text in VOL_MODES:
            write_run(
                prepared,
                returns,
                prices,
                skipped,
                sample_start,
                sample_end,
                label,
                fix_volatility,
                vol_stem,
                vol_text,
            )


if __name__ == "__main__":
    main()
