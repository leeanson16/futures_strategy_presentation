"""
Value saved as the 60% trend, 35% carry, and 5% value book on my
portfolio, as one book from 1970 through the latest price. There is no
expanding window.

My portfolio is the jumbo markets plus Euribor, SONIA, Gilt, the Canadian
and Australian 10-year bonds, FTSE 100, Hang Seng, SPI 200, Sugar No. 11,
Cotton No. 2, MSCI EM, and Dutch TTF gas. SOFR is already in jumbo.

Trend is the cost-filtered EWMAC speeds, split equally. Carry is the
cost-filtered spans 5, 20, 60, and 120, split equally. Value is five-year
mean reversion inside the handcraft group, smoothed over 32 days, times
7.27, and capped at +/-20. A style that is empty leaves its share with the
styles that remain. The mix is multiplied by the forecast diversification
multiplier for the number of rules kept, then capped at +/-20. The position
is that forecast times the Portfolio risk position, divided by 10, then a 10%
no-trade buffer.

Weights come from the portfolio handcraft of Portfolio risk unit returns. Those
handcrafted weights are kept, so the volatility class weight is the sum of
the volatility instrument weights. Volatility is not fixed at 5.4%.

Risk, FX, each rule, the cost screen, and rolls per year used on a date come
from data before that date. Weights, correlation, and IDM are estimated from
Portfolio risk unit returns before the date the active set changes, then held
until the next change. IDM is 1 / sqrt(w' C w), capped at 2.5. Capital is
50,000,000 and the risk target is 20%. Rolls are excluded.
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
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))

import performance_stats
from performance_stats import BUSINESS_DAYS_IN_YEAR, MONTH, calculate_perc_returns, calculate_stats

# Capture the book function before later imports replace it.
_TRUE_SUM_AT_FREQUENCY = performance_stats.sum_at_frequency
from variable_risk import standardDeviation
from portfolio_handcrafting import correlationEstimate, handcraftPortfolio
from static_instrument_selection import div_multiplier_from_np
from forecast_strength import calculate_forecast_for_ewmac
from buffering import apply_buffer_single_period
from carry import calculate_forecast_for_carry
from combined import get_fdm
from normalised_price import calculate_normalised_price
from relative_price import relative_price_for_instrument
import expanding_corr
import expanding_later
import run_jumbo_handcraft as base

base.SAMPLE_END = pd.Timestamp("2026-12-31")


def _sum_at_frequency(perc_return, at_frequency=performance_stats.NATURAL):
    # Pandas no longer accepts the "1M" offset. Month-end is the same bucket.
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return _TRUE_SUM_AT_FREQUENCY(perc_return, at_frequency=at_frequency)


def use_month_end_frequency():
    # Later imports install their own month patch. Point stats back at this one.
    performance_stats.sum_at_frequency = _sum_at_frequency

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STEM = "my_portfolio_1970_latest_trend60_carry35_value5"
COST_BUDGET = 0.15
EWMAC_TURNOVER = ((2, 98.5), (4, 50.2), (8, 25.4), (16, 13.2), (32, 7.6), (64, 5.2))
CARRY_TURNOVER = ((5, 5.75), (20, 3.12), (60, 1.82), (120, 1.22))
TREND_WEIGHT = 0.60
CARRY_WEIGHT = 0.35
VALUE_WEIGHT = 0.05
HORIZON_YEARS = 5
SMOOTH_SPAN = 32
VALUE_SCALAR = 7.27
DEFAULT_ROLLS = 4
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


def stats_row(series, at_frequency=performance_stats.NATURAL):
    # The quantile functions write NaN back into the series they are given.
    clean = series.copy()
    return {key: float(value) for key, value in calculate_stats(clean, at_frequency).items()}


def carry_on_price_dates(carry, index):
    # Carry dates that are not price dates stay out. Missing price dates stay missing,
    # and the annualised carry is forward filled inside the carry forecast.
    return carry.reindex(index)


def rolls_before_each_date(carry, index):
    # A roll on a date is known only after that date, so the count is shifted.
    if carry is None or "PRICE_CONTRACT" not in carry.columns:
        return pd.Series(DEFAULT_ROLLS, index=index)
    contract = pd.to_numeric(carry["PRICE_CONTRACT"], errors="coerce").reindex(index).ffill()
    month_id = contract.dropna().astype("int64") // 100
    changed = month_id.ne(month_id.shift())
    if len(changed):
        changed.iloc[0] = False
    known = changed.reindex(index).fillna(False).shift(1).fillna(False)
    rolls = []
    yearly = {}
    running = 0
    current_year = None
    first_year = None
    for stamp, flag in known.items():
        year = stamp.year
        if current_year is None:
            current_year = year
            first_year = year
        if year != current_year:
            yearly[current_year] = running
            running = 0
            current_year = year
        running += int(bool(flag))
        if stamp < pd.Timestamp("%d-01-01" % (first_year + 1)):
            rolls.append(DEFAULT_ROLLS)
            continue
        counts = list(yearly.values()) + [running]
        measured = int(round(float(np.median(counts))))
        rolls.append(min(12, max(1, measured)))
    return pd.Series(rolls, index=index)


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
    carry = carry_on_price_dates(item["carry"], frame.index)
    item = dict(item)
    item["risk"] = instrument_risk
    item["fx"] = fx
    item["added_on"] = add_on
    item["unit_position"] = unit_position
    item["carry"] = carry
    item["rolls"] = rolls_before_each_date(carry, frame.index)
    item["prior_daily_price_vol"] = instrument_risk.daily_risk_price_terms().shift(1)
    item["unit_return"] = unit_return
    return item


def value_forecasts(prepared):
    # Relative price inside the handcraft group, then five-year mean reversion.
    normalised = {}
    groupings = {}
    for item in prepared:
        normalised[item["stub"]] = calculate_normalised_price(
            adjusted_price=item["frame"]["adjusted"],
            instrument_risk=item["risk"],
        )
        groupings.setdefault(item["group"], []).append(item["stub"])
    horizon_days = int(BUSINESS_DAYS_IN_YEAR * HORIZON_YEARS)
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
            outperformance = (relative_price - relative_price.shift(horizon_days)) / float(
                horizon_days
            )
            smoothed = (-outperformance).ewm(span=SMOOTH_SPAN, min_periods=1).mean()
            forecasts[stub] = (smoothed * VALUE_SCALAR).clip(-20, 20)
    return forecasts


def combined_forecast(item, value):
    # Each rule and the cost screen on a date use data before that date.
    frame = item["frame"]
    instrument_risk = item["risk"]
    ewmac = pd.concat(
        [
            calculate_forecast_for_ewmac(
                adjusted_price=frame["adjusted"],
                stdev_ann_perc=instrument_risk,
                fast_span=span,
            )
            .reindex(frame.index)
            .shift(1)
            for span, _turnover in EWMAC_TURNOVER
        ],
        axis=1,
    )
    ewmac.columns = [span for span, _turnover in EWMAC_TURNOVER]
    carry_forecasts = pd.concat(
        [
            calculate_forecast_for_carry(
                stdev_ann_perc=instrument_risk,
                carry_price=item["carry"],
                span=span,
            )
            .reindex(frame.index)
            .shift(1)
            for span, _turnover in CARRY_TURNOVER
        ],
        axis=1,
    )
    carry_forecasts.columns = [span for span, _turnover in CARRY_TURNOVER]
    value = value.reindex(frame.index).shift(1)
    prior_price = frame["underlying"].shift(1)
    prior_vol = instrument_risk.shift(1)
    cash_cost = (
        item["per_block"]
        + item["percentage"] * prior_price * item["multiplier"]
        + item["per_trade"]
    )
    annual_risk = prior_price * item["multiplier"] * prior_vol
    sr_cost = cash_cost / annual_risk
    # Holding cost counts the close and the open of each roll.
    max_turnover = (COST_BUDGET - sr_cost * item["rolls"] * 2) / sr_cost
    ewmac_kept = pd.DataFrame(
        {span: max_turnover > turnover for span, turnover in EWMAC_TURNOVER},
        index=frame.index,
    )
    carry_kept = pd.DataFrame(
        {span: max_turnover > turnover for span, turnover in CARRY_TURNOVER},
        index=frame.index,
    )
    invalid = ~np.isfinite(sr_cost) | (sr_cost <= 0) | ~np.isfinite(max_turnover)
    ewmac_kept.loc[invalid] = False
    carry_kept.loc[invalid] = False
    ewmac_count = ewmac_kept.sum(axis=1)
    carry_count = carry_kept.sum(axis=1)
    value_on = value.notna()
    trend_on = ewmac_count > 0
    carry_on = carry_count > 0
    total = (
        trend_on.astype(float) * TREND_WEIGHT
        + carry_on.astype(float) * CARRY_WEIGHT
        + value_on.astype(float) * VALUE_WEIGHT
    )
    safe_total = total.replace(0.0, np.nan)
    trend_share = (TREND_WEIGHT / safe_total).where(trend_on, 0.0).fillna(0.0)
    carry_share = (CARRY_WEIGHT / safe_total).where(carry_on, 0.0).fillna(0.0)
    value_share = (VALUE_WEIGHT / safe_total).where(value_on, 0.0).fillna(0.0)
    # A missing kept forecast leaves the date out. Sum skips NaN, so the gap is marked separately.
    missing = (ewmac_kept & ewmac.isna()).any(axis=1) | (carry_kept & carry_forecasts.isna()).any(axis=1)
    ewmac_part = ewmac.where(ewmac_kept).sum(axis=1) * trend_share / ewmac_count.replace(0, np.nan)
    carry_part = carry_forecasts.where(carry_kept).sum(axis=1) * carry_share / carry_count.replace(0, np.nan)
    raw = ewmac_part.fillna(0.0) + carry_part.fillna(0.0) + (value * value_share).fillna(0.0)
    rule_count = ewmac_count + carry_count + value_on.astype(int)
    fdm = rule_count.map(lambda rules: get_fdm(int(rules)) if rules else np.nan)
    combined = (raw * fdm).clip(-20, 20)
    combined.loc[total <= 0] = np.nan
    any_forecast = ewmac.notna().any(axis=1) | carry_forecasts.notna().any(axis=1) | value.notna()
    combined.loc[(total <= 0) & any_forecast] = 0.0
    combined.loc[missing] = np.nan
    return combined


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


def correlation_matrix(unit_returns, names):
    sample = unit_returns.reindex(columns=names)
    corr = sample.corr().reindex(index=names, columns=names)
    corr_values = np.array(corr.fillna(0.0).values, dtype=float, copy=True)
    np.fill_diagonal(corr_values, 1.0)
    return corr_values


def weights_for(prepared, prior_returns):
    names = [item["stub"] for item in prepared]
    corr_values = correlation_matrix(prior_returns, names)
    corr_frame = pd.DataFrame(corr_values, index=names, columns=names)
    handcrafted = handcraftPortfolio(correlationEstimate(corr_frame)).weights()
    weights = {name: float(handcrafted[name]) for name in names}
    by_group = {}
    for item in prepared:
        by_group[item["group"]] = by_group.get(item["group"], 0.0) + weights[item["stub"]]
    vol_names = [
        item["stub"] for item in prepared if item["group"] == base.VOLATILITY_GROUP
    ]
    vol_weight = None
    if vol_names:
        vol_weight = float(sum(weights[name] for name in vol_names))
    return weights, by_group, list(by_group), vol_weight, corr_values


def correlation_idm(weights, corr_values):
    names = list(weights)
    weight_vector = np.array([weights[name] for name in names], dtype=float)
    variance = float(weight_vector.dot(corr_values).dot(weight_vector))
    if variance <= 0 or len(names) == 1:
        raw_idm = 1.0 if len(names) == 1 else base.IDM_CAP
    else:
        raw_idm = float(div_multiplier_from_np(weight_vector, corr_values))
    idm = min(raw_idm, base.IDM_CAP)
    return idm, raw_idm, variance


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


def scales_for_book(prepared, unit_returns, calendar):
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
                    weights={},
                )
            else:
                # Weights, correlation, and IDM use Portfolio risk unit returns strictly before this date.
                prior = unit_returns.loc[unit_returns.index < when]
                if prior.reindex(columns=list(names)).dropna(how="all").empty:
                    current_scales = {}
                    current_meta = dict(
                        active_groups=[],
                        group_shares={},
                        volatility_weight=None,
                        idm_raw=None,
                        idm_used=None,
                        correlation_variance=None,
                        weights={},
                    )
                else:
                    weights, shares, active_groups, vol_weight, corr_values = weights_for(
                        members, prior
                    )
                    idm, raw_idm, variance = correlation_idm(weights, corr_values)
                    current_scales = {stub: weights[stub] * idm for stub in weights}
                    current_meta = dict(
                        active_groups=active_groups,
                        group_shares=shares,
                        volatility_weight=vol_weight,
                        idm_raw=raw_idm,
                        idm_used=idm,
                        correlation_variance=variance,
                        weights=weights,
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


def run_book(prepared, unit_returns, calendar, sample_end):
    scales, regimes = scales_for_book(prepared, unit_returns, calendar)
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
    use_month_end_frequency()
    return reported, reported_precost, regimes


def write_run(prepared, unit_returns, prices, skipped, sample_start, sample_end):
    calendar = prices.index[(prices.index >= sample_start) & (prices.index <= sample_end)]
    reported, reported_precost, regimes = run_book(
        prepared, unit_returns, calendar, sample_end
    )
    daily = stats_row(reported)
    monthly = stats_row(reported, MONTH)
    precost = stats_row(reported_precost.dropna())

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
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, STEM + "_regimes.csv"), index=False)
    reported.rename("perc_return").to_csv(os.path.join(OUT_DIR, STEM + "_returns.csv"))

    traded = sorted({stub for regime in regimes for stub in regime["members"]})
    summary = dict(
        strategy="Value, my portfolio, one book, 60% trend, 35% carry, and 5% value",
        method=(
            "Trend is the cost-filtered EWMAC speeds. Carry is the cost-filtered "
            "spans 5, 20, 60, and 120. Value is five-year mean reversion inside "
            "the handcraft group. The mix is 60% trend, 35% carry, and 5% value, "
            "renormalised when a style is missing, multiplied by the forecast "
            "diversification multiplier, and capped at +/-20. Risk, FX, each rule, "
            "the cost screen, and rolls per year used on a date come from data "
            "before that date. Weights come from the portfolio handcraft of "
            "Portfolio risk unit returns before the date the active set changes. The "
            "handcrafted weights are kept, so volatility is not fixed at 5.4%."
        ),
        expanding_window=False,
        weighting="correlation handcraft of Portfolio risk unit returns",
        volatility_weight_rule="handcrafted weights are kept; volatility is not fixed at 5.4%",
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
        costs="jumbo instrument config cash cost for jumbo markets; added-market cash cost is copied spread times multiplier plus commission; both scaled by prior price volatility; no roll costs",
        data_notes=[
            "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
            "sp500_micro uses private/merged_prices/merged/sp500.csv because the root S&P file starts in 2019.",
            "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
            "The cost screen uses the cash cost, price, and volatility known before the trade. Rolls per year use contract changes known before the trade.",
            "Value joins the mix once five years of relative price exist. Before that, trend and carry share the forecast.",
            "The book runs through the latest price, including the unfinished 2026 year.",
        ],
        stats_natural=daily,
        stats_monthly=monthly,
        stats_natural_precost=precost,
        regimes=regimes,
    )
    with open(os.path.join(OUT_DIR, STEM + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    broad = None
    for row in rows:
        if broad is None or row["instruments"] >= broad["instruments"]:
            broad = row
    last_broad = None
    if broad is not None:
        wide = [row for row in rows if row["instruments"] >= max(1, broad["instruments"] - 10)]
        last_broad = wide[-1] if wide else broad
    last = rows[-1] if rows else None
    lines = [
        "Value my portfolio, one book, 60% trend, 35% carry, and 5% value",
        "====================================================================",
        "Requested window: %s through latest, %s." % (sample_start.date(), sample_end.date()),
        "My portfolio dates %s -> %s." % (prices.index.min().date(), prices.index.max().date()),
        "Loaded %d instruments. Traded %d. Skipped %d." % (len(prepared), len(traded), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM capped at %.1f."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, base.IDM_CAP),
        "The handcrafted weights are kept. When the volatility class is active, its weight is the sum of the handcrafted weights of the volatility instruments.",
        "Weights come from the correlation of Portfolio risk unit returns before the date the active set changes.",
        "Trend 60%, carry 35%, value 5%. Cost-filtered EWMAC and carry rules, value smoothed over 32 days, times 7.27, mix capped at +/-20, times the position divided by 10, then a 10% no-trade buffer. Costs included, rolls excluded.",
        "Risk, FX, each rule, the cost screen, and rolls per year used on a date are measured before that date.",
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
    if last_broad is not None:
        vol = last_broad["volatility_weight"]
        vol_row = "none" if vol is None else "%.4f" % vol
        lines.append("")
        lines.append(
            "Last broad membership %s to %s: instruments %d, vol weight %s, IDM %.3f."
            % (
                last_broad["start"],
                last_broad["end"],
                last_broad["instruments"],
                vol_row,
                last_broad["idm_used"],
            )
        )
        lines.append(
            "Later dates keep only markets whose prices continue. The last price is %s."
            % sample_end.date()
        )
    if skipped:
        lines.append("")
        lines.append("Skipped:")
        for item in skipped:
            lines.append("  %s %s: %s" % (item["market_code"], item["name"], item["reason"]))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, STEM + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)
    return summary


def main():
    _book, instruments, skipped = expanding_later.load_costed_book(True)
    fx_cache = {}
    ready_items = []
    unit_skipped = []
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
    values = value_forecasts(ready_items)
    prepared = []
    unit_returns = {}
    for index, ready in enumerate(ready_items, start=1):
        print("Forecast %d of %d: %s" % (index, len(ready_items), ready["stub"]), flush=True)
        ready["forecast"] = combined_forecast(ready, values[ready["stub"]])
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
    write_run(
        prepared,
        returns,
        prices,
        skipped,
        pd.Timestamp("1970-01-01"),
        prices.index.max(),
    )


if __name__ == "__main__":
    main()
