"""
Safer mean reversion with the book hourly limit orders and the two overlays.

A market is dropped when its maximum turnover is below 45. Maximum turnover
is [0.15 - (cost per trade x rolls per year)] / cost per trade, the same
figures already saved for the jumbo set. Of the markets that pass, only
S&P 500 micro, US 10-year, and US 2-year have hourly prices in this
repository. Those files start in October 2013. The run uses them from
2013-01-01 through 2021-12-31.

Execution is the safer mean reversion hourly system. Equilibrium is an exponentially
weighted average of the daily adjusted price with centre of mass 5. The
unclipped forecast is 9.3 times (equilibrium minus the hourly price) divided
by the daily price standard deviation. It is set to zero when its sign
disagrees with daily EWMAC 16, then multiplied by the risk regime volatility
attenuation. A held position that fights EWMAC 16 is closed with a market
order. A gap of more than one contract is a market order and pays the full
bid-ask spread. Otherwise a one-contract buy limit and a one-contract sell
limit rest at the overlay-adjusted price, rounded to the tick. Commission is
the chapter's cash commission. The spread is in the fill price. Roll costs
are not charged.

Weights are the portfolio risk grouped handcraft on the markets that actually
trade. No volatility market has an hourly file, so the 5.4% volatility weight
is not applied. Capital is $50,000,000 and the risk target is 20%. The
instrument diversification multiplier is capped at 2.5.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.use = lambda *args, **kwargs: None

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/private/portfolio_risk")

import trading_costs
import mean_reversion
import safer_mean_reversion
from book_stats import BUSINESS_DAYS_IN_YEAR, calculate_stats
from forecast_strength import calculate_forecast_for_ewmac
from risk_regime import get_attenuation
from variable_risk import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
)
from static_instrument_selection import div_multiplier_from_np
from scipy.stats import linregress
import run_jumbo_grouped_handcraft as grouped
import run_jumbo_handcraft as base


def _deflated_costs(stddev_series, cost_per_contract):
    # The last point is a position in the series, not a date label.
    stdev_daily_price = stddev_series.daily_risk_price_terms()
    final_stdev = stdev_daily_price.iloc[-1]
    cost_deflator = stdev_daily_price / final_stdev
    return cost_per_contract * cost_deflator


trading_costs.calculate_deflated_costs = _deflated_costs


def fast_row_before(series, relevant_date):
    # Same rule as get_row_of_series_before_date: the last point strictly before the date.
    position = series.index.searchsorted(relevant_date, side="left") - 1
    if position < 0:
        return np.nan
    return series.values[position]


mean_reversion.get_row_of_series_before_date = fast_row_before
safer_mean_reversion.get_row_of_series_before_date = fast_row_before
safer_mean_reversion.ewmac_dict = {}
safer_mean_reversion.atten_dict = {}

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STATS_PATH = os.path.join(
    base.ROOT, "private/multiple_moving_averages/jumbo_grouped_instrument_stats.csv"
)
SAMPLE_START = pd.Timestamp("2013-01-01")
TURNOVER_FLOOR = 45.0
# Mean reversion tick, bid-ask, and commission for the three shipped hourly markets.
# The S&P hourly file is the micro contract (multiplier 5).
HOURLY_FILES = {
    "sp500_micro": os.path.join(base.ROOT, "sp500_hourly.csv"),
    "us10": os.path.join(base.ROOT, "us10_hourly.csv"),
    "us2": os.path.join(base.ROOT, "us2_hourly.csv"),
}
TICK_SIZE = {
    "sp500_micro": 0.25,
    "us10": 1.0 / 64.0,
    "us2": (1.0 / 8.0) * (1.0 / 32.0),
}
BID_ASK_SPREAD = {
    "sp500_micro": 0.25,
    "us10": 1.0 / 64.0,
    "us2": (1.0 / 8.0) * (1.0 / 32.0),
}
COMMISSION = {
    "sp500_micro": 0.6,
    "us10": 1.51,
    "us2": 1.51,
}

FILL_COUNTS = {"market": 0, "limit": 0, "market_contracts": 0, "limit_contracts": 0}


def _count_market(order, current_price, fill_date, bid_ask_spread):
    trade = mean_reversion.Trade(
        qty=order.qty,
        fill_date=fill_date,
        current_price=current_price
        + (bid_ask_spread if order.qty > 0 else -bid_ask_spread if order.qty < 0 else 0.0),
    )
    if order.qty == 0:
        trade = mean_reversion.Trade(qty=0, fill_date=fill_date, current_price=current_price)
    if trade.filled:
        FILL_COUNTS["market"] += 1
        FILL_COUNTS["market_contracts"] += abs(trade.qty)
    return trade


def _count_limit(order, fill_date, current_price):
    if order.qty > 0 and current_price > order.limit_price:
        return mean_reversion.Trade(qty=0, fill_date=fill_date, current_price=current_price)
    if order.qty < 0 and current_price < order.limit_price:
        return mean_reversion.Trade(qty=0, fill_date=fill_date, current_price=current_price)
    trade = mean_reversion.Trade(
        current_price=order.limit_price, qty=order.qty, fill_date=fill_date
    )
    if trade.filled:
        FILL_COUNTS["limit"] += 1
        FILL_COUNTS["limit_contracts"] += abs(trade.qty)
    return trade


mean_reversion.fill_market_order = _count_market
mean_reversion.fill_limit_order = _count_limit


def _fill_list_of_orders(list_of_orders, fill_date, current_price, bid_ask_spread):
    # The chapter raises if a buy limit and a sell limit both fill. At this
    # capital the one-contract price gap is smaller than the tick, so the two
    # limits round to the same price and the touch prints there. Those two
    # fills net to zero, so the position is left unchanged.
    filled = [
        mean_reversion.fill_order(
            order,
            current_price=current_price,
            fill_date=fill_date,
            bid_ask_spread=bid_ask_spread,
        )
        for order in list_of_orders
    ]
    filled = [trade for trade in filled if trade.filled]
    if len(filled) == 0:
        return mean_reversion.Trade(qty=0, fill_date=fill_date, current_price=current_price)
    if len(filled) == 1:
        return filled[0]
    if len(filled) == 2 and filled[0].qty + filled[1].qty == 0:
        return mean_reversion.Trade(qty=0, fill_date=fill_date, current_price=current_price)
    raise Exception("Impossible for multiple trades to be filled at a given level!")


mean_reversion.fill_list_of_orders = _fill_list_of_orders


def orders_with_overlays(
    current_position,
    current_equilibrium,
    current_hourly_stdev_price,
    current_price,
    current_average_position,
    tick_size,
    instrument_code,
    relevant_date,
):
    # The chapter order function assumes the daily overlay and the hourly price are already known.
    inputs = [
        current_equilibrium,
        current_hourly_stdev_price,
        current_price,
        current_average_position,
    ]
    if not all(np.isfinite(value) for value in inputs) or current_average_position == 0:
        return mean_reversion.ListOfOrders([])
    ewmac_sign = safer_mean_reversion.current_ewmac_sign(instrument_code, relevant_date)
    attenuation = safer_mean_reversion.current_vol_atten(instrument_code, relevant_date)
    if not np.isfinite(ewmac_sign) or not np.isfinite(attenuation) or attenuation == 0:
        return mean_reversion.ListOfOrders([])
    return safer_mean_reversion.required_orders_for_mr_system_with_overlays(
        current_position=current_position,
        current_equilibrium=current_equilibrium,
        current_hourly_stdev_price=current_hourly_stdev_price,
        current_price=current_price,
        current_average_position=current_average_position,
        tick_size=tick_size,
        instrument_code=instrument_code,
        relevant_date=relevant_date,
    )


def read_hourly(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    price = pd.to_numeric(frame["price"], errors="coerce").dropna()
    price = price.loc[: base.SAMPLE_END]
    price = price[price.index >= SAMPLE_START]
    return price


def to_business_days(perc):
    perc = perc.replace([np.inf, -np.inf], np.nan).dropna()
    if perc.empty:
        return perc
    daily = perc.groupby(perc.index.normalize()).sum()
    daily = daily.asfreq("B").fillna(0.0)
    daily = daily[(daily.index >= SAMPLE_START) & (daily.index <= base.SAMPLE_END)]
    return daily


def main():
    screen = pd.read_csv(STATS_PATH)
    skipped = []
    selected = []
    for _, row in screen.iterrows():
        max_turnover = float(row.max_turnover) if pd.notna(row.max_turnover) else np.nan
        if not np.isfinite(max_turnover) or max_turnover < TURNOVER_FLOOR:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row["name"],
                    stub=row.stub,
                    max_turnover=None if not np.isfinite(max_turnover) else max_turnover,
                    reason="maximum turnover %.2f is below 45"
                    % max_turnover
                    if np.isfinite(max_turnover)
                    else "maximum turnover is not finite",
                )
            )
            continue
        hourly_path = HOURLY_FILES.get(row.stub)
        if hourly_path is None or not os.path.exists(hourly_path):
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row["name"],
                    stub=row.stub,
                    max_turnover=max_turnover,
                    reason="passes the turnover screen but this repository has no hourly price file",
                )
            )
            continue
        selected.append(row)

    fx_cache = {}
    prepared = []
    sub_returns = {}
    for row in selected:
        stub = row.stub
        path, source = base.resolve_price_path(stub)
        frame = base.read_price_csv(path)
        mapping = pd.read_csv(base.MAPPING)
        mapped = mapping[mapping.afts_stub == stub].iloc[0]
        item = dict(
            stub=stub,
            market_code=row.market_code,
            name=row["name"],
            currency=str(mapped.currency).lower(),
            multiplier=float(mapped.multiplier),
            frame=frame,
            group=row.group,
            max_turnover=float(row.max_turnover),
            source=source,
            hourly=read_hourly(HOURLY_FILES[stub]),
        )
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
            adjusted_price=frame["adjusted"],
            multiplier=item["multiplier"],
            fx_series=fx,
            capital_required=base.CAPITAL,
        )
        item["risk"] = risk
        item["fx"] = fx
        prepared.append(item)
        sub_returns[stub] = perc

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

    by_group = {}
    for item in prepared:
        by_group.setdefault(item["group"], []).append(item)
    active_groups = list(by_group.keys())
    group_shares = base.group_risk_shares(active_groups)
    weights = {}
    for group in active_groups:
        members = by_group[group]
        subgroups = {}
        for item in members:
            subgroups.setdefault(item["subgroup"], []).append(item["stub"])
        subgroup_risk = group_shares[group] / len(subgroups)
        for subgroup_names in subgroups.values():
            instrument_weight = subgroup_risk / len(subgroup_names)
            for name in subgroup_names:
                weights[name] = instrument_weight

    ordered = [item["stub"] for item in prepared]
    weight_vector = np.array([weights[name] for name in ordered], dtype=float)
    raw_idm = float(div_multiplier_from_np(weight_vector, corr_frame.loc[ordered, ordered].values))
    idm = min(raw_idm, base.IDM_CAP)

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
        safer_mean_reversion.ewmac_dict[name] = calculate_forecast_for_ewmac(
            adjusted_price=item["frame"]["adjusted"],
            stdev_ann_perc=item["risk"],
            fast_span=16,
        )
        safer_mean_reversion.atten_dict[name] = get_attenuation(item["risk"])
        trades = mean_reversion.generate_list_of_mr_trades_for_instrument(
            adjusted_daily_prices=item["frame"]["adjusted"],
            current_daily_prices=item["frame"]["underlying"],
            adjusted_hourly_prices=item["hourly"],
            daily_stdev=item["risk"],
            average_position_daily=average_position,
            tick_size=TICK_SIZE[name],
            bid_ask_spread=BID_ASK_SPREAD[name],
            trade_calculation_function=orders_with_overlays,
            instrument_code=name,
        )
        perc = mean_reversion.calculate_perc_returns_from_trade_list(
            list_of_trades=trades,
            capital=base.CAPITAL,
            fx_series=item["fx"],
            commission_per_contract=COMMISSION[name],
            current_price_series=item["frame"]["underlying"],
            multiplier=item["multiplier"],
            daily_stdev=item["risk"],
        )
        trade_qty = pd.Series([trade.qty for trade in trades], index=[trade.fill_date for trade in trades])
        trade_price = pd.Series(
            [trade.current_price for trade in trades], index=[trade.fill_date for trade in trades]
        )
        position_series = trade_qty.cumsum()
        precost = calculate_perc_returns(
            position_contracts_held=position_series,
            adjusted_price=trade_price,
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
        daily = to_business_days(perc)
        daily_precost = to_business_days(precost)
        long_only = calculate_perc_returns(
            position_contracts_held=average_position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
        long_only = long_only[(long_only.index >= SAMPLE_START) & (long_only.index <= base.SAMPLE_END)]
        long_only = long_only.groupby(long_only.index.normalize()).sum().asfreq("B").fillna(0.0)
        perc_returns[name] = daily
        precost_returns[name] = daily_precost
        long_only_returns[name] = long_only
        stats = calculate_stats(daily.dropna())
        daily_position = position_series.groupby(position_series.index.normalize()).last()
        daily_position = daily_position[(daily_position.index >= SAMPLE_START) & (daily_position.index <= base.SAMPLE_END)]
        per_instrument.append(
            dict(
                stub=name,
                market_code=item["market_code"],
                name=item["name"],
                group=item["group"],
                subgroup=item["subgroup"],
                weight=weights[name],
                max_turnover=item["max_turnover"],
                multiplier=item["multiplier"],
                tick_size=TICK_SIZE[name],
                bid_ask_spread=BID_ASK_SPREAD[name],
                commission_per_contract=COMMISSION[name],
                hourly_bars=int(item["hourly"].shape[0]),
                hourly_start=str(item["hourly"].index.min()),
                hourly_end=str(item["hourly"].index.max()),
                trades=int(len(trades)),
                average_position=float(average_position.reindex(daily.index, method="ffill").abs().mean()),
                long_fraction=float((daily_position > 0).mean()) if len(daily_position) else None,
                short_fraction=float((daily_position < 0).mean()) if len(daily_position) else None,
                rows=int(daily.dropna().shape[0]),
                start=str(daily.dropna().index.min().date()) if daily.dropna().shape[0] else "",
                end=str(daily.dropna().index.max().date()) if daily.dropna().shape[0] else "",
                ann_mean=float(stats["ann_mean"]),
                ann_std=float(stats["ann_std"]),
                sharpe_ratio=float(stats["sharpe_ratio"]),
                max_drawdown=float(stats["max_drawdown"]),
                final_position=float(daily_position.iloc[-1]) if len(daily_position) else None,
            )
        )
        print(
            "%s trades %d, hourly %d, sharpe %.4f"
            % (name, len(trades), item["hourly"].shape[0], stats["sharpe_ratio"])
        )

    aggregate = pd.DataFrame(perc_returns).sort_index().sum(axis=1, min_count=1).dropna()
    precost_aggregate = pd.DataFrame(precost_returns).sort_index().sum(axis=1, min_count=1).dropna()
    long_only_aggregate = pd.DataFrame(long_only_returns).sort_index().sum(axis=1, min_count=1).dropna()
    aggregate_stats = calculate_stats(aggregate)
    precost_stats = calculate_stats(precost_aggregate)
    long_only_stats = calculate_stats(long_only_aggregate)
    both = pd.concat(
        [long_only_aggregate.rename("long_only"), aggregate.rename("strat27")], axis=1
    ).dropna()
    regression = linregress(both["long_only"], both["strat27"])
    aggregate_row = {key: float(value) for key, value in aggregate_stats.items()}
    precost_row = {key: float(value) for key, value in precost_stats.items()}
    windows = {}
    for label, start in (("from_2015", "2015-01-01"), ("from_2018", "2018-01-01")):
        window = aggregate[aggregate.index >= start]
        window_stats = calculate_stats(window)
        windows[label] = {
            "sharpe_ratio": float(window_stats["sharpe_ratio"]),
            "ann_mean": float(window_stats["ann_mean"]),
            "ann_std": float(window_stats["ann_std"]),
            "max_drawdown": float(window_stats["max_drawdown"]),
            "rows": int(window.shape[0]),
        }

    fills = int(FILL_COUNTS["market"] + FILL_COUNTS["limit"])
    summary = dict(
        strategy="Safer mean reversion, hourly limit orders, turnover screen",
        method=(
            "Markets with maximum turnover below 45 are dropped. Maximum turnover is "
            "[0.15 - (cost per trade x rolls per year)] / cost per trade. The remaining "
            "markets are traded only where an hourly price file exists. Execution follows "
            "safer mean reversion: equilibrium is the daily adjusted price exponentially weighted with "
            "centre of mass 5, forecast scalar 9.3. The forecast is zeroed when it fights "
            "daily EWMAC 16, then multiplied by the risk regime volatility attenuation. A "
            "position that fights EWMAC 16 is closed. A gap of more than one contract is a "
            "market order that pays the full bid-ask spread. Smaller gaps rest one-contract "
            "limits. When the tick is wider than that one-contract gap, both limits round to "
            "the same price and a print there is left unfilled. Commission is the chapter cash "
            "commission. Rolls are not charged. "
            "Grouped handcraft weights are rebuilt on the markets that trade. No volatility "
            "market has hourly data, so the 5.4% volatility weight is not used."
        ),
        enough_data_for_full_appendix_c=False,
        appendix_c_instruments=102,
        screened_instruments=int(len(screen)),
        passed_turnover_screen=int((screen.max_turnover >= TURNOVER_FLOOR).sum()),
        instruments_run=len(per_instrument),
        hourly_files_in_repository=sorted(HOURLY_FILES.keys()),
        skipped=skipped,
        parameters=dict(
            capital=base.CAPITAL,
            risk_target_tau=base.RISK_TARGET,
            idm_raw=raw_idm,
            idm_used=idm,
            idm_cap=base.IDM_CAP,
            volatility_weight_applied=base.VOLATILITY_GROUP in active_groups,
            volatility_weight=base.VOLATILITY_WEIGHT,
            group_shares=group_shares,
            instrument_weights=weights,
            forecast_scalar=mean_reversion.FORECAST_SCALAR,
            ewmac_span=16,
            equilibrium_com=5,
            turnover_floor=TURNOVER_FLOOR,
            sample_start=str(SAMPLE_START.date()),
            sample_end=str(base.SAMPLE_END.date()),
            costs="bid-ask spread inside the fill; chapter cash commission; no roll costs",
            market_fills=FILL_COUNTS["market"],
            limit_fills=FILL_COUNTS["limit"],
            market_contracts=FILL_COUNTS["market_contracts"],
            limit_contracts=FILL_COUNTS["limit_contracts"],
            market_fill_share=None if fills == 0 else FILL_COUNTS["market"] / fills,
        ),
        aggregate_with_costs=aggregate_row,
        aggregate_precost=precost_row,
        long_only= {key: float(value) for key, value in long_only_stats.items()},
        regression_vs_long_only=dict(
            beta=float(regression.slope),
            annual_alpha=float(regression.intercept * BUSINESS_DAYS_IN_YEAR),
        ),
        aggregate_windows=windows,
    )
    with open(os.path.join(OUT_DIR, "hourly_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    pd.DataFrame(per_instrument).sort_values("weight", ascending=False).to_csv(
        os.path.join(OUT_DIR, "hourly_instrument_stats.csv"), index=False
    )
    pd.DataFrame(skipped).to_csv(os.path.join(OUT_DIR, "hourly_skipped.csv"), index=False)
    aggregate.rename("aggregate_perc_return").to_csv(
        os.path.join(OUT_DIR, "hourly_aggregate_returns.csv")
    )

    lines = [
        "Safer mean reversion hourly, EWMAC and vol overlays, 2013-2021",
        "==============================================",
        "Sample: 2013-01-01 through 2021-12-31. Hourly files begin in October 2013.",
        "Safer mean reversion hourly limits. Forecast is zeroed against daily EWMAC 16, then scaled by the risk regime vol attenuation. A position that fights EWMAC 16 is closed.",
        "Maximum turnover = [0.15 - (cost per trade x rolls per year)] / cost per trade.",
        "Dropped when that turnover is below 45.",
        "Screened %d markets with prices. %d pass the turnover screen. %d have hourly files and are traded."
        % (len(screen), int((screen.max_turnover >= TURNOVER_FLOOR).sum()), len(per_instrument)),
        "No volatility market has an hourly file, so the 5.4% volatility weight is not applied.",
        "Active group shares: %s." % ", ".join("%s %.4f" % (group, share) for group, share in group_shares.items()),
        "Capital %s, risk target %.0f%%, IDM %.3f (raw %.3f, cap %.1f)."
        % (
            f"{base.CAPITAL:,.0f}",
            base.RISK_TARGET * 100,
            idm,
            raw_idm,
            base.IDM_CAP,
        ),
        "Fills: %d market, %d limit. Market contracts %d, limit contracts %d."
        % (
            FILL_COUNTS["market"],
            FILL_COUNTS["limit"],
            FILL_COUNTS["market_contracts"],
            FILL_COUNTS["limit_contracts"],
        ),
        "",
        "With commission: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
        % (
            aggregate_row["sharpe_ratio"],
            aggregate_row["ann_mean"],
            aggregate_row["ann_std"],
            aggregate_row["max_drawdown"],
        ),
        "Before commission (spread still in the fill): Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
        % (
            precost_row["sharpe_ratio"],
            precost_row["ann_mean"],
            precost_row["ann_std"],
            precost_row["max_drawdown"],
        ),
        "Long-only: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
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
        "From 2015 Sharpe=%.4f. From 2018 Sharpe=%.4f."
        % (windows["from_2015"]["sharpe_ratio"], windows["from_2018"]["sharpe_ratio"]),
        "",
        "Traded:",
    ]
    for row in per_instrument:
        lines.append(
            "  %s %s weight %.4f max turnover %.1f sharpe %.4f trades %d avg position %.1f"
            % (
                row["market_code"],
                row["name"],
                row["weight"],
                row["max_turnover"],
                row["sharpe_ratio"],
                row["trades"],
                row["average_position"],
            )
        )
    lines.append("")
    lines.append("Excluded by the turnover rule:")
    for row in skipped:
        if "below 45" in row["reason"] or "not finite" in row["reason"]:
            lines.append("  %s %s: %s" % (row["market_code"], row["name"], row["reason"]))
    lines.append("")
    lines.append(
        "Passed the turnover rule and skipped because there is no hourly file: %d."
        % sum("no hourly" in row["reason"] for row in skipped)
    )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "hourly_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
