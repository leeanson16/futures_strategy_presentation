"""
Multiple moving averages on the S&P 500 and the jumbo book.

Multiple moving averages keeps the EWMAC speeds whose book turnover is inside the cost
limit. The limit is [0.15 - cost per trade x rolls per year] / cost per
trade. Speeds are 2, 4, 8, 16, 32, and 64, so speed 16 is EWMAC(16, 64).
Kept forecasts are equally weighted, multiplied by the forecast
diversification multiplier for that count, and capped at +/-20. The
position is that forecast times the variable-risk position, divided by 10,
then a 10% no-trade buffer. Costs are the volatility-scaled cash cost.
Rolls are not charged.

The S&P book is one market, so the weight is 1 and the diversification
multiplier is 1. There is no volatility market. Capital is $1,000,000.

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
sys.path.insert(0, os.path.join(ROOT, "private/multiple_moving_averages"))

from performance_stats import MONTH, calculate_stats
from variable_risk import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
    standardDeviation,
)
from static_instrument_selection import div_multiplier_from_np
from trading_costs import calculate_perc_returns_with_costs
from buffering import apply_buffer_single_period
from multiple_moving_averages import calculate_position_with_multiple_trend_forecast_applied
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
SP500_CAPITAL = 1_000_000.0
SP500_MULTIPLIER = 5.0
SP500_COST = 0.875
SPEED_TURNOVER = [(2, 98.5), (4, 50.2), (8, 25.4), (16, 13.2), (32, 7.6), (64, 5.2)]
COST_BUDGET = 0.15
FDM_BY_COUNT = {1: 1.0, 2: 1.03, 3: 1.08, 4: 1.13, 5: 1.19, 6: 1.26}


def stats_rows(series):
    clean = series.dropna()
    daily = {key: float(value) for key, value in calculate_stats(clean).items()}
    monthly = {key: float(value) for key, value in calculate_stats(clean, MONTH).items()}
    return daily, monthly


def affordable_spans(sr_cost, rolls_per_year):
    # Turnover must be below the turnover that spends the 0.15 cost budget.
    if sr_cost is None or not np.isfinite(sr_cost) or sr_cost <= 0:
        kept = [span for span, _turnover in SPEED_TURNOVER]
        return kept, None
    max_turnover = (COST_BUDGET - sr_cost * rolls_per_year) / sr_cost
    kept = [span for span, turnover in SPEED_TURNOVER if turnover < max_turnover]
    return kept, max_turnover


def rolls_per_year(path):
    # Median number of times the priced contract month changes in a year.
    if path is None or not os.path.exists(path):
        return 4
    frame = pd.read_csv(path)
    if "PRICE_CONTRACT" not in frame.columns:
        return 4
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    contract = pd.to_numeric(frame["PRICE_CONTRACT"], errors="coerce").dropna()
    if contract.empty:
        return 4
    month_id = contract.astype("int64") // 100
    changed = month_id.ne(month_id.shift())
    changed.iloc[0] = False
    counts = changed.groupby(changed.index.year).sum()
    if counts.empty:
        return 4
    rolls = int(round(float(counts.median())))
    return min(12, max(1, rolls))


def carry_path_for(stub):
    if stub in base.SHIPPED_SUBSTITUTES:
        stem = base.SHIPPED_SUBSTITUTES[stub][0].replace(".csv", "")
        shipped = os.path.join(base.ROOT, "%s_carry.csv" % stem)
        if os.path.exists(shipped):
            return shipped
    jumbo = os.path.join(base.JUMBO_PRICES, "%s_carry.csv" % stub)
    if os.path.exists(jumbo):
        return jumbo
    return None


def trend_position(adjusted, average, risk, cost, price, multiplier, rolls):
    ann_vol = float(risk.dropna().iloc[-1])
    annual_risk = price * multiplier * ann_vol
    sr_cost = cost / annual_risk if annual_risk > 0 else np.nan
    spans, max_turnover = affordable_spans(sr_cost, rolls)
    if spans:
        optimal = calculate_position_with_multiple_trend_forecast_applied(
            adjusted_price=adjusted,
            average_position=average,
            stdev_ann_perc=risk,
            fast_spans=spans,
        )
    else:
        optimal = average * 0.0
    return buffer_position(optimal, average), spans, sr_cost, max_turnover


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


def load_sp500():
    frame = pd.read_csv(os.path.join(ROOT, "sp500.csv"))
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.loc[: base.SAMPLE_END]
    return frame.dropna(subset=["adjusted", "underlying"])


def run_sp500():
    frame = load_sp500()
    fx = pd.Series(1.0, index=frame.index)
    risk = standardDeviation(
        adjusted_price=frame.adjusted,
        current_price=frame.underlying,
        use_perc_returns=True,
        annualise_stdev=True,
    )
    average = calculate_position_series_given_variable_risk(
        capital=SP500_CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        fx=fx,
        multiplier=SP500_MULTIPLIER,
        instrument_risk=risk,
    )
    for wait in (True, False):
        price = float(frame.underlying.dropna().iloc[-1])
        position, spans, sr_cost, max_turnover = trend_position(
            frame.adjusted,
            average,
            risk,
            SP500_COST,
            price,
            SP500_MULTIPLIER,
            rolls_per_year(os.path.join(ROOT, "sp500_carry.csv")),
        )
        position = held_position(position, frame.adjusted, wait)
        with_costs = calculate_perc_returns_with_costs(
            position_contracts_held=position,
            adjusted_price=frame.adjusted,
            fx_series=fx,
            stdev_series=risk,
            multiplier=SP500_MULTIPLIER,
            capital_required=SP500_CAPITAL,
            cost_per_contract=SP500_COST,
        )
        precost = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=frame.adjusted,
            multiplier=SP500_MULTIPLIER,
            fx_series=fx,
            capital_required=SP500_CAPITAL,
        )
        for start, end, label in WINDOWS:
            start = pd.Timestamp(start)
            end = pd.Timestamp(end)
            costs = window_of(with_costs, start, end).dropna()
            plain = window_of(precost, start, end).dropna()
            daily, monthly = stats_rows(costs)
            pre_daily, _pre_monthly = stats_rows(plain)
            rule = "after one calendar month" if wait else "when the volatility estimate exists"
            summary = dict(
                book="sp500",
                volatility_weight_applied=False,
                wait_one_month=wait,
                capital=SP500_CAPITAL,
                idm=1.0,
                weight=1.0,
                cost_per_contract=SP500_COST,
                fast_spans=spans,
                sr_cost=None if not np.isfinite(sr_cost) else float(sr_cost),
                max_turnover=None if max_turnover is None else float(max_turnover),
                sample_start=str(start.date()),
                sample_end=str(end.date()),
                return_start=str(costs.index.min().date()),
                return_end=str(costs.index.max().date()),
                return_rows=int(costs.shape[0]),
                stats_daily_with_costs=daily,
                stats_monthly_with_costs=monthly,
                stats_daily_precost=pre_daily,
            )
            lines = [
                "Multiple moving averages, S&P 500 only",
                "========================",
                "Window %s through %s. Position starts %s."
                % (start.date(), end.date(), rule),
                "Weight 100%. IDM 1. No volatility market, so the 5.4% class weight is not used.",
                "EWMAC speeds %s. FDM %.2f. Cost $0.875 per contract, scaled with volatility. 10%% buffer. Rolls excluded."
                % (" ".join(str(span) for span in spans), FDM_BY_COUNT[len(spans)] if spans else 0),
                "Returns: %d, %s -> %s. Capital %s."
                % (costs.shape[0], costs.index.min().date(), costs.index.max().date(), f"{SP500_CAPITAL:,.0f}"),
            ]
            lines.extend(format_block("With costs", daily, monthly))
            lines.append(
                "Before costs daily: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f"
                % (pre_daily["sharpe_ratio"], pre_daily["ann_mean"], pre_daily["ann_std"])
            )
            stem = "sp500_%s_%s" % (label, "one_month" if wait else "from_first_vol")
            write_result(stem, "\n".join(lines) + "\n", summary, costs)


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
        meta = config.loc[stub]
        items.append(
            dict(
                stub=stub,
                market_code=row.market_code,
                name=row.instrument_name,
                currency=str(row.currency).lower(),
                multiplier=float(row.multiplier),
                frame=frame,
                group=group,
                per_block=float(meta.per_block_cost),
                percentage=float(meta.percentage_cost),
                per_trade=float(meta.per_trade_cost),
                rolls=rolls_per_year(carry_path_for(stub)),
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
                price = float(item["frame"]["underlying"].dropna().iloc[-1])
                position, spans, _sr_cost, _max_turnover = trend_position(
                    item["frame"]["adjusted"],
                    average,
                    item["risk"],
                    item["cost"],
                    price,
                    item["multiplier"],
                    item["rolls"],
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
                "Multiple moving averages, jumbo portfolio, grouped handcraft",
                "==============================================",
                "Window %s through %s. Position starts %s."
                % (start.date(), end.date(), rule),
                "Volatility class weight %.4f%%. IDM %.3f (raw %.3f, cap 2.5)."
                % (100 * vol_weight, idm, raw_idm),
                "Cost-filtered EWMAC speeds 2, 4, 8, 16, 32, and 64. Speed 16 is EWMAC(16, 64). 10%% buffer. Costs included, rolls excluded. Ran %d instruments."
                % len(names),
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
    run_sp500()
    run_jumbo(load_jumbo())


if __name__ == "__main__":
    main()
