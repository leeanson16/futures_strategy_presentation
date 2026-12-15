"""
Strategy 3 on three books, with and without the one-month wait.

Strategy 3 is the variable-risk position and nothing else: no forecast and no
costs. A market's first month stays in the volatility estimate when the wait
is on.

Weights are handcrafted. Correlation of the strategy 3 sub-strategy returns
decides groups in the static book, and it sets the instrument diversification
multiplier. It does not set an instrument's weight. Inside a handcrafted group
the instruments share that group's risk equally.

S&P 500 and US 10-year are the chapter 4 pair: 50/50 and a fixed multiplier of
1.5. There is no volatility market, so the 5.4% class weight is not used.
Capital is $1,000,000.

The static book uses the chapter 4 selector at $50,000,000. After handcrafting,
a selected volatility class is reset to 5.4% and the other weights keep their
relative shares of the remaining 94.6%.

The jumbo book uses the page 142 groups. Volatility is 5.4%. The other asset
classes share the rest equally, then similar groups and instruments share that
equally. Capital is $50,000,000. The multiplier is capped at 2.5.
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
sys.path.insert(0, os.path.join(ROOT, "private/strategy4"))

import chapter1
from chapter1 import MONTH, calculate_perc_returns, calculate_stats
from chapter3 import calculate_position_series_given_variable_risk, standardDeviation
from chapter4_handcrafting import correlationEstimate
from chapter4_static_instrument_selection import div_multiplier_from_np
import chapter4_static_instrument_selection as selector
import run_jumbo_grouped_handcraft as grouped
import run_jumbo_handcraft as base

# Prices stop on this date. The shipped S&P file ends here.
base.SAMPLE_END = pd.Timestamp("2022-09-30")
base.SAMPLE_START = pd.Timestamp("1970-01-01")

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOWS = (
    ("1970-01-01", "2022-09-30", "1970_2022"),
    ("2000-01-01", "2021-12-31", "2000_2021"),
)
ROLLS_BY_CLASS = {"Vol": 12, "OilGas": 12}


def stats_rows(series):
    clean = series.dropna()
    daily = {key: float(value) for key, value in calculate_stats(clean).items()}
    monthly = {key: float(value) for key, value in calculate_stats(clean, MONTH).items()}
    return daily, monthly


def held_position(position, prices, wait):
    if not wait:
        return position
    held, _add_on = grouped.position_after_one_month(position, prices)
    return held


def window_sum(named, sample_start, sample_end):
    frame = pd.DataFrame(named).sort_index()
    frame = frame[(frame.index >= sample_start) & (frame.index <= sample_end)]
    return frame.sum(axis=1, min_count=1).dropna()


def write_result(stem, text, summary, aggregate):
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    with open(os.path.join(OUT_DIR, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    aggregate.rename("aggregate_perc_return").to_csv(os.path.join(OUT_DIR, stem + "_returns.csv"))
    print(text)


def format_stats(daily, monthly):
    return [
        "Daily: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, skew=%.4f, avg_drawdown=%.4f, max_drawdown=%.4f"
        % (
            daily["sharpe_ratio"],
            daily["ann_mean"],
            daily["ann_std"],
            daily["skew"],
            daily["avg_drawdown"],
            daily["max_drawdown"],
        ),
        "Monthly: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, avg_drawdown=%.4f, max_drawdown=%.4f"
        % (
            monthly["sharpe_ratio"],
            monthly["ann_mean"],
            monthly["ann_std"],
            monthly["avg_drawdown"],
            monthly["max_drawdown"],
        ),
    ]


def load_shipped(name):
    frame = pd.read_csv(os.path.join(ROOT, name + ".csv"))
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.loc[: base.SAMPLE_END]
    return frame.dropna(subset=["adjusted", "underlying"])


def run_pair(wait):
    markets = {
        "sp500": dict(frame=load_shipped("sp500"), multiplier=5.0),
        "us10": dict(frame=load_shipped("us10"), multiplier=1000.0),
    }
    capital = 1_000_000.0
    sleeves = {}
    for name, item in markets.items():
        frame = item["frame"]
        fx = pd.Series(1.0, index=frame.index)
        risk = standardDeviation(
            adjusted_price=frame.adjusted,
            current_price=frame.underlying,
            use_perc_returns=True,
            annualise_stdev=True,
        )
        position = calculate_position_series_given_variable_risk(
            capital=capital * 1.5 * 0.5,
            risk_target_tau=base.RISK_TARGET,
            fx=fx,
            multiplier=item["multiplier"],
            instrument_risk=risk,
        )
        position = held_position(position, frame.adjusted, wait)
        sleeves[name] = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=frame.adjusted,
            multiplier=item["multiplier"],
            fx_series=fx,
            capital_required=capital,
        )
    for sample_start, sample_end, label in WINDOWS:
        sample_start = pd.Timestamp(sample_start)
        sample_end = pd.Timestamp(sample_end)
        aggregate = window_sum(sleeves, sample_start, sample_end)
        daily, monthly = stats_rows(aggregate)
        rule = "after one calendar month" if wait else "when the volatility estimate exists"
        summary = dict(
            book="sp500_us10",
            weighting="equal 50/50, IDM fixed at 1.5. Not handcrafted and not set from correlations.",
            volatility_weight_applied=False,
            wait_one_month=wait,
            sample_start=str(sample_start.date()),
            sample_end=str(sample_end.date()),
            return_start=str(aggregate.index.min().date()),
            return_end=str(aggregate.index.max().date()),
            return_rows=int(aggregate.shape[0]),
            capital=capital,
            idm=1.5,
            stats_daily=daily,
            stats_monthly=monthly,
        )
        lines = [
            "Strategy 3, S&P 500 and US 10-year",
            "===================================",
            "Window %s through %s. Position starts %s."
            % (sample_start.date(), sample_end.date(), rule),
            "Weights 50/50. IDM 1.5, set by the book, not from the correlation.",
            "No volatility market. The 5.4% class weight is not used. No forecast and no costs.",
            "Returns: %d, %s -> %s. Capital %s."
            % (
                aggregate.shape[0],
                aggregate.index.min().date(),
                aggregate.index.max().date(),
                f"{capital:,.0f}",
            ),
        ]
        lines.extend(format_stats(daily, monthly))
        stem = "pair_%s_%s" % (label, "one_month" if wait else "from_first_vol")
        write_result(stem, "\n".join(lines) + "\n", summary, aggregate)


def load_jumbo():
    config = pd.read_csv(grouped.CONFIG).set_index("instrument")
    mapping = pd.read_csv(base.MAPPING)
    items = []
    for _, row in mapping.iterrows():
        stub = row.afts_stub
        if not isinstance(stub, str) or not stub or stub not in config.index:
            continue
        group = grouped.CLASS_TO_GROUP.get(config.loc[stub, "asset_class"])
        if group is None:
            continue
        path, source = base.resolve_price_path(stub)
        if path is None:
            continue
        frame = base.read_price_csv(path)
        if len(frame[["adjusted", "underlying"]].dropna()) < base.MIN_ROWS:
            continue
        item = dict(
            stub=stub,
            market_code=row.market_code,
            name=row.appendix_name,
            currency=str(row.currency).lower(),
            multiplier=float(row.multiplier),
            frame=frame,
            group=group,
            asset_class=config.loc[stub, "asset_class"],
            source=source,
        )
        items.append(item)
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
        meta = config.loc[item["stub"]]
        price = float(item["frame"]["underlying"].dropna().iloc[-1])
        fx_rate = float(fx.dropna().iloc[-1])
        ann_std = float(pd.Series(risk).dropna().iloc[-1])
        cash = (
            float(meta.per_block_cost)
            + float(meta.percentage_cost) * price * item["multiplier"]
            + float(meta.per_trade_cost)
        )
        denom = price * item["multiplier"] * fx_rate * ann_std
        if denom <= 0 or ann_std <= 0:
            continue
        item["config_row"] = dict(
            multiplier=item["multiplier"],
            price=price,
            fx_rate=fx_rate,
            ann_std=ann_std,
            rolls_per_year=ROLLS_BY_CLASS.get(item["asset_class"], 4),
            SR_cost=cash / denom,
            asset_class=item["asset_class"],
        )
        prepared.append(item)
    return prepared


def unit_returns(prepared, wait):
    named = {}
    for item in prepared:
        position = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL,
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        position = held_position(position, item["frame"]["adjusted"], wait)
        named[item["stub"]] = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
    return named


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
    vol = shares.get(base.VOLATILITY_GROUP)
    return weights, vol


def idm_from(weights, names, corr):
    vector = np.array([weights[name] for name in names], dtype=float)
    aligned = corr.loc[names, names].values
    raw = float(div_multiplier_from_np(vector, aligned))
    return min(raw, base.IDM_CAP), raw


def sized_book(unit, weights, idm, sample_start, sample_end):
    named = {name: series * (idm * weights[name]) for name, series in unit.items() if name in weights}
    return window_sum(named, sample_start, sample_end)


def correlation_frame(unit, sample_start, sample_end):
    frame = pd.DataFrame(unit).sort_index()
    frame = frame[(frame.index >= sample_start) & (frame.index <= sample_end)]
    usable = [name for name in frame.columns if frame[name].dropna().shape[0] >= base.MIN_ROWS]
    frame = frame[usable]
    values = np.array(frame.corr().fillna(0.0).values, dtype=float, copy=True)
    np.fill_diagonal(values, 1.0)
    corr = pd.DataFrame(values, index=usable, columns=usable)
    return corr, frame


def run_jumbo(prepared, unit, wait):
    for sample_start, sample_end, label in WINDOWS:
        sample_start = pd.Timestamp(sample_start)
        sample_end = pd.Timestamp(sample_end)
        alive = []
        for item in prepared:
            first = item["frame"]["adjusted"].dropna().index.min()
            if first <= sample_end:
                alive.append(item)
        weights, vol_weight = grouped_weights(alive)
        names = list(weights)
        corr, _frame = correlation_frame({name: unit[name] for name in names}, sample_start, sample_end)
        names = [name for name in names if name in corr.index]
        weights = {name: weights[name] for name in names}
        idm, raw = idm_from(weights, names, corr)
        aggregate = sized_book(unit, weights, idm, sample_start, sample_end)
        daily, monthly = stats_rows(aggregate)
        rule = "after one calendar month" if wait else "when the volatility estimate exists"
        summary = dict(
            book="jumbo",
            weighting=(
                "Page 142 handcrafted groups. Volatility class fixed at 5.4%. "
                "Other classes, then similar groups, then instruments, share equally. "
                "Correlation sets the IDM only."
            ),
            volatility_class_weight=vol_weight,
            wait_one_month=wait,
            instruments=len(names),
            idm_raw=raw,
            idm_used=idm,
            sample_start=str(sample_start.date()),
            sample_end=str(sample_end.date()),
            return_start=str(aggregate.index.min().date()),
            return_end=str(aggregate.index.max().date()),
            return_rows=int(aggregate.shape[0]),
            stats_daily=daily,
            stats_monthly=monthly,
        )
        lines = [
            "Strategy 3, jumbo portfolio, grouped handcraft",
            "==============================================",
            "Window %s through %s. Position starts %s."
            % (sample_start.date(), sample_end.date(), rule),
            "Volatility class weight %.4f%%. IDM %.3f (raw %.3f, cap 2.5)."
            % (100 * vol_weight, idm, raw),
            "Ran %d instruments. Capital %s. No forecast and no costs."
            % (len(names), f"{base.CAPITAL:,.0f}"),
            "Returns: %d, %s -> %s."
            % (aggregate.shape[0], aggregate.index.min().date(), aggregate.index.max().date()),
        ]
        lines.extend(format_stats(daily, monthly))
        stem = "jumbo_%s_%s" % (label, "one_month" if wait else "from_first_vol")
        write_result(stem, "\n".join(lines) + "\n", summary, aggregate)


def apply_vol_cap(weights, asset_class):
    vol_names = [name for name in weights if asset_class[name] == "Vol"]
    if not vol_names:
        return weights, None
    raw_vol = sum(weights[name] for name in vol_names)
    others = [name for name in weights if name not in vol_names]
    raw_other = sum(weights[name] for name in others)
    scaled = {}
    for name in vol_names:
        scaled[name] = weights[name] / raw_vol * base.VOLATILITY_WEIGHT
    for name in others:
        scaled[name] = weights[name] / raw_other * (1.0 - base.VOLATILITY_WEIGHT)
    return scaled, raw_vol


def run_static(prepared, unit, wait):
    by_name = {item["stub"]: item for item in prepared}
    for sample_start, sample_end, label in WINDOWS:
        sample_start = pd.Timestamp(sample_start)
        sample_end = pd.Timestamp(sample_end)
        corr, frame = correlation_frame(unit, sample_start, sample_end)
        eligible = list(corr.index)
        rows = []
        for name in eligible:
            row = dict(by_name[name]["config_row"])
            row["instrument"] = name
            rows.append(row)
        config = pd.DataFrame(rows).set_index("instrument")
        correlation = correlationEstimate(corr.loc[eligible, eligible])
        selected = [
            selector.select_first_static_instrument(
                instrument_config=config,
                approx_number_of_instruments=5,
                approx_IDM=2.5,
                capital=base.CAPITAL,
                risk_target=base.RISK_TARGET,
                position_turnover=5,
            )
        ]
        current = selector.calculate_SR_for_selected_instruments(
            selected,
            pre_cost_SR=0.4,
            instrument_config=config,
            position_turnover=5,
            correlation_matrix=correlation,
            capital=base.CAPITAL,
            risk_target=base.RISK_TARGET,
        )
        peak = current
        while current > peak * 0.9:
            nxt = selector.choose_next_instrument(
                selected,
                pre_cost_SR=0.4,
                capital=base.CAPITAL,
                risk_target=base.RISK_TARGET,
                instrument_config=config,
                position_turnover=5,
                correlation_matrix=correlation,
            )
            trial = selected + [nxt]
            trial_sr = selector.calculate_SR_for_selected_instruments(
                trial,
                pre_cost_SR=0.4,
                instrument_config=config,
                position_turnover=5,
                correlation_matrix=correlation,
                capital=base.CAPITAL,
                risk_target=base.RISK_TARGET,
            )
            if trial_sr <= peak * 0.9:
                break
            selected.append(nxt)
            current = trial_sr
            if current > peak:
                peak = current
        handcraft = selector.calculate_portfolio_weights(selected, correlation)
        raw_weights = {name: float(handcraft[name]) for name in selected}
        asset_class = {name: by_name[name]["asset_class"] for name in selected}
        weights, raw_vol = apply_vol_cap(raw_weights, asset_class)
        idm, raw_idm = idm_from(weights, selected, corr)
        aggregate = sized_book(unit, weights, idm, sample_start, sample_end)
        daily, monthly = stats_rows(aggregate)
        rule = "after one calendar month" if wait else "when the volatility estimate exists"
        vol_now = sum(weights[name] for name in selected if asset_class[name] == "Vol")
        summary = dict(
            book="static_instrument_selection",
            weighting=(
                "Selector from chapter 4. Weights are the correlation-cluster handcraft: "
                "groups split by correlation, equal risk in each group. "
                "The volatility class is then reset to 5.4% when a volatility market is selected."
            ),
            selected=selected,
            handcraft_weights=raw_weights,
            weights_after_vol_cap=weights,
            handcraft_volatility_weight=raw_vol,
            volatility_class_weight=vol_now if raw_vol is not None else None,
            wait_one_month=wait,
            idm_raw=raw_idm,
            idm_used=idm,
            sample_start=str(sample_start.date()),
            sample_end=str(sample_end.date()),
            return_start=str(aggregate.index.min().date()),
            return_end=str(aggregate.index.max().date()),
            return_rows=int(aggregate.shape[0]),
            stats_daily=daily,
            stats_monthly=monthly,
        )
        lines = [
            "Strategy 3, static instrument selection",
            "=======================================",
            "Window %s through %s. Position starts %s."
            % (sample_start.date(), sample_end.date(), rule),
            "Selected %d instruments. Handcrafted volatility weight before the cap: %s."
            % (
                len(selected),
                "none" if raw_vol is None else "%.4f%%" % (100 * raw_vol),
            ),
            "Volatility class weight used: %s. IDM %.3f (raw %.3f, cap 2.5)."
            % (
                "not used" if raw_vol is None else "%.4f%%" % (100 * vol_now),
                idm,
                raw_idm,
            ),
            "Returns: %d, %s -> %s. Capital %s. No forecast and no costs."
            % (
                aggregate.shape[0],
                aggregate.index.min().date(),
                aggregate.index.max().date(),
                f"{base.CAPITAL:,.0f}",
            ),
        ]
        lines.extend(format_stats(daily, monthly))
        lines.append("Selected:")
        for name in selected:
            lines.append(
                "  %s %s weight %.4f%%"
                % (by_name[name]["market_code"], name, 100 * weights[name])
            )
        stem = "static_%s_%s" % (label, "one_month" if wait else "from_first_vol")
        write_result(stem, "\n".join(lines) + "\n", summary, aggregate)


def main():
    run_pair(True)
    run_pair(False)
    prepared = load_jumbo()
    for wait in (True, False):
        unit = unit_returns(prepared, wait)
        run_jumbo(prepared, unit, wait)
        run_static(prepared, unit, wait)


if __name__ == "__main__":
    main()
