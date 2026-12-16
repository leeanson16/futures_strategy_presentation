"""
Strategy 15 on the chapter 15 seasonality set.

Strategy 15 is seasonally adjusted carry. The set keeps markets that trade
the nearest contract, drops FX and metals, and requires at least three years
of carry. Volatility-adjusted carry has its average seasonal pattern removed
and the pattern shifted by one roll added back. The result is smoothed over
20 days, multiplied by 30, and capped at +/-20. The position is that
forecast times the variable-risk position, divided by 10. There is no
buffer. Costs are the volatility-scaled cash cost. Rolls are not charged.

The book uses the page 142 groups inside the seasonality set. Similar
groups, then instruments, share equally. One set of results fixes the
volatility class at 5.4% when that class is present. The other set gives
every asset class in the set, including volatility, the same share. An
empty volatility class is not reserved. The multiplier is 1 / sqrt(w' C w),
capped at 2.5. Capital is $50,000,000.

Each weighting is saved with and without the one-month wait, for 1970
through 2022-09-30 and for 2000-2021. Prices inside the first month stay
in the volatility estimate when the wait is on.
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
sys.path.insert(0, os.path.join(ROOT, "private/strategy5"))
sys.path.insert(0, os.path.join(ROOT, "private/strategy7"))
sys.path.insert(0, os.path.join(ROOT, "private/strategy15"))

from chapter1 import MONTH, calculate_stats
from chapter3 import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
)
from chapter4_static_instrument_selection import div_multiplier_from_np
from chapter5 import calculate_perc_returns_with_costs
from chapter10 import calculate_vol_adjusted_carry
from chapter15 import calculate_seasonally_adjusted_carry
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
CARRY_SPAN = 20
CARRY_SCALAR = 30
MIN_CARRY_YEARS = 3.0
EXCLUDED_SEASONALITY_GROUPS = ("FX", "Metals")


def stats_rows(series):
    clean = series.dropna()
    daily = {key: float(value) for key, value in calculate_stats(clean).items()}
    monthly = {key: float(value) for key, value in calculate_stats(clean, MONTH).items()}
    return daily, monthly


def carry_path_for(stub):
    if stub in base.SHIPPED_SUBSTITUTES:
        stem = base.SHIPPED_SUBSTITUTES[stub][0].replace(".csv", "")
        shipped = os.path.join(base.ROOT, "%s_carry.csv" % stem)
        if os.path.exists(shipped):
            return shipped
    jumbo = os.path.join(base.JUMBO_PRICES, "%s_carry.csv" % stub)
    if os.path.exists(jumbo):
        return jumbo
    shipped = os.path.join(base.ROOT, "%s_carry.csv" % stub)
    if os.path.exists(shipped):
        return shipped
    return None


def read_carry(path):
    if path is None:
        return None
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


def trades_nearest_contract(carry):
    # The priced contract is the nearest one when it expires before the carry contract.
    price_contract = pd.to_numeric(carry["PRICE_CONTRACT"], errors="coerce")
    carry_contract = pd.to_numeric(carry["CARRY_CONTRACT"], errors="coerce")
    paired = pd.concat(
        [price_contract.rename("price"), carry_contract.rename("carry")], axis=1
    ).dropna()
    if paired.empty:
        return False
    return bool((paired["price"] < paired["carry"]).mean() >= 0.5)


def carry_history_years(carry):
    both = carry[["PRICE", "CARRY"]].dropna()
    if len(both) < 2:
        return 0.0
    return (both.index.max() - both.index.min()).days / 365.25


def infer_rolls_per_year(carry):
    # Median number of times the priced contract month changes in a year.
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
    return min(12, max(1, rolls))


def seasonally_adjusted_carry_forecast(stdev, carry, rolls_per_year):
    raw_carry = calculate_vol_adjusted_carry(stdev_ann_perc=stdev, carry_price=carry)
    raw_carry = raw_carry.replace([np.inf, -np.inf], np.nan)
    adjusted = calculate_seasonally_adjusted_carry(
        original_raw_carry=raw_carry, rolls_per_year=rolls_per_year
    )
    smooth = adjusted.ewm(span=CARRY_SPAN).mean()
    return (smooth * CARRY_SCALAR).clip(-20, 20)


def forecast_position(average, forecast):
    return (forecast * average / 10).reindex(average.index)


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
        path, _source = base.resolve_price_path(stub)
        if path is None:
            continue
        frame = base.read_price_csv(path)
        if len(frame[["adjusted", "underlying"]].dropna()) < base.MIN_ROWS:
            continue
        carry = read_carry(carry_path_for(stub))
        if carry is None:
            continue
        if group in EXCLUDED_SEASONALITY_GROUPS:
            continue
        if not trades_nearest_contract(carry):
            continue
        if carry_history_years(carry) < MIN_CARRY_YEARS:
            continue
        meta = config.loc[stub]
        items.append(
            dict(
                stub=stub,
                market_code=row.market_code,
                name=row.appendix_name,
                currency=str(row.currency).lower(),
                multiplier=float(row.multiplier),
                frame=frame,
                carry=carry,
                group=group,
                per_block=float(meta.per_block_cost),
                percentage=float(meta.percentage_cost),
                per_trade=float(meta.per_trade_cost),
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
        item["forecast"] = seasonally_adjusted_carry_forecast(
            item["risk"], item["carry"], infer_rolls_per_year(item["carry"])
        )
        prepared.append(item)
    return prepared


def grouped_weights(prepared, fix_volatility):
    by_group = {}
    for item in prepared:
        by_group.setdefault(item["group"], []).append(item)
    groups = list(by_group)
    if fix_volatility:
        shares = base.group_risk_shares(groups)
    else:
        share = 1.0 / len(groups)
        shares = {group: share for group in groups}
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
    return weights, shares.get(base.VOLATILITY_GROUP), shares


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
            for fix_volatility in (True, False):
                run_one(
                    by_stub,
                    names,
                    corr,
                    start,
                    end,
                    label,
                    wait,
                    fix_volatility,
                )


def run_one(by_stub, names, corr, start, end, label, wait, fix_volatility):
    weights, vol_weight, class_shares = grouped_weights(
        [by_stub[name] for name in names], fix_volatility
    )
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
        position = forecast_position(average, item["forecast"])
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
    if vol_weight is None:
        weight_line = (
            "No volatility instrument in the set, so the 5.4%% slice is not reserved. IDM %.3f (raw %.3f, cap 2.5)."
            % (idm, raw_idm)
        )
    elif fix_volatility:
        weight_line = "Volatility class weight %.4f%%, fixed. IDM %.3f (raw %.3f, cap 2.5)." % (
            100 * vol_weight,
            idm,
            raw_idm,
        )
    else:
        weight_line = (
            "Volatility class weight %.4f%%, equal with the other asset classes. IDM %.3f (raw %.3f, cap 2.5)."
            % (100 * vol_weight, idm, raw_idm)
        )
    class_line = "Asset classes: %s." % ", ".join(
        "%s %.1f%%" % (group, 100 * share) for group, share in sorted(class_shares.items())
    )
    summary = dict(
        book="jumbo",
        fix_volatility_weight=fix_volatility,
        volatility_class_weight=vol_weight,
        asset_class_weights=class_shares,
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
        "Strategy 15, chapter 15 seasonality set, grouped handcraft",
        "===========================================================",
        "Window %s through %s. Position starts %s." % (start.date(), end.date(), rule),
        weight_line,
        class_line,
        "Nearest contract, FX and metals excluded, at least three years of carry. Seasonally adjusted carry, smoothed over 20 days, scalar 30, cap +/-20. No buffer. Costs included, rolls excluded. Ran %d instruments."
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
    warmup = "one_month" if wait else "from_first_vol"
    vol_label = "vol54" if fix_volatility else "vol_equal"
    stem = "jumbo_%s_%s_%s" % (label, warmup, vol_label)
    write_result(stem, "\n".join(lines) + "\n", summary, aggregate)


def main():
    run_jumbo(load_jumbo())


if __name__ == "__main__":
    main()
