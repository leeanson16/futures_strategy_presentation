"""
Strategy 5 on the jumbo portfolio, using the strategy 4 grouped handcraft weights.

Strategy 5 holds the strategy 4 position only while the EWMAC(16, 64) filter is
positive, and holds nothing otherwise. Volatility is 5.4% of instrument weight.
Costs use the jumbo instrument config and exclude rolls, as in chapter5.py. Reported returns run from 1970-01-01 through
2022-12-31. A market is added after one calendar month of prices. Capital is $50,000,000 and the risk target is 20%.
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

import chapter5
from chapter1 import calculate_stats
from chapter3 import calculate_perc_returns, calculate_position_series_given_variable_risk
from chapter4_static_instrument_selection import div_multiplier_from_np
from chapter5 import (
    calculate_perc_returns_with_costs,
    calculate_position_with_trend_filter_applied,
)
import run_jumbo_grouped_handcraft as grouped
import run_jumbo_handcraft as base

# This run only. The shared jumbo window stays 2000-01-01 through 2021-12-31.
base.SAMPLE_START = pd.Timestamp("1970-01-01")
base.SAMPLE_END = pd.Timestamp("2022-12-31")


def _deflated_costs(stddev_series, cost_per_contract):
    # The last point is a position in the series, not a date label.
    stdev_daily_price = stddev_series.daily_risk_price_terms()
    final_stdev = stdev_daily_price.iloc[-1]
    cost_deflator = stdev_daily_price / final_stdev
    return cost_per_contract * cost_deflator


chapter5.calculate_deflated_costs = _deflated_costs

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def cash_cost_per_contract(per_block, percentage, per_trade, price, multiplier):
    # Scalar cash cost at the sample's last price. Chapter 5 then scales it with volatility.
    return float(per_block) + float(percentage) * float(price) * float(multiplier) + float(per_trade)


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
        instruments.append(
            dict(
                stub=stub,
                market_code=row.market_code,
                name=row.appendix_name,
                currency=str(row.currency).lower(),
                multiplier=float(row.multiplier),
                source=source,
                frame=frame,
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
        position, _add_on = grouped.position_after_one_month(position, item["frame"]["adjusted"])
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
    perc_returns = {}
    precost_returns = {}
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
        average_position, _add_on = grouped.position_after_one_month(
            average_position, item["frame"]["adjusted"]
        )
        position = calculate_position_with_trend_filter_applied(
            adjusted_price=item["frame"]["adjusted"],
            average_position=average_position,
        )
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
        perc_returns[name] = perc
        precost_returns[name] = precost
        stats = calculate_stats(perc.dropna())
        valid_position = position.dropna()
        flat = float((valid_position == 0).mean()) if len(valid_position) else None
        per_instrument.append(
            dict(
                stub=name,
                market_code=item["market_code"],
                name=item["name"],
                group=item["group"],
                subgroup=item["subgroup"],
                weight=weights[name],
                cost_per_contract=cost_scalar,
                flat_fraction=flat,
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
    aggregate_stats = calculate_stats(aggregate)
    precost_stats = calculate_stats(precost_aggregate)
    aggregate_row = {key: float(value) for key, value in aggregate_stats.items()}
    precost_row = {key: float(value) for key, value in precost_stats.items()}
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
        strategy="Strategy five, jumbo portfolio, grouped handcrafted weights",
        method="Strategy 4 grouped weights with volatility fixed at 5.4%, then long only when EWMAC(16, 64) is positive. Costs included, rolls excluded.",
        enough_data_for_full_appendix_c=len(skipped) == 0 and len(per_instrument) == 102,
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
            sample_start=str(sample_start.date()),
            sample_end=str(sample_end.date()),
            costs="instrument config cash cost, deflated with volatility; no roll costs",
        ),
        aggregate_with_costs=aggregate_row,
        aggregate_precost=precost_row,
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
        "Strategy 5 jumbo portfolio, grouped handcrafted weights",
        "=======================================================",
        "Sample: 1970-01-01 through 2022-12-31.",
        "A market is added after one calendar month of prices.",
        "Volatility weight 5.4%. The other asset classes share the rest equally.",
        "EWMAC(16, 64) long-only filter on the strategy 4 positions. Costs included, rolls excluded.",
        "Enough for the full 102-market Appendix C book test: %s."
        % ("yes" if len(skipped) == 0 and len(per_instrument) == 102 else "no"),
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
        "With costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, skew=%.4f, quant_ratio_lower=%.4f, quant_ratio_upper=%.4f, avg_drawdown=%.4f, max_drawdown=%.4f"
        % (
            aggregate_row["sharpe_ratio"],
            aggregate_row["ann_mean"],
            aggregate_row["ann_std"],
            aggregate_row["skew"],
            aggregate_row["quant_ratio_lower"],
            aggregate_row["quant_ratio_upper"],
            aggregate_row["avg_drawdown"],
            aggregate_row["max_drawdown"],
        ),
        "Before costs: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, skew=%.4f, avg_drawdown=%.4f, max_drawdown=%.4f"
        % (
            precost_row["sharpe_ratio"],
            precost_row["ann_mean"],
            precost_row["ann_std"],
            precost_row["skew"],
            precost_row["avg_drawdown"],
            precost_row["max_drawdown"],
        ),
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
