"""
Portfolio risk on the jumbo portfolio.

The top handcraft split gives volatility 5.4% of instrument weight. The other
six asset classes share the remaining weight equally: agricultural, bonds and
interest rates, equity, FX, metals, and energies. Inside an asset class, the grouped weights
are applied directly: similar
instruments form a group, each of those groups gets an equal share of the
asset-class weight, and each instrument gets an equal share of its group.
Equity sectors sit in the equity group. The instrument diversification
multiplier is 1 / sqrt(w' C w), capped at 2.5. Risk target is 20% and capital
is $50,000,000. Reported returns run from 1970-01-01 through 2022-12-31.
An instrument is added once it has one calendar month of prices.
Percentage returns are before costs. The shared jumbo window in
run_jumbo_handcraft.py stays 2000-01-01 through 2021-12-31.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import performance_stats
from performance_stats import calculate_stats, MONTH


def _sum_at_frequency(perc_return, at_frequency=performance_stats.NATURAL):
    # Pandas no longer accepts the "1M" offset. Month-end is the same bucket.
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return performance_stats._sum_at_frequency_original(perc_return, at_frequency=at_frequency)


performance_stats._sum_at_frequency_original = performance_stats.sum_at_frequency
performance_stats.sum_at_frequency = _sum_at_frequency
from variable_risk import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
)
from static_instrument_selection import div_multiplier_from_np
import run_jumbo_handcraft as base

# This run only. The shared jumbo window stays 2000-01-01 through 2021-12-31.
base.SAMPLE_START = pd.Timestamp("1970-01-01")
base.SAMPLE_END = pd.Timestamp("2022-12-31")


def position_after_one_month(position, price_index):
    # Trade from the first date that is one calendar month after the first price.
    # Prices inside that month stay in the volatility estimate.
    first = price_index.dropna().index.min()
    add_on = pd.Timestamp(first) + pd.DateOffset(months=1)
    held = position.copy()
    held.loc[held.index < add_on] = np.nan
    return held, add_on

CONFIG = os.path.join(base.ROOT, "private/jumbo_data/meta/instrument_config_jumbo.csv")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Config labels that belong to each suggested group.
GROUP_MEMBERS = {
    "Agricultural": ["Ags"],
    "Bonds and interest rates": ["Bond"],
    "Equity": ["Equity", "Sector"],
    "FX": ["FX"],
    "Metals": ["Metals"],
    "Energies": ["OilGas"],
    "Volatility": ["Vol"],
}
CLASS_TO_GROUP = {
    asset_class: group
    for group, classes in GROUP_MEMBERS.items()
    for asset_class in classes
}


# Similar groups inside each asset class. The grouped weights gives every group in an
# asset class the same share of that class, then splits a group equally
# across its instruments.
SIMILAR_GROUPS = {
    "Agricultural": {
        "Grains": ["corn", "oaties", "redwheat", "rice", "soybean", "soymeal", "soyoil", "wheat"],
        "Livestock and dairy": ["feedcow", "leanhog", "livecow", "cheese"],
        "Commodity index": ["bbcomm"],
    },
    "Bonds and interest rates": {
        "US government": ["us2", "us3", "us5", "us10", "us10u", "us20", "us30"],
        "Europe government": ["oat", "shatz", "bobl", "bund", "buxl", "btp3", "btp", "bono"],
        "Asia government": ["jgb", "kr3", "kr10"],
        "Short-term interest rates": ["sofr"],
        "Swap futures": ["liw", "n1u"],
    },
    "Equity": {
        "US indexes": ["dow_mini", "nasdaq_micro", "r1000", "russell_mini", "sp400", "sp500_micro"],
        "Europe indexes": ["aex", "cac", "dax", "smi", "djstx_small", "eu_div30", "euro600", "eurostx"],
        "Asia indexes": [
            "msciasia", "ftsechinaa", "ftsechinah", "nikkei", "nikkei400", "mummy",
            "topix", "kosdaq", "kospi", "nifty", "mscising", "ftsetaiwan",
        ],
        "Europe sectors": [
            "eu_auto", "eu_basic", "eu_health", "eu_insure", "eu_oil", "eu_tech", "eu_travel", "eu_utils",
        ],
    },
    "FX": {
        "Developed": ["aud", "cad", "chf", "eur", "gbp", "jpy", "ry", "nok", "nzd", "sek", "gbpeur"],
        "Emerging": ["bre", "cnh", "inr", "mxp", "rur", "sgd"],
    },
    "Metals": {
        "Precious": ["gold_micro", "silver", "plat", "pallad"],
        "Industrial": ["aluminium", "copper", "iron"],
        "Crypto": ["bitcoin", "ethereum"],
    },
    "Energies": {
        "Crude": ["brent_last", "crude_w_mini"],
        "Oil products": ["gasoiline", "heatoil"],
        "Natural gas": ["gas_us_mini", "gas_last"],
    },
    "Volatility": {
        "Equity volatility": ["vix", "v2x"],
    },
}


def subgroup_of(stub):
    for group, subgroups in SIMILAR_GROUPS.items():
        for subgroup, names in subgroups.items():
            if stub in names:
                return group, subgroup
    return None, None


def main():
    config = pd.read_csv(CONFIG)
    asset_class = dict(zip(config.instrument, config.asset_class))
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
        group = CLASS_TO_GROUP.get(asset_class.get(stub))
        if group is None:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.instrument_name,
                    reason="no suggested asset group for %s" % asset_class.get(stub),
                )
            )
            continue
        path, source = base.resolve_price_path(stub)
        if path is None:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.instrument_name,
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
                    name=row.instrument_name,
                    reason="fewer than %d aligned prices" % base.MIN_ROWS,
                )
            )
            continue
        instruments.append(
            dict(
                stub=stub,
                market_code=row.market_code,
                name=row.instrument_name,
                currency=str(row.currency).lower(),
                multiplier=float(row.multiplier),
                source=source,
                path=path,
                frame=frame,
                group=group,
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
        position, add_on = position_after_one_month(position, item["frame"]["adjusted"])
        item["added_on"] = add_on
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
        group, subgroup = subgroup_of(item["stub"])
        if group != item["group"] or subgroup is None:
            raise RuntimeError("No similar group for %s" % item["stub"])
        item["subgroup"] = subgroup

    by_group = {group: [] for group in GROUP_MEMBERS}
    for item in prepared:
        by_group[item["group"]].append(item)
    active_groups = [group for group, members in by_group.items() if members]
    group_shares = base.group_risk_shares(active_groups)

    weights = {}
    group_rows = []
    for group in active_groups:
        members = by_group[group]
        group_risk = group_shares[group]
        subgroups = {}
        for item in members:
            subgroups.setdefault(item["subgroup"], []).append(item["stub"])
        subgroup_risk = group_risk / len(subgroups)
        subgroup_rows = []
        for subgroup, names in subgroups.items():
            instrument_weight = subgroup_risk / len(names)
            for name in names:
                weights[name] = instrument_weight
                for item in members:
                    if item["stub"] == name:
                        item["subgroup_risk"] = subgroup_risk
            subgroup_rows.append(
                dict(
                    subgroup=subgroup,
                    risk_weight=subgroup_risk,
                    instruments=len(names),
                    instrument_weight=instrument_weight,
                )
            )
        group_rows.append(
            dict(
                group=group,
                risk_weight=group_risk,
                instruments=len(members),
                subgroups=subgroup_rows,
            )
        )

    weight_sum = float(sum(weights.values()))
    ordered = [item["stub"] for item in prepared]
    weight_vector = np.array([weights[name] for name in ordered], dtype=float)
    aligned = corr_frame.loc[ordered, ordered].values
    variance = float(weight_vector.dot(aligned).dot(weight_vector))
    if variance <= 0:
        raw_idm = base.IDM_CAP
    else:
        raw_idm = float(div_multiplier_from_np(weight_vector, aligned))
    idm = min(raw_idm, base.IDM_CAP)

    perc_returns = {}
    per_instrument = []
    for item in prepared:
        name = item["stub"]
        position = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL * idm * weights[name],
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        position, _add_on = position_after_one_month(position, item["frame"]["adjusted"])
        perc = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
        perc_returns[name] = perc
        item["position"] = position

    sample_start = base.SAMPLE_START
    for name in list(perc_returns):
        perc_returns[name] = perc_returns[name][perc_returns[name].index >= sample_start]

    for item in prepared:
        name = item["stub"]
        perc = perc_returns[name]
        position = item["position"][item["position"].index >= sample_start]
        stats = calculate_stats(perc.dropna())
        valid_position = position.dropna()
        priced = item["frame"]["adjusted"].dropna()
        priced = priced[(priced.index >= sample_start) & (priced.index <= base.SAMPLE_END)]
        per_instrument.append(
            dict(
                stub=name,
                market_code=item["market_code"],
                name=item["name"],
                group=item["group"],
                subgroup=item["subgroup"],
                currency=item["currency"],
                multiplier=item["multiplier"],
                source=item["source"],
                group_risk_weight=group_shares[item["group"]],
                subgroup_risk_weight=item["subgroup_risk"],
                weight=weights[name],
                added_on=str(item["added_on"].date()),
                rows=int(priced.shape[0]),
                start=str(priced.index.min().date()) if len(priced) else "",
                end=str(priced.index.max().date()) if len(priced) else "",
                ann_mean=float(stats["ann_mean"]),
                ann_std=float(stats["ann_std"]),
                sharpe_ratio=float(stats["sharpe_ratio"]),
                max_drawdown=float(stats["max_drawdown"]),
                final_position=float(valid_position.iloc[-1]),
                note=item["note"],
            )
        )

    aggregate = pd.DataFrame(perc_returns).sort_index().sum(axis=1, min_count=1).dropna()
    aggregate_stats = calculate_stats(aggregate)
    aggregate_row = {key: float(value) for key, value in aggregate_stats.items()}
    monthly_stats = calculate_stats(aggregate, MONTH)
    monthly_row = {key: float(value) for key, value in monthly_stats.items()}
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
        strategy="Portfolio risk, jumbo portfolio, grouped handcrafted weights",
        method="Volatility is fixed at 5.4%. The other asset classes share the rest equally, then similar groups and instruments share that class equally (book the grouped weights)",
        groups=group_rows,
        enough_data_for_full_jumbo=len(skipped) == 0 and len(per_instrument) == 102,
        jumbo_instruments=102,
        instruments_run=len(per_instrument),
        skipped=skipped,
        parameters=dict(
            capital=base.CAPITAL,
            risk_target_tau=base.RISK_TARGET,
            weights="volatility 5.4%, other asset classes equal, similar groups equal, instruments in a group equal",
            volatility_weight=base.VOLATILITY_WEIGHT,
            weight_sum=weight_sum,
            idm_raw=raw_idm,
            idm_used=idm,
            idm_cap=base.IDM_CAP,
            correlation_variance=variance,
            costs="not included; portfolio risk percentage returns are pre-cost",
            sample_start=str(sample_start.date()),
            sample_end=str(base.SAMPLE_END.date()),
        ),
        aggregate=aggregate_row,
        aggregate_monthly=monthly_row,
        aggregate_windows=windows,
        data_notes=[
            "Volatility receives 5.4% of instrument weight. The other six asset classes share the remaining 94.6% equally.",
            "Equity sectors are in the equity group.",
            "Bitcoin and ether are a crypto group inside metals, because the instrument config places them in metals and they are not similar to gold or copper.",
            "Inside an asset class, each similar group gets an equal share, and each instrument in that group gets an equal share.",
            "us2, us5, us10, eurostx, sp500, vix1, and gas come from the shipped CSVs.",
            "HH uses gas_last.csv. Henry Hub mini still uses the shipped gas file.",
            "N1U (live symbol YIY) is stub n1u in the swap-futures group. RY is the Barchart YENEUR series.",
            "Reported returns run from 1970-01-01 through 2022-12-31.",
            "Prices after 2022-12-31 are excluded. Earlier prices remain in the volatility estimate.",
            "An instrument is added on the first date at least one calendar month after its first price. Earlier prices stay in the volatility estimate and are not traded.",
        ],
    )
    with open(os.path.join(OUT_DIR, "jumbo_grouped_handcraft_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    weight_rows = sorted(per_instrument, key=lambda row: row["weight"], reverse=True)
    pd.DataFrame(weight_rows).to_csv(
        os.path.join(OUT_DIR, "jumbo_grouped_handcraft_instrument_stats.csv"), index=False
    )
    aggregate.rename("aggregate_perc_return").to_csv(
        os.path.join(OUT_DIR, "jumbo_grouped_handcraft_aggregate_returns.csv")
    )

    lines = [
        "Portfolio risk jumbo portfolio, grouped handcrafted weights",
        "======================================================",
        "Sample: 1970-01-01 through 2022-12-31.",
        "An instrument is added once it has one calendar month of prices.",
        "Top split: volatility 5.4%. Agricultural, bonds and interest rates, equity, FX, metals, and energies share the rest equally.",
        "Inside each asset class: similar groups share that class equally, and instruments share their group equally.",
        "Enough for the full 102-market jumbo test: %s."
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
        "Weight sum %.6f. Pre-cost." % weight_sum,
        "",
        "Aggregate Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, skew=%.4f, quant_ratio_lower=%.4f, quant_ratio_upper=%.4f, avg_drawdown=%.4f, max_drawdown=%.4f"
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
        "Return rows: %d, %s -> %s"
        % (int(aggregate.shape[0]), str(aggregate.index.min().date()), str(aggregate.index.max().date())),
        "Monthly Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f."
        % (monthly_row["sharpe_ratio"], monthly_row["ann_mean"], monthly_row["ann_std"]),
        "From 2000 Sharpe=%.4f. From 2010 Sharpe=%.4f. From 2015 Sharpe=%.4f."
        % (
            windows["from_2000"]["sharpe_ratio"],
            windows["from_2010"]["sharpe_ratio"],
            windows["from_2015"]["sharpe_ratio"],
        ),
        "",
        "Groups:",
    ]
    for row in group_rows:
        lines.append(
            "  %s: risk %.2f%%, %d instruments"
            % (row["group"], row["risk_weight"] * 100, row["instruments"])
        )
        for subgroup in row["subgroups"]:
            lines.append(
                "    %s: risk %.2f%%, %d instruments, %.4f%% each"
                % (
                    subgroup["subgroup"],
                    subgroup["risk_weight"] * 100,
                    subgroup["instruments"],
                    subgroup["instrument_weight"] * 100,
                )
            )
    lines.append("")
    lines.append("Largest instrument weights:")
    for row in weight_rows[:12]:
        lines.append(
            "  %s %s [%s / %s] %.4f%%"
            % (row["stub"], row["name"], row["group"], row["subgroup"], row["weight"] * 100)
        )
    lines.append("")
    lines.append("Skipped:")
    for row in skipped:
        lines.append("  %s %s: %s" % (row["market_code"], row["name"], row["reason"]))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "jumbo_grouped_handcraft_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
