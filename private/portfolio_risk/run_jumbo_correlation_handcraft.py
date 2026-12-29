"""
Portfolio risk on the jumbo portfolio.

Instrument weights and the diversification multiplier both come from
portfolio_handcrafting.py, portfolio_handcrafting.py. Each instrument
is first run on its own at the risk target. The correlation of those
sub-strategy returns is clustered into two groups, each group is given equal
risk, and the split is repeated until every group has one or two instruments.
The diversification multiplier is 1 / sqrt(w' C w), capped at 2.5.

The volatility class weight is the sum of those handcrafted instrument
weights. It is the result of the clustering.

Windows and start rules match private/variable_risk/run_three_books.py:
1970-01-01 through 2022-09-30, and 2000-01-01 through 2021-12-31. An
instrument is added after one calendar month of prices, and, separately,
when the volatility estimate exists. Capital is $50,000,000, the risk target
is 20%, and percentage returns are pre-cost. There is no forecast.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import performance_stats
from performance_stats import MONTH, calculate_perc_returns, calculate_stats
from variable_risk import calculate_position_series_given_variable_risk
from portfolio_handcrafting import (
    cluster_correlation_matrix,
    correlationEstimate,
    handcraftPortfolio,
)
from static_instrument_selection import div_multiplier_from_np
import run_jumbo_handcraft as base

# Pandas no longer accepts the "1M" offset. Month-end is the same bucket
# variable risk uses for its monthly Sharpe.
def _sum_at_frequency(perc_return, at_frequency=performance_stats.NATURAL):
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return performance_stats._sum_at_frequency_original(perc_return, at_frequency=at_frequency)


performance_stats._sum_at_frequency_original = performance_stats.sum_at_frequency
performance_stats.sum_at_frequency = _sum_at_frequency

# Same price cutoff as variable risk. The 2000 window then ends on 2021-12-31.
base.ROOT = REPO
base.SAMPLE_START = pd.Timestamp("1970-01-01")
base.SAMPLE_END = pd.Timestamp("2022-09-30")

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOWS = (
    ("1970-01-01", "2022-09-30", "1970_2022"),
    ("2000-01-01", "2021-12-31", "2000_2021"),
)


def stats_rows(series):
    clean = series.dropna()
    daily = {key: float(value) for key, value in calculate_stats(clean).items()}
    monthly = {key: float(value) for key, value in calculate_stats(clean, MONTH).items()}
    return daily, monthly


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


def load_instruments():
    """Prices, risk, and FX. The start rule is applied later, per run."""
    config = pd.read_csv(
        os.path.join(base.ROOT, "private/jumbo_data/meta/instrument_config_jumbo.csv")
    )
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
                asset_class=asset_class.get(stub),
                note=base.SHIPPED_SUBSTITUTES.get(stub, (None, None))[1],
            )
        )

    fx_cache = {}
    prepared = []
    for item in instruments:
        risk, fx = base.instrument_risk_and_fx(item, fx_cache)
        item["risk"] = risk
        item["fx"] = fx
        prepared.append(item)
    return prepared, skipped


def sub_strategy(item, wait):
    position = calculate_position_series_given_variable_risk(
        capital=base.CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        fx=item["fx"],
        multiplier=item["multiplier"],
        instrument_risk=item["risk"],
    )
    if wait:
        position, add_on = base.position_after_one_month(position, item["frame"]["adjusted"])
    else:
        finite = position.dropna()
        add_on = pd.Timestamp(finite.index.min()) if len(finite) else pd.NaT
    if position.dropna().empty:
        return None
    perc = calculate_perc_returns(
        position_contracts_held=position,
        adjusted_price=item["frame"]["adjusted"],
        multiplier=item["multiplier"],
        fx_series=item["fx"],
        capital_required=base.CAPITAL,
    )
    if perc.dropna().empty:
        return None
    return position, perc, add_on


def handcraft(returns):
    """Cluster sub-strategy returns. Weights and the IDM both use this correlation."""
    names = list(returns.columns)
    corr = returns.corr().reindex(index=names, columns=names)
    corr_values = np.array(corr.fillna(0.0).values, dtype=float, copy=True)
    np.fill_diagonal(corr_values, 1.0)
    corr_frame = pd.DataFrame(corr_values, index=names, columns=names)
    estimate = correlationEstimate(corr_frame)
    handcrafted = handcraftPortfolio(estimate).weights()
    weights = {name: float(handcrafted[name]) for name in names}
    top_split = cluster_correlation_matrix(estimate)
    vector = np.array([weights[name] for name in names], dtype=float)
    variance = float(vector.dot(corr_values).dot(vector))
    if variance <= 0:
        raw_idm = base.IDM_CAP
    else:
        raw_idm = float(div_multiplier_from_np(vector, corr_values))
    idm = min(raw_idm, base.IDM_CAP)
    return weights, idm, raw_idm, variance, top_split


def run_case(prepared, sleeves, skipped_load, sample_start, sample_end, label, wait):
    sample_start = pd.Timestamp(sample_start)
    sample_end = pd.Timestamp(sample_end)
    rule = "after one calendar month" if wait else "when the volatility estimate exists"
    rule_key = "one_month" if wait else "from_first_vol"
    skipped = list(skipped_load)
    in_window = {}
    for item in prepared:
        sleeve = sleeves.get(item["stub"])
        if sleeve is None:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        position, perc, add_on = sleeve
        window_perc = perc[(perc.index >= sample_start) & (perc.index <= sample_end)]
        if window_perc.dropna().shape[0] < base.MIN_ROWS:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="fewer than %d returns inside this window" % base.MIN_ROWS,
                )
            )
            continue
        in_window[item["stub"]] = (item, position, window_perc, add_on)

    names = list(in_window)
    returns = pd.DataFrame({name: in_window[name][2] for name in names}).reindex(columns=names)
    weights, idm, raw_idm, variance, top_split = handcraft(returns)
    weight_sum = float(sum(weights.values()))
    vol_names = [
        name for name in names if in_window[name][0]["asset_class"] == "Vol"
    ]
    vol_weight = float(sum(weights[name] for name in vol_names))

    perc_returns = {}
    per_instrument = []
    for name in names:
        item, position, perc, add_on = in_window[name]
        sized_perc = perc * (idm * weights[name])
        sized_position = position[
            (position.index >= sample_start) & (position.index <= sample_end)
        ] * (idm * weights[name])
        perc_returns[name] = sized_perc
        stats = calculate_stats(sized_perc.dropna())
        valid_position = sized_position.dropna()
        priced = item["frame"]["adjusted"].dropna()
        priced = priced[(priced.index >= sample_start) & (priced.index <= sample_end)]
        per_instrument.append(
            dict(
                stub=name,
                market_code=item["market_code"],
                name=item["name"],
                asset_class=item["asset_class"],
                currency=item["currency"],
                multiplier=item["multiplier"],
                source=item["source"],
                weight=weights[name],
                added_on="" if pd.isna(add_on) else str(pd.Timestamp(add_on).date()),
                rows=int(priced.shape[0]),
                start=str(priced.index.min().date()) if len(priced) else "",
                end=str(priced.index.max().date()) if len(priced) else "",
                ann_mean=float(stats["ann_mean"]),
                ann_std=float(stats["ann_std"]),
                sharpe_ratio=float(stats["sharpe_ratio"]),
                max_drawdown=float(stats["max_drawdown"]),
                final_position=float(valid_position.iloc[-1]) if len(valid_position) else None,
                note=item["note"],
            )
        )

    aggregate = pd.DataFrame(perc_returns).sort_index().sum(axis=1, min_count=1).dropna()
    daily, monthly = stats_rows(aggregate)
    summary = dict(
        strategy="Portfolio risk, jumbo portfolio, correlation handcrafted weights",
        method="portfolio_handcrafting.py, portfolio_handcrafting.py",
        book="jumbo portfolio",
        weighting=(
            "Correlation of each instrument's own risk-targeted sub-strategy returns "
            "is clustered into two groups. Each group gets equal risk, and the split "
            "repeats until every group has one or two instruments. The same correlation "
            "sets the IDM, 1/sqrt(w' C w), capped at 2.5."
        ),
        enough_data_for_full_jumbo=len(skipped) == 0 and len(per_instrument) == 102,
        jumbo_instruments=102,
        instruments_run=len(per_instrument),
        skipped=skipped,
        wait_one_month=wait,
        start_rule=rule,
        parameters=dict(
            capital=base.CAPITAL,
            risk_target_tau=base.RISK_TARGET,
            weights="handcrafted from sub-strategy return correlations",
            weight_sum=weight_sum,
            volatility_class_weight=vol_weight,
            volatility_class_weight_source="sum of handcrafted Vol instrument weights",
            volatility_instruments={name: weights[name] for name in vol_names},
            sample_start=str(sample_start.date()),
            sample_end=str(sample_end.date()),
            idm_raw=raw_idm,
            idm_used=idm,
            idm_cap=base.IDM_CAP,
            correlation_variance=variance,
            forecast="none",
            costs="not included; percentage returns are pre-cost",
        ),
        top_cluster_split=[[str(name) for name in group] for group in top_split],
        stats_daily=daily,
        stats_monthly=monthly,
        return_start=str(aggregate.index.min().date()),
        return_end=str(aggregate.index.max().date()),
        return_rows=int(aggregate.shape[0]),
    )
    weight_rows = sorted(per_instrument, key=lambda row: row["weight"], reverse=True)
    lines = [
        "Portfolio risk, jumbo portfolio, correlation handcrafted weights",
        "============================================================",
        "Window %s through %s. Position starts %s."
        % (sample_start.date(), sample_end.date(), rule),
        "Method: portfolio_handcrafting.py, via portfolio_handcrafting.py.",
        "Correlation of each instrument's own risk-targeted return sets the weights and the IDM.",
        "Volatility class weight %.4f%% (%s)."
        % (
            vol_weight * 100,
            ", ".join("%s %.4f%%" % (name, weights[name] * 100) for name in vol_names),
        ),
        "IDM %.3f (raw %.3f, cap %.1f). Ran %d instruments. Skipped %d. Capital %s."
        % (
            idm,
            raw_idm,
            base.IDM_CAP,
            len(per_instrument),
            len(skipped),
            f"{base.CAPITAL:,.0f}",
        ),
        "Weight sum %.6f. Risk target %.0f%%. No forecast and no costs."
        % (weight_sum, base.RISK_TARGET * 100),
        "Returns: %d, %s -> %s."
        % (aggregate.shape[0], aggregate.index.min().date(), aggregate.index.max().date()),
    ]
    lines.extend(format_stats(daily, monthly))
    lines.append("")
    lines.append("Largest weights:")
    for row in weight_rows[:12]:
        lines.append("  %s %s %.4f%%" % (row["stub"], row["name"], row["weight"] * 100))
    lines.append("")
    lines.append("Smallest weights:")
    for row in weight_rows[-8:]:
        lines.append("  %s %s %.4f%%" % (row["stub"], row["name"], row["weight"] * 100))
    lines.append("")
    lines.append("Skipped:")
    if not skipped:
        lines.append("  none")
    for row in skipped:
        lines.append("  %s %s: %s" % (row["market_code"], row["name"], row["reason"]))
    text = "\n".join(lines) + "\n"

    stem = "jumbo_correlation_handcraft_%s_%s" % (label, rule_key)
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    with open(os.path.join(OUT_DIR, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    pd.DataFrame(weight_rows).to_csv(
        os.path.join(OUT_DIR, stem + "_instrument_stats.csv"), index=False
    )
    aggregate.rename("aggregate_perc_return").to_csv(
        os.path.join(OUT_DIR, stem + "_aggregate_returns.csv")
    )
    print(text)
    return summary


def main():
    prepared, skipped_load = load_instruments()
    for wait in (True, False):
        sleeves = {}
        for item in prepared:
            sleeve = sub_strategy(item, wait)
            if sleeve is not None:
                sleeves[item["stub"]] = sleeve
        for sample_start, sample_end, label in WINDOWS:
            run_case(
                prepared,
                sleeves,
                skipped_load,
                sample_start,
                sample_end,
                label,
                wait,
            )


if __name__ == "__main__":
    main()
