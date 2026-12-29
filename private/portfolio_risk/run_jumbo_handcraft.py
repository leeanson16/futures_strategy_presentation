"""
Portfolio risk on the Appendix C jumbo portfolio, with handcrafted weights.

Handcrafting follows portfolio_handcrafting.py, the code for book pages 141-145:
cluster the correlation of instrument sub-strategy returns into two groups,
give each group equal risk, and repeat until every group has one or two
instruments. The instrument diversification multiplier is 1 / sqrt(w' C w),
capped at 2.5. Risk target is 20% and capital is $50,000,000. Percentage
returns are before costs.

Edited copy for a private run. The published jumbo weight table is not in
the spreadsheets, so these weights are calculated from the available data.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from book_stats import calculate_stats
from variable_risk import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
    standardDeviation,
)
from portfolio_handcrafting import (
    correlationEstimate,
    cluster_correlation_matrix,
    handcraftPortfolio,
)
from static_instrument_selection import div_multiplier_from_np

ROOT = "/workspace"
JUMBO_PRICES = os.path.join(ROOT, "private/jumbo_data/prices")
FX_DIR = os.path.join(ROOT, "private/jumbo_data/fx")
MAPPING = os.path.join(ROOT, "private/jumbo_data/meta/mapping_appendix_c_to_pst.csv")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Jumbo copies of these markets were removed or truncated. Use the shipped sample.
SHIPPED_SUBSTITUTES = {
    "us2": ("us2.csv", None),
    "us5": ("us5.csv", None),
    "us10": ("us10.csv", None),
    "eurostx": ("eurostx.csv", None),
    "sp500_micro": ("sp500.csv", None),
    "vix": ("vix1.csv", "shipped vix1, the front VIX tenor, stands in for jumbo vix"),
    "gas_us_mini": ("gas.csv", "shipped gas stands in for Henry Hub mini"),
}

CAPITAL = 50_000_000
RISK_TARGET = 0.2
IDM_CAP = 2.5
MIN_ROWS = 60
# Every strategy backtest uses this window. Earlier prices stay available for
# the volatility estimate. Reported returns start on SAMPLE_START.
SAMPLE_START = pd.Timestamp("2000-01-01")
SAMPLE_END = pd.Timestamp("2021-12-31")
# Note 91. Every later strategy uses this weight when a volatility
# instrument is in the book. The other asset classes share the rest equally.
# A book with no volatility instrument, or with only one instrument, leaves
# the weight unused.
VOLATILITY_GROUP = "Volatility"
VOLATILITY_WEIGHT = 0.054


def group_risk_shares(active_groups):
    if VOLATILITY_GROUP in active_groups and len(active_groups) > 1:
        others = [group for group in active_groups if group != VOLATILITY_GROUP]
        other_share = (1.0 - VOLATILITY_WEIGHT) / len(others)
        shares = {group: other_share for group in others}
        shares[VOLATILITY_GROUP] = VOLATILITY_WEIGHT
        return shares
    share = 1.0 / len(active_groups)
    return {group: share for group in active_groups}


def first_populated_date(named_returns, group_of):
    """First date on which every group already has a return."""
    grouped = {}
    for name, series in named_returns.items():
        grouped.setdefault(group_of(name), []).append(series.notna())
    firsts = []
    for masks in grouped.values():
        present = pd.concat(masks, axis=1).any(axis=1)
        present = present[present]
        if present.empty:
            continue
        firsts.append(present.index.min())
    if not firsts:
        raise RuntimeError("no date when every group has a return")
    return max(firsts)


def read_price_csv(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.loc[:SAMPLE_END]
    return frame


def read_fx(currency):
    path = os.path.join(FX_DIR, "%s_fx.csv" % currency.lower())
    if not os.path.exists(path):
        path = os.path.join(ROOT, "%s_fx.csv" % currency.lower())
    frame = pd.read_csv(path)
    series = pd.Series(
        pd.to_numeric(frame["price"], errors="coerce").values,
        index=pd.to_datetime(frame["index"], format="mixed"),
    )
    series = series.sort_index()
    series = series[~series.index.duplicated(keep="last")]
    return series


def resolve_price_path(stub):
    if stub in SHIPPED_SUBSTITUTES:
        return os.path.join(ROOT, SHIPPED_SUBSTITUTES[stub][0]), "shipped_substitute"
    jumbo = os.path.join(JUMBO_PRICES, "%s.csv" % stub)
    if os.path.exists(jumbo):
        return jumbo, "jumbo"
    return None, "missing"


def fx_for_instrument(currency, index, fx_cache):
    if currency == "usd":
        return pd.Series(1.0, index=index)
    if currency not in fx_cache:
        raw_fx = read_fx(currency)
        raw_fx.index = raw_fx.index.normalize()
        raw_fx = raw_fx.groupby(level=0).last()
        fx_cache[currency] = raw_fx
    fx = fx_cache[currency].reindex(index.normalize()).ffill()
    fx.index = index
    return fx


def instrument_risk_and_fx(item, fx_cache):
    frame = item["frame"]
    risk = standardDeviation(
        adjusted_price=frame["adjusted"],
        current_price=frame["underlying"],
        use_perc_returns=True,
        annualise_stdev=True,
    )
    fx = fx_for_instrument(item["currency"], frame["adjusted"].index, fx_cache)
    return risk, fx


def position_after_one_month(position, price_index):
    # Trade from the first date that is one calendar month after the first price.
    # Prices inside that month stay in the volatility estimate.
    first = price_index.dropna().index.min()
    add_on = first + pd.DateOffset(months=1)
    held = position.copy()
    held.loc[held.index < add_on] = np.nan
    return held, pd.Timestamp(add_on)


def main():
    global SAMPLE_START, SAMPLE_END
    # This run only. The module constants stay 2000-01-01 through 2021-12-31
    # for the other strategies that import them.
    SAMPLE_START = pd.Timestamp("1970-01-01")
    SAMPLE_END = pd.Timestamp("2022-12-31")
    config = pd.read_csv(
        os.path.join(ROOT, "private/jumbo_data/meta/instrument_config_jumbo.csv")
    )
    asset_class = dict(zip(config.instrument, config.asset_class))
    mapping = pd.read_csv(MAPPING)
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
        path, source = resolve_price_path(stub)
        if path is None:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.appendix_name,
                    reason="no price file",
                )
            )
            continue
        frame = read_price_csv(path)
        usable = frame[["adjusted", "underlying"]].dropna()
        if len(usable) < MIN_ROWS:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.appendix_name,
                    reason="fewer than %d aligned prices" % MIN_ROWS,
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
                path=path,
                frame=frame,
                asset_class=asset_class.get(stub),
                note=SHIPPED_SUBSTITUTES.get(stub, (None, None))[1],
            )
        )

    fx_cache = {}
    # Sub-strategy returns: each instrument run on its own at the risk target.
    # Pages 141-145 cluster these returns, not the raw price changes.
    sub_returns = {}
    prepared = []
    for item in instruments:
        risk, fx = instrument_risk_and_fx(item, fx_cache)
        position = calculate_position_series_given_variable_risk(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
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
            capital_required=CAPITAL,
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
    handcrafted = handcraftPortfolio(correlationEstimate(corr_frame)).weights()
    weights = {name: float(handcrafted[name]) for name in names}
    weight_sum = float(sum(weights.values()))
    vol_names = [item["stub"] for item in prepared if item["asset_class"] == "Vol"]
    vol_weight = float(sum(weights[name] for name in vol_names))
    top_split = cluster_correlation_matrix(correlationEstimate(corr_frame))

    weight_vector = np.array([weights[name] for name in names], dtype=float)
    variance = float(weight_vector.dot(corr_values).dot(weight_vector))
    if variance <= 0:
        raw_idm = IDM_CAP
    else:
        raw_idm = float(div_multiplier_from_np(weight_vector, corr_values))
    idm = min(raw_idm, IDM_CAP)

    perc_returns = {}
    positions = {}
    per_instrument = []
    for item in prepared:
        name = item["stub"]
        position = calculate_position_series_given_variable_risk(
            capital=CAPITAL * idm * weights[name],
            risk_target_tau=RISK_TARGET,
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
            capital_required=CAPITAL,
        )
        perc = perc[(perc.index >= SAMPLE_START) & (perc.index <= SAMPLE_END)]
        position = position[(position.index >= SAMPLE_START) & (position.index <= SAMPLE_END)]
        positions[name] = position
        perc_returns[name] = perc
        stats = calculate_stats(perc.dropna())
        valid_position = position.dropna()
        priced = item["frame"]["adjusted"].dropna()
        priced = priced[(priced.index >= SAMPLE_START) & (priced.index <= SAMPLE_END)]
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

    returns_frame = pd.DataFrame(perc_returns).sort_index()
    aggregate = returns_frame.sum(axis=1, min_count=1).dropna()
    aggregate_stats = calculate_stats(aggregate)
    aggregate_row = {key: float(value) for key, value in aggregate_stats.items()}

    windows = {}
    for label, start in (("from_2000", "2000-01-01"), ("from_2010", "2010-01-01"), ("from_2015", "2015-01-01")):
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
        strategy="Portfolio risk, jumbo portfolio, handcrafted weights",
        method="portfolio_handcrafting.py, book pages 141-145",
        enough_data_for_full_appendix_c=len(skipped) == 0 and len(per_instrument) == 102,
        appendix_c_instruments=102,
        instruments_run=len(per_instrument),
        skipped=skipped,
        parameters=dict(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            weights="handcrafted from sub-strategy return correlations",
            weight_sum=weight_sum,
            volatility_class_weight=vol_weight,
            volatility_instruments={name: weights[name] for name in vol_names},
            sample_start=str(SAMPLE_START.date()),
            sample_end=str(SAMPLE_END.date()),
            idm_raw=raw_idm,
            idm_used=idm,
            idm_cap=IDM_CAP,
            correlation_variance=variance,
            costs="not included; portfolio risk percentage returns are pre-cost",
        ),
        top_cluster_split=[[str(name) for name in group] for group in top_split],
        aggregate=aggregate_row,
        aggregate_windows=windows,
        data_notes=[
            "Weights come from recursive two-group clustering of instrument sub-strategy returns.",
            "Each final group of one or two instruments receives equal risk.",
            "26 jumbo price files that were cut off at 256 KiB were rebuilt from the source hourly adjusted and multiple prices, taking the first bar of each date, and saved back under private/jumbo_data/prices.",
            "us2, us5, us10, eurostx, sp500, vix1, and gas come from the shipped CSVs.",
            "HH uses gas_last.csv. Henry Hub mini still uses the shipped gas file.",
            "LIW is stub liw, N1U is stub n1u, NIFTY is stub nifty, and RY is stub ry.",
            "Reported returns run from 1970-01-01 through 2022-12-31.",
            "An instrument is added on the first date at least one calendar month after its first price. Earlier prices stay in the volatility estimate and are not traded.",
            "The volatility class weight is the sum of the handcrafted weights of the Vol instruments. It is not set to 5.4%.",
        ],
    )
    with open(os.path.join(OUT_DIR, "jumbo_handcraft_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    weight_rows = sorted(per_instrument, key=lambda row: row["weight"], reverse=True)
    pd.DataFrame(weight_rows).to_csv(
        os.path.join(OUT_DIR, "jumbo_handcraft_instrument_stats.csv"), index=False
    )
    aggregate.rename("aggregate_perc_return").to_csv(
        os.path.join(OUT_DIR, "jumbo_handcraft_aggregate_returns.csv")
    )

    lines = [
        "Portfolio risk jumbo portfolio, handcrafted weights",
        "==============================================",
        "Method: book pages 141-145, via portfolio_handcrafting.py.",
        "Sample: 1970-01-01 through 2022-12-31.",
        "An instrument is added once it has one calendar month of prices.",
        "Enough for the full 102-market Appendix C book test: %s."
        % ("yes" if len(skipped) == 0 and len(per_instrument) == 102 else "no"),
        "Ran %d instruments. Skipped %d." % (len(per_instrument), len(skipped)),
        "Capital %s, risk target %.0f%%, handcrafted weights (sum %.6f), IDM %.3f (raw %.3f, cap %.1f)."
        % (f"{CAPITAL:,.0f}", RISK_TARGET * 100, weight_sum, idm, raw_idm, IDM_CAP),
        "Pre-cost. Correlation input is each instrument's own risk-targeted return.",
        "Volatility class weight: %.4f%% (%s)."
        % (
            vol_weight * 100,
            ", ".join("%s %.4f%%" % (name, weights[name] * 100) for name in vol_names),
        ),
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
        % (
            int(aggregate.shape[0]),
            str(aggregate.index.min().date()),
            str(aggregate.index.max().date()),
        ),
        "From 2000 Sharpe=%.4f. From 2010 Sharpe=%.4f. From 2015 Sharpe=%.4f."
        % (
            windows["from_2000"]["sharpe_ratio"],
            windows["from_2010"]["sharpe_ratio"],
            windows["from_2015"]["sharpe_ratio"],
        ),
        "",
        "Largest weights:",
    ]
    for row in weight_rows[:12]:
        lines.append("  %s %s %.4f%%" % (row["stub"], row["name"], row["weight"] * 100))
    lines.append("")
    lines.append("Smallest weights:")
    for row in weight_rows[-8:]:
        lines.append("  %s %s %.4f%%" % (row["stub"], row["name"], row["weight"] * 100))
    lines.append("")
    lines.append("Skipped:")
    for row in skipped:
        lines.append("  %s %s: %s" % (row["market_code"], row["name"], row["reason"]))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "jumbo_handcraft_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
