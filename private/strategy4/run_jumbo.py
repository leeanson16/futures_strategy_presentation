"""
Strategy 4 on the Appendix C jumbo portfolio.

Uses the chapter 4 risk-targeting rules: equal instrument weights, an
instrument diversification multiplier from the correlation of returns,
20% risk target, and $50,000,000 capital. Percentage returns are before costs.

Edited copy for a private run. The book handcrafted jumbo weights are not
in this repository, so weights are equal across the instruments that have prices.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from chapter1 import BUSINESS_DAYS_IN_YEAR, calculate_stats
from chapter3 import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
    standardDeviation,
)
from chapter4_static_instrument_selection import div_multiplier_from_np

ROOT = "/workspace"
REPAIRED_PRICES = "/tmp/jumbo-fixed/private/jumbo_data/prices"
FX_DIR = os.path.join(ROOT, "private/jumbo_data/fx")
MAPPING = os.path.join(ROOT, "private/jumbo_data/meta/mapping_appendix_c_to_pst.csv")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Jumbo copies of these markets were removed. Use the shipped sample instead.
SHIPPED_SUBSTITUTES = {
    "us2": ("us2.csv", None),
    "us5": ("us5.csv", None),
    "us10": ("us10.csv", None),
    "eurostx": ("eurostx.csv", None),
    "sp500_micro": ("sp500.csv", None),
    "vix": ("vix1.csv", "shipped vix1, the front VIX tenor, stands in for jumbo vix"),
    "gas_us_mini": ("gas.csv", "shipped gas stands in for Henry Hub mini; gas_last is omitted"),
}

CAPITAL = 50_000_000
RISK_TARGET = 0.2
IDM_CAP = 2.5
MIN_ROWS = 60


def read_price_csv(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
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
    repaired = os.path.join(REPAIRED_PRICES, "%s.csv" % stub)
    if os.path.exists(repaired):
        return repaired, "jumbo"
    if stub in SHIPPED_SUBSTITUTES:
        return os.path.join(ROOT, SHIPPED_SUBSTITUTES[stub][0]), "shipped_substitute"
    return None, "missing"


def main():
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
        if stub == "gas_last":
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.appendix_name,
                    reason="jumbo gas_last was removed and there is no separate shipped last-day gas series",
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
                note=SHIPPED_SUBSTITUTES.get(stub, (None, None))[1],
            )
        )

    names = [item["stub"] for item in instruments]
    weight = 1.0 / len(names)
    weights = {name: weight for name in names}

    percent_changes = {}
    for item in instruments:
        frame = item["frame"]
        change = frame["adjusted"].diff() / frame["underlying"].shift(1)
        percent_changes[item["stub"]] = change
    returns = pd.DataFrame(percent_changes).sort_index(axis=1)
    correlation = np.array(returns.corr().loc[names, names].fillna(0.0).values, dtype=float, copy=True)
    np.fill_diagonal(correlation, 1.0)
    raw_idm = float(div_multiplier_from_np(np.full(len(names), weight), correlation))
    idm = min(raw_idm, IDM_CAP)

    fx_cache = {}
    perc_returns = {}
    positions = {}
    per_instrument = []
    for item in instruments:
        frame = item["frame"]
        adjusted = frame["adjusted"]
        underlying = frame["underlying"]
        risk = standardDeviation(
            adjusted_price=adjusted,
            current_price=underlying,
            use_perc_returns=True,
            annualise_stdev=True,
        )
        currency = item["currency"]
        if currency == "usd":
            fx = pd.Series(1.0, index=adjusted.index)
        else:
            if currency not in fx_cache:
                raw_fx = read_fx(currency)
                raw_fx.index = raw_fx.index.normalize()
                raw_fx = raw_fx.groupby(level=0).last()
                fx_cache[currency] = raw_fx
            fx = fx_cache[currency].reindex(adjusted.index.normalize()).ffill()
            fx.index = adjusted.index
        position = calculate_position_series_given_variable_risk(
            capital=CAPITAL * idm * weight,
            risk_target_tau=RISK_TARGET,
            fx=fx,
            multiplier=item["multiplier"],
            instrument_risk=risk,
        )
        perc = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=adjusted,
            multiplier=item["multiplier"],
            fx_series=fx,
            capital_required=CAPITAL,
        )
        valid_position = position.dropna()
        if valid_position.empty or perc.dropna().empty:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        positions[item["stub"]] = position
        perc_returns[item["stub"]] = perc
        stats = calculate_stats(perc.dropna())
        per_instrument.append(
            dict(
                stub=item["stub"],
                market_code=item["market_code"],
                name=item["name"],
                currency=item["currency"],
                multiplier=item["multiplier"],
                source=item["source"],
                weight=weight,
                rows=int(frame["adjusted"].dropna().shape[0]),
                start=str(frame.index.min().date()),
                end=str(frame.index.max().date()),
                ann_mean=float(stats["ann_mean"]),
                ann_std=float(stats["ann_std"]),
                sharpe_ratio=float(stats["sharpe_ratio"]),
                max_drawdown=float(stats["max_drawdown"]),
                final_position=float(valid_position.iloc[-1]),
                note=item["note"],
            )
        )

    returns_frame = pd.DataFrame(perc_returns).sort_index()
    aggregate = returns_frame.sum(axis=1, min_count=1)
    aggregate_stats = calculate_stats(aggregate.dropna())
    aggregate_row = {key: float(value) for key, value in aggregate_stats.items()}

    summary = dict(
        strategy="Strategy four, jumbo portfolio",
        enough_data_for_full_appendix_c=False,
        appendix_c_instruments=102,
        instruments_run=len(per_instrument),
        skipped=skipped,
        parameters=dict(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            weights="equal",
            idm_raw=raw_idm,
            idm_used=idm,
            idm_cap=IDM_CAP,
            costs="not included; chapter 4 percentage returns are pre-cost",
        ),
        aggregate=aggregate_row,
        data_notes=[
            "Repaired jumbo prices are used where the file is still in the jumbo set.",
            "us2, us5, us10, eurostx, sp500, vix1, and gas come from the shipped CSVs because those jumbo copies were removed.",
            "gas_last is omitted so shipped gas is not counted twice.",
            "LIW (live symbol YIW), N1U (live symbol YIY), NIFTY, and RY have no source prices.",
            "Equal weights are used. The book handcrafted jumbo weight table is not in this repository.",
            "EUR FX uses the jumbo eur_fx file, which runs past the shipped EUR sample.",
        ],
    )
    with open(os.path.join(OUT_DIR, "jumbo_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    pd.DataFrame(per_instrument).to_csv(
        os.path.join(OUT_DIR, "jumbo_instrument_stats.csv"), index=False
    )
    aggregate.rename("aggregate_perc_return").to_csv(
        os.path.join(OUT_DIR, "jumbo_aggregate_returns.csv")
    )

    lines = [
        "Strategy 4 jumbo portfolio",
        "==========================",
        "Enough for the full 102-market Appendix C book test: no.",
        "Ran %d instruments. Skipped %d." % (len(per_instrument), len(skipped)),
        "Capital %s, risk target %.0f%%, equal weights, IDM %.3f (raw %.3f, cap %.1f)."
        % (f"{CAPITAL:,.0f}", RISK_TARGET * 100, idm, raw_idm, IDM_CAP),
        "Pre-cost.",
        "",
        "Aggregate Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f, max_drawdown=%.4f"
        % (
            aggregate_row["sharpe_ratio"],
            aggregate_row["ann_mean"],
            aggregate_row["ann_std"],
            aggregate_row["max_drawdown"],
        ),
        "Return rows: %d, %s -> %s"
        % (
            int(aggregate.dropna().shape[0]),
            str(aggregate.dropna().index.min().date()),
            str(aggregate.dropna().index.max().date()),
        ),
        "",
        "Skipped:",
    ]
    for row in skipped:
        lines.append("  %s %s: %s" % (row["market_code"], row["name"], row["reason"]))
    lines.append("")
    lines.append("Shipped substitutes:")
    for row in per_instrument:
        if row["source"] == "shipped_substitute":
            lines.append(
                "  %s from shipped, %s -> %s" % (row["stub"], row["start"], row["end"])
            )
    with open(os.path.join(OUT_DIR, "jumbo_summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
