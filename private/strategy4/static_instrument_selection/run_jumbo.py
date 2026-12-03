"""
Static instrument selection on the jumbo portfolio.

The rule is chapter4_static_instrument_selection.py. Capital is $50,000,000,
the risk target is 20%, turnover is 5, and every instrument is given a
pre-cost Sharpe of 0.4. The first market must fit a one-fifth slot at an
instrument diversification multiplier of 2.5. Later markets are added while
the selector's expected score stays above 90% of its peak.

Returns run from 2000-01-01 through 2021-12-31. The first 70% of those dates
are the training set. Correlations and the selection use only that set, and
only markets with at least 252 training days are eligible. The last 30% is
the test. Handcrafted weights and the 2.5 multiplier cap are fixed from the
training selection. Reported test returns are before costs.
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

from chapter1 import calculate_stats
from chapter3 import calculate_perc_returns, calculate_position_series_given_variable_risk
from chapter4_handcrafting import correlationEstimate
import chapter4_static_instrument_selection as selector
import run_jumbo_handcraft as base

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(base.ROOT, "private/jumbo_data/meta/instrument_config_jumbo.csv")
MIN_TRAIN_ROWS = 252
TRAIN_FRACTION = 0.70
CAPITAL = 50_000_000
RISK_TARGET = 0.2
TURNOVER = 5
PRE_COST_SR = 0.4
APPROX_INSTRUMENTS = 5
APPROX_IDM = 2.5
ROLLS_BY_CLASS = {"Vol": 12, "OilGas": 12}


def build_universe(mapping):
    config = pd.read_csv(CONFIG).set_index("instrument")
    names, codes = {}, {}
    for _, row in mapping.iterrows():
        if isinstance(row.afts_stub, str) and row.afts_stub:
            names[row.afts_stub] = row.appendix_name
            codes[row.afts_stub] = row.market_code
    fx_cache = {}
    rows, returns, skipped = [], {}, []
    for _, row in mapping.iterrows():
        stub = row.afts_stub
        if not isinstance(stub, str) or not stub:
            skipped.append(dict(market_code=row.market_code, name=row.appendix_name, reason="no price file"))
            continue
        if stub == "gas_last":
            skipped.append(dict(market_code=row.market_code, name=row.appendix_name, reason="no last-day gas series"))
            continue
        if stub not in config.index:
            skipped.append(dict(market_code=row.market_code, name=row.appendix_name, reason="not in jumbo config"))
            continue
        path, _source = base.resolve_price_path(stub)
        if path is None:
            skipped.append(dict(market_code=row.market_code, name=row.appendix_name, reason="no price file"))
            continue
        frame = base.read_price_csv(path)
        if len(frame[["adjusted", "underlying"]].dropna()) < base.MIN_ROWS:
            skipped.append(dict(market_code=row.market_code, name=row.appendix_name, reason="too few prices"))
            continue
        item = dict(currency=str(row.currency).lower(), multiplier=float(row.multiplier), frame=frame)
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
        perc = perc[(perc.index >= base.SAMPLE_START) & (perc.index <= base.SAMPLE_END)]
        if perc.dropna().empty:
            skipped.append(dict(market_code=row.market_code, name=row.appendix_name, reason="no returns"))
            continue
        price = float(frame.loc[: base.SAMPLE_END, "underlying"].dropna().iloc[-1])
        fx_rate = float(fx.reindex(frame.loc[: base.SAMPLE_END].index).ffill().dropna().iloc[-1])
        ann_std = float(pd.Series(risk).dropna().iloc[-1])
        meta = config.loc[stub]
        cash = (
            float(meta.per_block_cost)
            + float(meta.percentage_cost) * price * float(row.multiplier)
            + float(meta.per_trade_cost)
        )
        denom = price * float(row.multiplier) * fx_rate * ann_std
        if denom <= 0 or ann_std <= 0:
            skipped.append(dict(market_code=row.market_code, name=row.appendix_name, reason="bad cost or volatility"))
            continue
        rows.append(
            dict(
                instrument=stub,
                multiplier=float(row.multiplier),
                price=price,
                fx_rate=fx_rate,
                ann_std=ann_std,
                rolls_per_year=ROLLS_BY_CLASS.get(meta.asset_class, 4),
                SR_cost=cash / denom,
                asset_class=meta.asset_class,
            )
        )
        returns[stub] = perc
    return pd.DataFrame(rows).set_index("instrument"), pd.DataFrame(returns).sort_index(), names, codes, skipped


def select_instruments(instrument_config, correlation):
    selected = [
        selector.select_first_static_instrument(
            instrument_config=instrument_config,
            approx_number_of_instruments=APPROX_INSTRUMENTS,
            approx_IDM=APPROX_IDM,
            capital=CAPITAL,
            risk_target=RISK_TARGET,
            position_turnover=TURNOVER,
        )
    ]
    current = selector.calculate_SR_for_selected_instruments(
        selected,
        pre_cost_SR=PRE_COST_SR,
        instrument_config=instrument_config,
        position_turnover=TURNOVER,
        correlation_matrix=correlation,
        capital=CAPITAL,
        risk_target=RISK_TARGET,
    )
    peak = current
    trace = [(selected[0], current)]
    rejected = None
    while current > peak * 0.9:
        nxt = selector.choose_next_instrument(
            selected,
            pre_cost_SR=PRE_COST_SR,
            capital=CAPITAL,
            risk_target=RISK_TARGET,
            instrument_config=instrument_config,
            position_turnover=TURNOVER,
            correlation_matrix=correlation,
        )
        trial = selected + [nxt]
        trial_sr = selector.calculate_SR_for_selected_instruments(
            trial,
            pre_cost_SR=PRE_COST_SR,
            instrument_config=instrument_config,
            position_turnover=TURNOVER,
            correlation_matrix=correlation,
            capital=CAPITAL,
            risk_target=RISK_TARGET,
        )
        if trial_sr <= peak * 0.9:
            rejected = (nxt, trial_sr)
            break
        selected.append(nxt)
        current = trial_sr
        trace.append((nxt, current))
        if current > peak:
            peak = current
    return selected, trace, peak, current, rejected


def portfolio_returns(frame, selected, weights, scale):
    total = None
    sleeves = {}
    for name in selected:
        sleeve = frame[name] * weights[name] * scale
        sleeves[name] = sleeve
        total = sleeve if total is None else total.add(sleeve, fill_value=0.0)
    return total.dropna(), sleeves


def main():
    mapping = pd.read_csv(base.MAPPING)
    instrument_config, panel, names, codes, skipped = build_universe(mapping)
    dates = panel.index
    cut = int(len(dates) * TRAIN_FRACTION)
    train = panel.iloc[:cut]
    test = panel.iloc[cut:]
    eligible = [name for name in instrument_config.index if train[name].dropna().shape[0] >= MIN_TRAIN_ROWS]
    config = instrument_config.loc[eligible]
    corr_values = np.array(train[eligible].corr().fillna(0.0).values, dtype=float, copy=True)
    np.fill_diagonal(corr_values, 1.0)
    correlation = correlationEstimate(pd.DataFrame(corr_values, index=eligible, columns=eligible))
    selected, trace, peak, final_score, rejected = select_instruments(config, correlation)
    weights = selector.calculate_portfolio_weights(selected, correlation)
    raw_idm = selector.calculate_idm(weights, correlation)
    idm = min(raw_idm, base.IDM_CAP)
    train_book, _train_sleeves = portfolio_returns(train, selected, weights, idm)
    test_book, test_sleeves = portfolio_returns(test, selected, weights, idm)
    train_stats = calculate_stats(train_book)
    test_stats = calculate_stats(test_book)
    test_mean = float(test_stats["ann_mean"])

    composition = []
    for step, (name, score) in enumerate(trace, 1):
        sleeve = test_sleeves[name].dropna()
        stats = calculate_stats(sleeve)
        composition.append(
            dict(
                step=step,
                stub=name,
                market_code=codes.get(name, name),
                name=names.get(name, name),
                asset_class=config.loc[name, "asset_class"],
                weight=float(weights[name]),
                scaled_weight=float(weights[name] * idm),
                expected_score=float(score),
                test_ann_mean=float(stats["ann_mean"]),
                test_ann_std=float(stats["ann_std"]),
                test_sharpe=float(stats["sharpe_ratio"]),
                test_return_share=float(stats["ann_mean"] / test_mean) if test_mean else None,
                test_rows=int(sleeve.shape[0]),
            )
        )

    summary = dict(
        method="chapter4 static instrument selection on the jumbo portfolio",
        sample_start=str(base.SAMPLE_START.date()),
        sample_end=str(base.SAMPLE_END.date()),
        train=dict(start=str(train.index.min().date()), end=str(train.index.max().date()), rows=int(len(train))),
        test=dict(start=str(test.index.min().date()), end=str(test.index.max().date()), rows=int(len(test))),
        parameters=dict(
            capital=CAPITAL,
            risk_target=RISK_TARGET,
            turnover=TURNOVER,
            pre_cost_sr=PRE_COST_SR,
            approx_instruments=APPROX_INSTRUMENTS,
            approx_idm=APPROX_IDM,
            idm_raw=float(raw_idm),
            idm_used=float(idm),
            min_train_rows=MIN_TRAIN_ROWS,
        ),
        universe=int(len(instrument_config)),
        eligible=int(len(eligible)),
        skipped=skipped,
        expected_score_peak=float(peak),
        expected_score_selected=float(final_score),
        rejected=None
        if rejected is None
        else dict(
            stub=rejected[0],
            market_code=codes.get(rejected[0], rejected[0]),
            name=names.get(rejected[0], rejected[0]),
            expected_score=float(rejected[1]),
        ),
        train_realized={key: float(value) for key, value in train_stats.items()},
        test_realized={key: float(value) for key, value in test_stats.items()},
        composition=composition,
    )
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    pd.DataFrame(composition).to_csv(os.path.join(OUT_DIR, "selected_instruments.csv"), index=False)

    lines = [
        "Jumbo static instrument selection",
        "=================================",
        "Sample: 2000-01-01 through 2021-12-31. First 70% trains the selection. Last 30% is the test.",
        "Capital %s, risk target %.0f%%, turnover %.0f, assumed pre-cost Sharpe %.1f."
        % (f"{CAPITAL:,.0f}", RISK_TARGET * 100, TURNOVER, PRE_COST_SR),
        "Eligible markets with at least %d training days: %d of %d. Skipped %d."
        % (MIN_TRAIN_ROWS, len(eligible), len(instrument_config), len(skipped)),
        "Train: %s -> %s (%d rows)."
        % (train.index.min().date(), train.index.max().date(), len(train)),
        "Test: %s -> %s (%d rows)."
        % (test.index.min().date(), test.index.max().date(), len(test)),
        "IDM raw %.3f, used %.3f. Selector peak score %.3f. Selected score %.3f."
        % (raw_idm, idm, peak, final_score),
        "",
        "Train, before costs, IDM cap applied: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f"
        % (train_stats["sharpe_ratio"], train_stats["ann_mean"], train_stats["ann_std"]),
        "Test, before costs, IDM cap applied: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f"
        % (test_stats["sharpe_ratio"], test_stats["ann_mean"], test_stats["ann_std"]),
        "",
        "Selected book:",
    ]
    for row in composition:
        lines.append(
            "  %2d  %s %s [%s] weight %.2f%%, test Sharpe %.2f, test ann %.3f, share of test return %.1f%%"
            % (
                row["step"],
                row["market_code"],
                row["name"],
                row["asset_class"],
                row["weight"] * 100,
                row["test_sharpe"],
                row["test_ann_mean"],
                row["test_return_share"] * 100,
            )
        )
    if rejected:
        lines.append(
            "Rejected next: %s %s, selector score %.3f."
            % (codes.get(rejected[0], rejected[0]), names.get(rejected[0], rejected[0]), rejected[1])
        )
    if skipped:
        lines.extend(["", "Skipped:"])
        for row in skipped:
            lines.append("  %s %s: %s" % (row["market_code"], row["name"], row["reason"]))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
