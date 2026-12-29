"""
Shared pieces for an expanding my-portfolio run with correlation weights.

The jumbo book is loaded by the strategy runner. The twelve copied markets
that are not already in jumbo are added here. Instrument weights come from
the in-sample correlation of Portfolio risk unit returns, using the portfolio risk
handcraft. Those handcrafted weights are kept, so the volatility class
weight is the sum of the volatility instrument weights.
"""

import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))

from performance_stats import MONTH
from portfolio_handcrafting import correlationEstimate, handcraftPortfolio
import run_jumbo_handcraft as base

COSTS = os.path.join(ROOT, "private/my_portfolio/costs.csv")
MARKET_PRICES = os.path.join(ROOT, "private/market_data/prices")

ADDED_GROUPS = {
    "euribor": ("Bonds and interest rates", "Short-term interest rates"),
    "sonia3": ("Bonds and interest rates", "Short-term interest rates"),
    "gilt": ("Bonds and interest rates", "Europe government"),
    "cad10": ("Bonds and interest rates", "North America government"),
    "aus10": ("Bonds and interest rates", "Asia government"),
    "ftse100": ("Equity", "Europe indexes"),
    "hang": ("Equity", "Asia indexes"),
    "spi200": ("Equity", "Asia indexes"),
    "msciem": ("Equity", "Asia indexes"),
    "sugar11": ("Agricultural", "Softs"),
    "cotton2": ("Agricultural", "Softs"),
    "gas_nl": ("Energies", "Natural gas"),
}


def added_cash_cost(row):
    # The copied file stores the spread in price points and the commission in cash.
    commission = max(
        float(row.per_block_cost),
        float(row.per_trade_cost),
        float(row.percentage_cost),
    )
    return float(row.spread_cost) * float(row.multiplier) + commission


def read_price_csv(path):
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame


def load_added(with_carry, carry_reader=None, exclude_groups=()):
    costs = pd.read_csv(COSTS).set_index("instrument")
    instruments = []
    skipped = []
    for stub, (group, subgroup) in ADDED_GROUPS.items():
        path = os.path.join(MARKET_PRICES, "%s.csv" % stub)
        if not os.path.exists(path):
            skipped.append(dict(market_code=stub, name=stub, reason="no price file"))
            continue
        frame = read_price_csv(path)
        usable = frame[["adjusted", "underlying"]].dropna()
        if len(usable) < base.MIN_ROWS:
            skipped.append(
                dict(
                    market_code=stub,
                    name=stub,
                    reason="fewer than %d aligned prices" % base.MIN_ROWS,
                )
            )
            continue
        if group in exclude_groups:
            skipped.append(
                dict(
                    market_code=stub,
                    name=stub,
                    reason="FX and metals are excluded from the seasonality set",
                )
            )
            continue
        carry_path = os.path.join(MARKET_PRICES, "%s_carry.csv" % stub)
        if with_carry and not os.path.exists(carry_path):
            skipped.append(dict(market_code=stub, name=stub, reason="no carry file"))
            continue
        carry = None
        if carry_reader is not None:
            carry = carry_reader(carry_path)
            if carry is None:
                skipped.append(dict(market_code=stub, name=stub, reason="no carry file"))
                continue
        row = costs.loc[stub]
        item = dict(
            stub=stub,
            market_code=row.symbol,
            name=row.description,
            currency=str(row.currency).lower(),
            multiplier=float(row.multiplier),
            source="market_data",
            path=path,
            frame=usable,
            group=group,
            subgroup=subgroup,
            per_block=added_cash_cost(row),
            percentage=0.0,
            per_trade=0.0,
            note=None,
        )
        if with_carry:
            item["carry_path"] = carry_path
        if carry is not None:
            item["carry"] = carry
        instruments.append(item)
    return instruments, skipped


def load_strategy(path, name):
    # Each strategy folder has a jumbo runner with the same module name.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_book(strategy, with_carry, carry_reader=None, exclude_groups=()):
    instruments, skipped = strategy.load_book()
    added, added_skipped = load_added(
        with_carry, carry_reader=carry_reader, exclude_groups=exclude_groups
    )
    return instruments + added, skipped + added_skipped


def correlation_matrix(unit_returns, names):
    sample = unit_returns.reindex(columns=names)
    corr = sample.corr().reindex(index=names, columns=names)
    corr_values = np.array(corr.fillna(0.0).values, dtype=float, copy=True)
    np.fill_diagonal(corr_values, 1.0)
    return corr_values


def handcraft_weights(corr_values, names):
    # One or two instruments are not clustered. Each then gets an equal share.
    corr_frame = pd.DataFrame(corr_values, index=names, columns=names)
    handcrafted = handcraftPortfolio(correlationEstimate(corr_frame)).weights()
    return {name: float(handcrafted[name]) for name in names}


def weights_for(prepared, in_sample):
    names = [item["stub"] for item in prepared]
    corr_values = correlation_matrix(in_sample, names)
    weights = handcraft_weights(corr_values, names)
    by_group = {}
    for item in prepared:
        by_group[item["group"]] = by_group.get(item["group"], 0.0) + weights[item["stub"]]
    vol_names = [
        item["stub"] for item in prepared if item["group"] == base.VOLATILITY_GROUP
    ]
    vol_weight = None
    if vol_names:
        vol_weight = float(sum(weights[name] for name in vol_names))
    return weights, by_group, list(by_group), vol_weight


def expanding_windows(
    strategy,
    prepared,
    unit_returns,
    prices,
    sample_start,
    sample_end,
    extra_ok=None,
    skip_empty=False,
):
    prices = prices.loc[prices.index <= sample_end]
    if len(prices) == 0:
        raise ValueError("No prices inside the sample")
    in_sample_year, warmup_end = strategy.first_in_sample_year(prices, sample_start, sample_end)
    first_year = in_sample_year
    last_year = strategy.last_complete_year(prices, sample_end)
    windows = []
    stitched = []
    stitched_precost = []
    weight_rows = []
    while in_sample_year + 1 <= last_year:
        out_sample_year = in_sample_year + 1
        in_sample_start = strategy.year_start(first_year)
        in_sample_end = strategy.year_end(in_sample_year)
        out_sample_start = strategy.year_start(out_sample_year)
        out_sample_end = strategy.year_end(out_sample_year)

        # Weights, correlation, and IDM use in-sample Portfolio risk unit returns only.
        in_sample = unit_returns.loc[
            (unit_returns.index >= in_sample_start) & (unit_returns.index <= in_sample_end)
        ]
        eligible = []
        for item in prepared:
            if item["added_on"] > in_sample_end:
                continue
            observed = in_sample[item["stub"]].dropna()
            if observed.empty:
                continue
            oos_prices = item["frame"].loc[
                (item["frame"].index >= out_sample_start) & (item["frame"].index <= out_sample_end)
            ]
            if oos_prices.empty:
                continue
            if extra_ok is not None and not extra_ok(item, in_sample_end):
                continue
            eligible.append(item)
        if not eligible:
            if skip_empty:
                # The seasonality set can have no eligible instrument in an early year.
                in_sample_year += 1
                continue
            raise ValueError("No instrument is eligible for out-of-sample year %d" % out_sample_year)

        weights, shares, active_groups, vol_weight = weights_for(eligible, in_sample)
        idm, raw_idm, variance = strategy.correlation_idm(in_sample, weights)
        cost_returns = {}
        plain_returns = {}
        for item in eligible:
            scale = weights[item["stub"]] * idm
            with_costs, precost = strategy.instrument_returns(
                item, scale, in_sample_end, out_sample_end
            )
            cost_returns[item["stub"]] = with_costs
            plain_returns[item["stub"]] = precost
        reported = pd.DataFrame(cost_returns).sort_index().sum(axis=1, min_count=1)
        reported = reported[
            (reported.index >= out_sample_start) & (reported.index <= out_sample_end)
        ].dropna()
        reported_precost = pd.DataFrame(plain_returns).sort_index().sum(axis=1, min_count=1)
        reported_precost = reported_precost[
            (reported_precost.index >= out_sample_start) & (reported_precost.index <= out_sample_end)
        ].dropna()
        stitched.append(reported)
        stitched_precost.append(reported_precost)
        weight_row = dict(out_sample_year=out_sample_year)
        weight_row.update(weights)
        weight_rows.append(weight_row)
        windows.append(
            dict(
                in_sample_start=str(in_sample_start.date()),
                in_sample_end=str(in_sample_end.date()),
                in_sample_years=in_sample_year - first_year + 1,
                out_sample_year=out_sample_year,
                out_sample_start=str(reported.index.min().date()),
                out_sample_end=str(reported.index.max().date()),
                out_sample_rows=int(reported.shape[0]),
                instruments=len(weights),
                active_groups=active_groups,
                group_shares=shares,
                volatility_weight=vol_weight,
                weights=weights,
                idm_raw=raw_idm,
                idm_used=idm,
                correlation_variance=variance,
                stats_natural=strategy.stats_row(reported),
                stats_monthly=strategy.stats_row(reported, MONTH),
                stats_natural_precost=strategy.stats_row(reported_precost),
            )
        )
        in_sample_year += 1
    if not stitched:
        raise ValueError("No out-of-sample year had an eligible instrument")
    stitched_returns = pd.concat(stitched).sort_index()
    stitched_returns = stitched_returns[~stitched_returns.index.duplicated(keep="last")]
    stitched_plain = pd.concat(stitched_precost).sort_index()
    stitched_plain = stitched_plain[~stitched_plain.index.duplicated(keep="last")]
    return (
        windows,
        stitched_returns,
        stitched_plain,
        warmup_end,
        first_year,
        last_year,
        prices,
        weight_rows,
    )


def traded_series_empty(ready, position_key):
    series = ready.get(position_key)
    return series is None or series.dropna().empty


def prepare_book(strategy, instruments, position_key):
    fx_cache = {}
    prepared = []
    skipped = []
    unit_returns = {}
    for item in instruments:
        ready = strategy.prepare_instrument(item, fx_cache)
        if ready["unit_position"].dropna().empty or ready["unit_return"].dropna().empty:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        if traded_series_empty(ready, position_key):
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="strategy position produced no values",
                )
            )
            continue
        unit_returns[ready["stub"]] = ready["unit_return"]
        prepared.append(ready)
    return prepared, skipped, pd.DataFrame(unit_returns).sort_index()


def write_run(strategy, prepared, unit_returns, prices, skipped, spec):
    sample_start = pd.Timestamp("1970-01-01")
    price_index = prepared[0]["frame"].index
    for item in prepared[1:]:
        price_index = price_index.union(item["frame"].index)
    sample_prices = prices if prices is not None else pd.DataFrame(index=price_index.sort_values())
    sample_end = sample_prices.index.max()
    (
        windows,
        stitched,
        stitched_precost,
        warmup_end,
        first_year,
        last_year,
        sample_prices,
        weight_rows,
    ) = expanding_windows(
        strategy,
        prepared,
        unit_returns,
        sample_prices,
        sample_start,
        sample_end,
        extra_ok=spec.get("extra_ok"),
        skip_empty=spec.get("skip_empty", False),
    )
    stitched_daily = strategy.stats_row(stitched)
    stitched_monthly = strategy.stats_row(stitched, MONTH)
    precost_daily = strategy.stats_row(stitched_precost)
    out_dir = spec["out_dir"]
    stem = "my_portfolio_expanding_stitched_1970_latest_corr"

    rows = []
    for window in windows:
        row = dict(
            in_sample_start=window["in_sample_start"],
            in_sample_end=window["in_sample_end"],
            in_sample_years=window["in_sample_years"],
            out_sample_year=window["out_sample_year"],
            out_sample_rows=window["out_sample_rows"],
            instruments=window["instruments"],
            volatility_weight=window["volatility_weight"],
            idm_raw=window["idm_raw"],
            idm_used=window["idm_used"],
            precost_daily_sharpe=window["stats_natural_precost"]["sharpe_ratio"],
        )
        for key in strategy.STAT_KEYS:
            row["daily_" + key] = window["stats_natural"][key]
            row["monthly_" + key] = window["stats_monthly"][key]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, stem + "_windows.csv"), index=False)
    stitched.rename("stitched_perc_return").to_csv(os.path.join(out_dir, stem + "_returns.csv"))
    pd.DataFrame(weight_rows).to_csv(os.path.join(out_dir, stem + "_weights.csv"), index=False)

    first_vol_year = None
    for window in windows:
        if window["volatility_weight"]:
            first_vol_year = window["out_sample_year"]
            break

    summary = dict(
        strategy=spec["strategy"],
        method=spec["method"],
        fix_volatility_class=False,
        volatility_class="volatility class from the handcrafted weights",
        volatility_weight_rule="sum of the handcrafted weights of the volatility instruments",
        weighting=(
            "Correlation of in-sample Portfolio risk unit returns is clustered into two "
            "groups. Each group gets equal risk, and the split repeats until every "
            "group has one or two instruments. The handcrafted weights are kept."
        ),
        requested_start=str(sample_start.date()),
        requested_end="latest",
        latest_price=str(sample_end.date()),
        data_start=str(sample_prices.index.min().date()),
        data_end=str(sample_prices.index.max().date()),
        warmup_end=str(warmup_end.date()),
        first_in_sample_year=first_year,
        last_out_sample_year=last_year,
        window_count=len(windows),
        first_out_sample_year_with_volatility=first_vol_year,
        stitched_start=str(stitched.index.min().date()),
        stitched_end=str(stitched.index.max().date()),
        stitched_rows=int(stitched.shape[0]),
        instruments_loaded=len(prepared),
        skipped=skipped,
        capital=base.CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        idm_cap=base.IDM_CAP,
        costs=spec["costs"],
        added_groups=ADDED_GROUPS,
        data_notes=spec["data_notes"],
        stitched_out_sample_stats_natural=stitched_daily,
        stitched_out_sample_stats_monthly=stitched_monthly,
        stitched_out_sample_stats_natural_precost=precost_daily,
        windows=windows,
    )
    with open(os.path.join(out_dir, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        spec["title"],
        "======================================================",
        "Requested window: %s through latest, %s." % (sample_start.date(), sample_end.date()),
        "My portfolio dates %s -> %s. The sample starts on the requested date, or on the first price if prices begin later."
        % (sample_prices.index.min().date(), sample_prices.index.max().date()),
        "Loaded %d instruments. Skipped %d." % (len(prepared), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM capped at %.1f."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, base.IDM_CAP),
        "The handcrafted weights are kept. When the volatility class is active, its weight is the sum of the handcrafted weights of the volatility instruments.",
        "Weights come from the in-sample correlation of Portfolio risk unit returns. That correlation is clustered into two groups, each group gets equal risk, and the split repeats until every group has one or two instruments.",
        spec["rule_line"],
        "First in-sample year starts only after one year of prices, on %s." % warmup_end.date(),
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (first_year, first_year + 1, last_year, len(windows)),
        "Risk, FX, and each rule used on a date are measured before that date.",
        "Weights, correlation, and IDM use in-sample Portfolio risk returns only.",
        "Stitched out-of-sample returns: %d, %s -> %s."
        % (stitched.shape[0], stitched.index.min().date(), stitched.index.max().date()),
        "The figures below are the after-cost stats of the stitched out-of-sample returns.",
        "",
        "Stitched out-of-sample stats (natural / daily):",
    ]
    for key in strategy.STAT_KEYS:
        lines.append("  %s: %.6f" % (key, stitched_daily[key]))
    lines.append("")
    lines.append("Stitched out-of-sample stats (monthly):")
    for key in strategy.STAT_KEYS:
        lines.append("  %s: %.6f" % (key, stitched_monthly[key]))
    lines.append("")
    lines.append(
        "Before costs daily: Sharpe=%.6f, ann_mean=%.6f, ann_std=%.6f"
        % (precost_daily["sharpe_ratio"], precost_daily["ann_mean"], precost_daily["ann_std"])
    )
    lines.append("")
    lines.append("Out-of-sample windows:")
    for window in windows:
        vol = window["volatility_weight"]
        vol_text_row = "none" if vol is None else "%.4f" % vol
        lines.append(
            "  IS %s to %s (%d year%s), OOS %d, instruments %d, vol weight %s, IDM %.3f, daily Sharpe %.4f, monthly Sharpe %.4f"
            % (
                window["in_sample_start"],
                window["in_sample_end"],
                window["in_sample_years"],
                "" if window["in_sample_years"] == 1 else "s",
                window["out_sample_year"],
                window["instruments"],
                vol_text_row,
                window["idm_used"],
                window["stats_natural"]["sharpe_ratio"],
                window["stats_monthly"]["sharpe_ratio"],
            )
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)
    return summary


def prepare_units(instruments, unit_fn):
    fx_cache = {}
    prepared = []
    skipped = []
    unit_returns = {}
    for item in instruments:
        position, perc, risk, fx, add_on = unit_fn(item, fx_cache)
        if position.dropna().empty or perc.dropna().empty:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        ready = dict(item)
        ready["position"] = position
        ready["risk"] = risk
        ready["fx"] = fx
        ready["added_on"] = add_on
        ready["unit_return"] = perc
        unit_returns[ready["stub"]] = perc
        prepared.append(ready)
    return prepared, skipped, pd.DataFrame(unit_returns).sort_index()


def expanding_windows_nocost(strategy, prepared, unit_returns, prices, sample_start, sample_end):
    prices = prices.loc[prices.index <= sample_end]
    if len(prices) == 0:
        raise ValueError("No prices inside the sample")
    in_sample_year, warmup_end = strategy.first_in_sample_year(prices, sample_start, sample_end)
    first_year = in_sample_year
    last_year = strategy.last_complete_year(prices, sample_end)
    windows = []
    stitched = []
    weight_rows = []
    while in_sample_year + 1 <= last_year:
        out_sample_year = in_sample_year + 1
        in_sample_start = strategy.year_start(first_year)
        in_sample_end = strategy.year_end(in_sample_year)
        out_sample_start = strategy.year_start(out_sample_year)
        out_sample_end = strategy.year_end(out_sample_year)

        # Weights, correlation, and IDM use in-sample unit returns only.
        in_sample = unit_returns.loc[
            (unit_returns.index >= in_sample_start) & (unit_returns.index <= in_sample_end)
        ]
        eligible = []
        for item in prepared:
            if item["added_on"] > in_sample_end:
                continue
            observed = in_sample[item["stub"]].dropna()
            if observed.empty:
                continue
            oos_prices = item["frame"].loc[
                (item["frame"].index >= out_sample_start) & (item["frame"].index <= out_sample_end)
            ]
            if oos_prices.empty:
                continue
            eligible.append(item)
        if not eligible:
            raise ValueError("No instrument is eligible for out-of-sample year %d" % out_sample_year)

        weights, shares, active_groups, vol_weight = weights_for(eligible, in_sample)
        idm, raw_idm, variance = strategy.correlation_idm(in_sample, weights)
        names = list(weights)
        scaled = unit_returns.loc[
            (unit_returns.index >= out_sample_start) & (unit_returns.index <= out_sample_end),
            names,
        ].copy()
        for name in names:
            scaled[name] = scaled[name] * weights[name] * idm
        reported = scaled.sum(axis=1, min_count=1).dropna()
        stitched.append(reported)
        weight_row = dict(out_sample_year=out_sample_year)
        weight_row.update(weights)
        weight_rows.append(weight_row)
        windows.append(
            dict(
                in_sample_start=str(in_sample_start.date()),
                in_sample_end=str(in_sample_end.date()),
                in_sample_years=in_sample_year - first_year + 1,
                out_sample_year=out_sample_year,
                out_sample_start=str(reported.index.min().date()),
                out_sample_end=str(reported.index.max().date()),
                out_sample_rows=int(reported.shape[0]),
                instruments=len(weights),
                active_groups=active_groups,
                group_shares=shares,
                volatility_weight=vol_weight,
                weights=weights,
                idm_raw=raw_idm,
                idm_used=idm,
                correlation_variance=variance,
                stats_natural=strategy.stats_row(reported),
                stats_monthly=strategy.stats_row(reported, MONTH),
            )
        )
        in_sample_year += 1
    stitched_returns = pd.concat(stitched).sort_index()
    stitched_returns = stitched_returns[~stitched_returns.index.duplicated(keep="last")]
    return (
        windows,
        stitched_returns,
        warmup_end,
        first_year,
        last_year,
        prices,
        weight_rows,
    )


def write_nocost_run(strategy, prepared, unit_returns, skipped, spec):
    sample_start = pd.Timestamp("1970-01-01")
    price_index = prepared[0]["frame"].index
    for item in prepared[1:]:
        price_index = price_index.union(item["frame"].index)
    sample_prices = pd.DataFrame(index=price_index.sort_values())
    sample_end = sample_prices.index.max()
    (
        windows,
        stitched,
        warmup_end,
        first_year,
        last_year,
        sample_prices,
        weight_rows,
    ) = expanding_windows_nocost(
        strategy, prepared, unit_returns, sample_prices, sample_start, sample_end
    )
    stitched_daily = strategy.stats_row(stitched)
    stitched_monthly = strategy.stats_row(stitched, MONTH)
    out_dir = spec["out_dir"]
    stem = "my_portfolio_expanding_stitched_1970_latest_corr"

    rows = []
    for window in windows:
        row = dict(
            in_sample_start=window["in_sample_start"],
            in_sample_end=window["in_sample_end"],
            in_sample_years=window["in_sample_years"],
            out_sample_year=window["out_sample_year"],
            out_sample_rows=window["out_sample_rows"],
            instruments=window["instruments"],
            volatility_weight=window["volatility_weight"],
            idm_raw=window["idm_raw"],
            idm_used=window["idm_used"],
        )
        for key in strategy.STAT_KEYS:
            row["daily_" + key] = window["stats_natural"][key]
            row["monthly_" + key] = window["stats_monthly"][key]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, stem + "_windows.csv"), index=False)
    stitched.rename("stitched_perc_return").to_csv(os.path.join(out_dir, stem + "_returns.csv"))
    pd.DataFrame(weight_rows).to_csv(os.path.join(out_dir, stem + "_weights.csv"), index=False)

    first_vol_year = None
    for window in windows:
        if window["volatility_weight"]:
            first_vol_year = window["out_sample_year"]
            break

    summary = dict(
        strategy=spec["strategy"],
        method=spec["method"],
        fix_volatility_class=False,
        volatility_class="volatility class from the handcrafted weights",
        volatility_weight_rule="sum of the handcrafted weights of the volatility instruments",
        weighting=spec["weighting"],
        requested_start=str(sample_start.date()),
        requested_end="latest",
        latest_price=str(sample_end.date()),
        data_start=str(sample_prices.index.min().date()),
        data_end=str(sample_prices.index.max().date()),
        warmup_end=str(warmup_end.date()),
        first_in_sample_year=first_year,
        last_out_sample_year=last_year,
        window_count=len(windows),
        first_out_sample_year_with_volatility=first_vol_year,
        stitched_start=str(stitched.index.min().date()),
        stitched_end=str(stitched.index.max().date()),
        stitched_rows=int(stitched.shape[0]),
        instruments_loaded=len(prepared),
        skipped=skipped,
        capital=base.CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        idm_cap=base.IDM_CAP,
        costs="none",
        added_groups=ADDED_GROUPS,
        data_notes=spec["data_notes"],
        stitched_out_sample_stats_natural=stitched_daily,
        stitched_out_sample_stats_monthly=stitched_monthly,
        windows=windows,
    )
    with open(os.path.join(out_dir, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        spec["title"],
        "======================================================",
        "Requested window: %s through latest, %s." % (sample_start.date(), sample_end.date()),
        "My portfolio dates %s -> %s. The sample starts on the requested date, or on the first price if prices begin later."
        % (sample_prices.index.min().date(), sample_prices.index.max().date()),
        "Loaded %d instruments. Skipped %d." % (len(prepared), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM capped at %.1f."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, base.IDM_CAP),
        "The handcrafted weights are kept. When the volatility class is active, its weight is the sum of the handcrafted weights of the volatility instruments.",
        spec["weighting"],
        spec["rule_line"],
        "First in-sample year starts only after one year of prices, on %s." % warmup_end.date(),
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (first_year, first_year + 1, last_year, len(windows)),
        "Risk and FX used on a date are measured before that date.",
        "Weights, correlation, and IDM use in-sample unit returns only.",
        "No forecast and no costs.",
        "Stitched out-of-sample returns: %d, %s -> %s."
        % (stitched.shape[0], stitched.index.min().date(), stitched.index.max().date()),
        "The figures below are the stats of the stitched out-of-sample returns.",
        "",
        "Stitched out-of-sample stats (natural / daily):",
    ]
    for key in strategy.STAT_KEYS:
        lines.append("  %s: %.6f" % (key, stitched_daily[key]))
    lines.append("")
    lines.append("Stitched out-of-sample stats (monthly):")
    for key in strategy.STAT_KEYS:
        lines.append("  %s: %.6f" % (key, stitched_monthly[key]))
    lines.append("")
    lines.append("Out-of-sample windows:")
    for window in windows:
        vol = window["volatility_weight"]
        vol_text_row = "none" if vol is None else "%.4f" % vol
        lines.append(
            "  IS %s to %s (%d year%s), OOS %d, instruments %d, vol weight %s, IDM %.3f, daily Sharpe %.4f, monthly Sharpe %.4f"
            % (
                window["in_sample_start"],
                window["in_sample_end"],
                window["in_sample_years"],
                "" if window["in_sample_years"] == 1 else "s",
                window["out_sample_year"],
                window["instruments"],
                vol_text_row,
                window["idm_used"],
                window["stats_natural"]["sharpe_ratio"],
                window["stats_monthly"]["sharpe_ratio"],
            )
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)
    return summary
