"""
Position by risk on my portfolio, with the rule sign chosen from in-sample
pre-cost profit.

Each instrument holds the variable-risk position. The long rule and the short
rule are both available. Before each out-of-sample year, the expanding
in-sample pre-cost profit of the long rule is measured. If that profit is
negative, the rule sign is reversed for the next year, so the pre-cost profit
of the reversed rule is positive on that same in-sample window. Costs are
deducted after the sign. Weights come from the portfolio handcraft of
in-sample Portfolio risk unit returns.
"""

import json
import os
import sys

import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))

from performance_stats import BUSINESS_DAYS_IN_YEAR, MONTH, calculate_perc_returns
from variable_risk import standardDeviation
import expanding_corr
import run_jumbo_handcraft as base

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STEM = "my_portfolio_expanding_stitched_1970_latest_corr_symmetric_sign"
CONFIG = os.path.join(ROOT, "private/jumbo_data/meta/instrument_config_jumbo.csv")
strategy = expanding_corr.load_strategy(
    os.path.join(OUT_DIR, "run_jumbo_expanding_stitched_latest.py"),
    "portfolio_risk_jumbo",
)

DATA_NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "sp500_micro uses private/merged_prices/merged/sp500.csv because the root S&P file starts in 2019.",
    "AUD FX starts on 1994-05-27, so SPI 200 and the Australian 10-year have no FX before that date.",
    "EUR FX starts on 1999-09-06, so Euribor and Dutch TTF gas have no FX before that date.",
    "An instrument trades in an out-of-sample year only after its one-month wait has finished by the in-sample end, and only if it still has a price in that year.",
    "The rule sign uses the expanding in-sample pre-cost profit only. It stays fixed through the next out-of-sample year.",
    "2026 is unfinished, so the last scored out-of-sample year is the last complete calendar year.",
    "A missing in-sample correlation is filled with zero before the handcraft. The diagonal is 1.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
    "Costs are scaled by price volatility known before the trade, relative to the volatility known before the in-sample end. Rolls are excluded.",
]


def attach_jumbo_costs(instruments):
    costs = pd.read_csv(CONFIG).set_index("instrument")
    attached = []
    for item in instruments:
        ready = dict(item)
        if "per_block" not in ready:
            row = costs.loc[ready["stub"]]
            ready["per_block"] = float(row.per_block_cost)
            ready["percentage"] = float(row.percentage_cost)
            ready["per_trade"] = float(row.per_trade_cost)
        attached.append(ready)
    return attached


def prepare_instrument(item, fx_cache):
    frame = item["frame"]
    instrument_risk = standardDeviation(
        adjusted_price=frame["adjusted"],
        current_price=frame["underlying"],
        use_perc_returns=True,
        annualise_stdev=True,
    )
    # The estimate on each date uses prices through that date.
    # Shift it so the position set on a date uses only the previous date.
    lagged_risk = instrument_risk.shift(1)
    fx = base.fx_for_instrument(item["currency"], frame.index, fx_cache)
    lagged_fx = fx.shift(1)
    daily_risk_price_terms = (lagged_risk / (BUSINESS_DAYS_IN_YEAR ** 0.5)) * frame["underlying"]
    unit_position = (
        base.CAPITAL
        * base.RISK_TARGET
        / (
            item["multiplier"]
            * lagged_fx
            * daily_risk_price_terms
            * (BUSINESS_DAYS_IN_YEAR ** 0.5)
        )
    )
    unit_position, add_on = base.position_after_one_month(unit_position, frame["adjusted"])
    unit_return = strategy_perc_returns(unit_position, frame, item, fx)
    ready = dict(item)
    ready["risk"] = instrument_risk
    ready["fx"] = fx
    ready["added_on"] = add_on
    ready["unit_position"] = unit_position
    ready["risk_position"] = unit_position
    ready["prior_daily_price_vol"] = instrument_risk.daily_risk_price_terms().shift(1)
    ready["unit_return"] = unit_return
    return ready


def strategy_perc_returns(position, frame, item, fx):
    return calculate_perc_returns(
        position_contracts_held=position,
        adjusted_price=frame["adjusted"],
        multiplier=item["multiplier"],
        fx_series=fx,
        capital_required=base.CAPITAL,
    )


def known_on_or_before(series, when):
    known = series.loc[:when].dropna()
    if known.empty:
        return None
    return float(known.iloc[-1])


def instrument_returns(item, scale, in_sample_end, through, sign):
    frame = item["frame"].loc[:through]
    position = item["risk_position"].reindex(frame.index) * scale * sign
    reference_price = known_on_or_before(frame["underlying"], in_sample_end)
    reference_vol = known_on_or_before(
        item["prior_daily_price_vol"].reindex(frame.index), in_sample_end
    )
    if reference_price is None or reference_vol is None or reference_vol == 0:
        raise ValueError("No in-sample cost reference for %s" % item["stub"])
    cost_scalar = (
        item["per_block"]
        + item["percentage"] * reference_price * item["multiplier"]
        + item["per_trade"]
    )
    prior_vol = item["prior_daily_price_vol"].reindex(frame.index)
    cost_per_contract = cost_scalar * prior_vol / reference_vol
    trades = position.round().diff().abs()
    costs = trades * cost_per_contract
    fx = item["fx"].reindex(frame.index)
    precost = (
        (frame["adjusted"] - frame["adjusted"].shift(1))
        * position.shift(1)
        * item["multiplier"]
        * fx
    ) / base.CAPITAL
    with_costs = (precost * base.CAPITAL - costs * fx) / base.CAPITAL
    return with_costs, precost


def in_sample_precost(eligible, weights, idm, in_sample_start, in_sample_end):
    pieces = []
    for item in eligible:
        _with_costs, precost = instrument_returns(
            item, weights[item["stub"]] * idm, in_sample_end, in_sample_end, 1.0
        )
        pieces.append(
            precost[(precost.index >= in_sample_start) & (precost.index <= in_sample_end)]
        )
    if not pieces:
        return 0.0
    book = pd.concat(pieces, axis=1, sort=True).sum(axis=1, min_count=1).dropna()
    if book.empty:
        return 0.0
    return float(book.sum())


def prepare_book(instruments):
    fx_cache = {}
    prepared = []
    skipped = []
    unit_returns = {}
    for item in instruments:
        ready = prepare_instrument(item, fx_cache)
        if ready["unit_position"].dropna().empty or ready["unit_return"].dropna().empty:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        unit_returns[ready["stub"]] = ready["unit_return"]
        prepared.append(ready)
    return prepared, skipped, pd.DataFrame(unit_returns).sort_index()


def main():
    instruments, skipped = expanding_corr.load_book(strategy, with_carry=False)
    instruments = attach_jumbo_costs(instruments)
    prepared, unit_skipped, returns = prepare_book(instruments)
    skipped = skipped + unit_skipped
    price_index = prepared[0]["frame"].index
    for item in prepared[1:]:
        price_index = price_index.union(item["frame"].index)
    prices = pd.DataFrame(index=price_index.sort_values())
    sample_start = pd.Timestamp("1970-01-01")
    sample_end = prices.index.max()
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
        in_sample = returns.loc[
            (returns.index >= in_sample_start) & (returns.index <= in_sample_end)
        ]
        eligible = []
        for item in prepared:
            if item["added_on"] > in_sample_end:
                continue
            if in_sample[item["stub"]].dropna().empty:
                continue
            oos_prices = item["frame"].loc[
                (item["frame"].index >= out_sample_start) & (item["frame"].index <= out_sample_end)
            ]
            if oos_prices.empty:
                continue
            eligible.append(item)
        if not eligible:
            raise ValueError("No instrument is eligible for out-of-sample year %d" % out_sample_year)

        weights, shares, active_groups, vol_weight = expanding_corr.weights_for(eligible, in_sample)
        idm, raw_idm, variance = strategy.correlation_idm(in_sample, weights)
        # The sign uses only the expanding in-sample pre-cost profit.
        sample_profit = in_sample_precost(eligible, weights, idm, in_sample_start, in_sample_end)
        sign = -1.0 if sample_profit < 0 else 1.0
        cost_returns = {}
        plain_returns = {}
        for item in eligible:
            with_costs, precost = instrument_returns(
                item,
                weights[item["stub"]] * idm,
                in_sample_end,
                out_sample_end,
                sign,
            )
            cost_returns[item["stub"]] = with_costs
            plain_returns[item["stub"]] = precost
        reported = pd.DataFrame(cost_returns).sort_index(axis=1).sum(axis=1, min_count=1)
        reported = reported[
            (reported.index >= out_sample_start) & (reported.index <= out_sample_end)
        ].dropna()
        reported_precost = pd.DataFrame(plain_returns).sort_index(axis=1).sum(axis=1, min_count=1)
        reported_precost = reported_precost[
            (reported_precost.index >= out_sample_start) & (reported_precost.index <= out_sample_end)
        ].dropna()
        stitched.append(reported)
        stitched_precost.append(reported_precost)
        weight_row = dict(out_sample_year=out_sample_year, rule_sign=sign)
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
                in_sample_precost_profit=sample_profit,
                rule_sign=sign,
                stats_natural=strategy.stats_row(reported),
                stats_monthly=strategy.stats_row(reported, MONTH),
                stats_natural_precost=strategy.stats_row(reported_precost),
            )
        )
        print(
            "OOS %d instruments %d sign %.0f in-sample pre-cost %.6f daily Sharpe %.4f"
            % (
                out_sample_year,
                len(weights),
                sign,
                sample_profit,
                windows[-1]["stats_natural"]["sharpe_ratio"],
            ),
            flush=True,
        )
        in_sample_year += 1

    stitched_returns = pd.concat(stitched).sort_index()
    stitched_returns = stitched_returns[~stitched_returns.index.duplicated(keep="last")]
    stitched_plain = pd.concat(stitched_precost).sort_index()
    stitched_plain = stitched_plain[~stitched_plain.index.duplicated(keep="last")]
    daily = strategy.stats_row(stitched_returns)
    monthly = strategy.stats_row(stitched_returns, MONTH)
    precost_daily = strategy.stats_row(stitched_plain)
    reversed_years = [window["out_sample_year"] for window in windows if window["rule_sign"] < 0]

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
            idm_used=window["idm_used"],
            in_sample_precost_profit=window["in_sample_precost_profit"],
            rule_sign=window["rule_sign"],
            precost_daily_sharpe=window["stats_natural_precost"]["sharpe_ratio"],
        )
        for key in strategy.STAT_KEYS:
            row["daily_" + key] = window["stats_natural"][key]
            row["monthly_" + key] = window["stats_monthly"][key]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, STEM + "_windows.csv"), index=False)
    stitched_returns.rename("stitched_perc_return").to_csv(
        os.path.join(OUT_DIR, STEM + "_returns.csv")
    )
    pd.DataFrame(weight_rows).to_csv(os.path.join(OUT_DIR, STEM + "_weights.csv"), index=False)

    summary = dict(
        strategy="Position by risk, symmetric, my portfolio, expanding calendar years, correlation weights, rule sign from in-sample pre-cost profit",
        method=(
            "Each instrument holds the variable-risk position. The long rule and the short rule are both available. "
            "Before each out-of-sample year, the expanding in-sample pre-cost profit of the long rule is measured. "
            "A negative profit reverses the rule sign for the next year. Costs are deducted after the sign. "
            "Instrument weights come from the in-sample correlation of Portfolio risk unit returns, clustered by the portfolio handcraft. "
            "The handcrafted weights are kept. The out-of-sample years are stitched into one return series, and the reported figures are the after-cost stats of that series."
        ),
        weighting="correlation handcraft of in-sample Portfolio risk unit returns",
        requested_start="1970-01-01",
        requested_end="latest",
        latest_price=str(sample_end.date()),
        warmup_end=str(warmup_end.date()),
        first_in_sample_year=first_year,
        last_out_sample_year=last_year,
        window_count=len(windows),
        stitched_start=str(stitched_returns.index.min().date()),
        stitched_end=str(stitched_returns.index.max().date()),
        stitched_rows=int(stitched_returns.shape[0]),
        instruments_loaded=len(prepared),
        skipped=skipped,
        capital=base.CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        idm_cap=base.IDM_CAP,
        reversed_out_sample_years=reversed_years,
        costs=(
            "jumbo instrument config cash cost for jumbo markets; added-market "
            "cash cost is copied spread times multiplier plus commission; both "
            "scaled by prior price volatility; no roll costs"
        ),
        data_notes=DATA_NOTES,
        stitched_out_sample_stats_natural=daily,
        stitched_out_sample_stats_monthly=monthly,
        stitched_out_sample_stats_natural_precost=precost_daily,
        windows=windows,
    )
    with open(os.path.join(OUT_DIR, STEM + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        "Position by risk my portfolio, symmetric rule, sign from in-sample pre-cost profit",
        "======================================================",
        "Requested window: 1970-01-01 through latest, %s." % sample_end.date(),
        "Loaded %d instruments. Skipped %d." % (len(prepared), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM capped at %.1f."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, base.IDM_CAP),
        "Each instrument holds the variable-risk position. The long rule and the short rule are both available.",
        "Before each out-of-sample year, a negative in-sample pre-cost profit reverses the rule sign. Costs are deducted after the sign.",
        "Weights come from the in-sample correlation of Portfolio risk unit returns. The handcrafted weights are kept.",
        "First in-sample year starts only after one year of prices, on %s." % warmup_end.date(),
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (first_year, first_year + 1, last_year, len(windows)),
        "Rule sign reversed for out-of-sample years: %s."
        % (", ".join(str(year) for year in reversed_years) if reversed_years else "none"),
        "Risk, FX, weights, and the rule sign used on a date are measured before that date.",
        "Stitched out-of-sample returns: %d, %s -> %s."
        % (
            stitched_returns.shape[0],
            stitched_returns.index.min().date(),
            stitched_returns.index.max().date(),
        ),
        "The figures below are the after-cost stats of the stitched out-of-sample returns.",
        "",
        "Stitched out-of-sample stats (natural / daily):",
    ]
    for key in strategy.STAT_KEYS:
        lines.append("  %s: %.6f" % (key, daily[key]))
    lines.append("")
    lines.append("Stitched out-of-sample stats (monthly):")
    for key in strategy.STAT_KEYS:
        lines.append("  %s: %.6f" % (key, monthly[key]))
    lines.append("")
    lines.append(
        "Before costs daily: Sharpe=%.6f, ann_mean=%.6f, ann_std=%.6f"
        % (precost_daily["sharpe_ratio"], precost_daily["ann_mean"], precost_daily["ann_std"])
    )
    lines.append("")
    lines.append("Out-of-sample windows:")
    for window in windows:
        lines.append(
            "  IS %s to %s (%d year%s), OOS %d, instruments %d, vol weight %s, IDM %.3f, sign %.0f, in-sample pre-cost profit %.6f, daily Sharpe %.4f, monthly Sharpe %.4f"
            % (
                window["in_sample_start"],
                window["in_sample_end"],
                window["in_sample_years"],
                "" if window["in_sample_years"] == 1 else "s",
                window["out_sample_year"],
                window["instruments"],
                "none" if window["volatility_weight"] is None else "%.4f" % window["volatility_weight"],
                window["idm_used"],
                window["rule_sign"],
                window["in_sample_precost_profit"],
                window["stats_natural"]["sharpe_ratio"],
                window["stats_monthly"]["sharpe_ratio"],
            )
        )
    lines.extend(DATA_NOTES)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, STEM + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
