"""
Strategy 5 on my portfolio, symmetric, with the rule sign chosen from
in-sample pre-cost profit.

The book holds the Strategy 4 position long while the previous day's
EWMAC(16, 64) is not negative, and short while that trend is negative.
That is the long-only rule plus its negative version. Before each
out-of-sample year, the expanding in-sample pre-cost profit of that rule
is measured. If it is negative, the rule sign is reversed for the next
year. Costs are deducted after the sign is chosen. Weights come from the
chapter 4 handcraft of in-sample Strategy 4 unit returns.
"""

import json
import os
import sys

import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "strategy4"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chapter1 import MONTH
from chapter5 import ewmac
import expanding_corr
import run_jumbo_handcraft as base

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STEM = "my_portfolio_expanding_stitched_1970_latest_corr_symmetric_sign"
strategy = expanding_corr.load_strategy(
    os.path.join(OUT_DIR, "run_jumbo_expanding_stitched_latest.py"),
    "strategy5_jumbo",
)

DATA_NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "sp500_micro uses private/merged_prices/merged/sp500.csv because the root S&P file starts in 2019.",
    "The rule sign uses the expanding in-sample pre-cost profit only. It stays fixed through the next out-of-sample year.",
    "2026 is unfinished, so the last scored out-of-sample year is the last complete calendar year.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def prepare_symmetric(item, fx_cache):
    ready = strategy.prepare_instrument(item, fx_cache)
    prior_trend = ewmac(ready["frame"]["adjusted"]).shift(1)
    filtered = ready["unit_position"].copy()
    filtered[prior_trend < 0] = -filtered[prior_trend < 0]
    filtered.loc[filtered.index < ready["added_on"]] = float("nan")
    ready["filtered_position"] = filtered
    return ready


def signed_item(item, sign):
    signed = dict(item)
    signed["filtered_position"] = item["filtered_position"] * sign
    return signed


def in_sample_precost(eligible, weights, idm, in_sample_start, in_sample_end):
    pieces = []
    for item in eligible:
        _with_costs, precost = strategy.instrument_returns(
            item, weights[item["stub"]] * idm, in_sample_end, in_sample_end
        )
        pieces.append(
            precost[(precost.index >= in_sample_start) & (precost.index <= in_sample_end)]
        )
    if not pieces:
        return 0.0
    book = pd.concat(pieces, axis=1).sum(axis=1, min_count=1).dropna()
    if book.empty:
        return 0.0
    return float(book.sum())


def main():
    instruments, skipped = expanding_corr.load_book(strategy, with_carry=False)
    fx_cache = {}
    prepared = []
    unit_returns = {}
    for item in instruments:
        ready = prepare_symmetric(item, fx_cache)
        if ready["unit_position"].dropna().empty or ready["unit_return"].dropna().empty:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        if ready["filtered_position"].dropna().empty:
            skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="symmetric trend filter produced no positions",
                )
            )
            continue
        unit_returns[ready["stub"]] = ready["unit_return"]
        prepared.append(ready)
    returns = pd.DataFrame(unit_returns).sort_index()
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
            with_costs, precost = strategy.instrument_returns(
                signed_item(item, sign),
                weights[item["stub"]] * idm,
                in_sample_end,
                out_sample_end,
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
        strategy="Strategy five, symmetric, my portfolio, expanding calendar years, correlation weights, rule sign from in-sample pre-cost profit",
        method=(
            "The Strategy 4 position is long while the previous day's EWMAC(16, 64) is not "
            "negative, and short while that trend is negative. Before each out-of-sample year, "
            "the expanding in-sample pre-cost profit of that rule is measured. A negative "
            "profit reverses the rule sign for the next year. Costs are deducted after the sign."
        ),
        weighting="correlation handcraft of in-sample Strategy 4 unit returns",
        requested_start="1970-01-01",
        requested_end="latest",
        latest_price=str(sample_end.date()),
        warmup_end=str(warmup_end.date()),
        first_in_sample_year=first_year,
        last_out_sample_year=last_year,
        window_count=len(windows),
        reversed_out_sample_years=reversed_years,
        stitched_start=str(stitched_returns.index.min().date()),
        stitched_end=str(stitched_returns.index.max().date()),
        stitched_rows=int(stitched_returns.shape[0]),
        instruments_loaded=len(prepared),
        skipped=skipped,
        capital=base.CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        idm_cap=base.IDM_CAP,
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
        "Strategy 5 my portfolio, symmetric rule, sign from in-sample pre-cost profit",
        "======================================================",
        "Requested window: 1970-01-01 through latest, %s." % sample_end.date(),
        "Loaded %d instruments. Skipped %d." % (len(prepared), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM capped at %.1f."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, base.IDM_CAP),
        "The Strategy 4 position is long while the previous day's EWMAC(16, 64) is not negative, and short while that trend is negative.",
        "Before each out-of-sample year, a negative in-sample pre-cost profit reverses the rule sign. Costs are deducted after the sign.",
        "Weights come from the in-sample correlation of Strategy 4 unit returns. The handcrafted weights are kept.",
        "First in-sample year starts only after one year of prices, on %s." % warmup_end.date(),
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (first_year, first_year + 1, last_year, len(windows)),
        "Rule sign reversed for out-of-sample years: %s."
        % (", ".join(str(year) for year in reversed_years) if reversed_years else "none"),
        "Risk, FX, the trend filter, and the rule sign used on a date are measured before that date.",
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
        vol = window["volatility_weight"]
        vol_text = "none" if vol is None else "%.4f" % vol
        lines.append(
            "  IS %s to %s (%d year%s), OOS %d, instruments %d, vol weight %s, IDM %.3f, sign %.0f, in-sample pre-cost profit %.6f, daily Sharpe %.4f, monthly Sharpe %.4f"
            % (
                window["in_sample_start"],
                window["in_sample_end"],
                window["in_sample_years"],
                "" if window["in_sample_years"] == 1 else "s",
                window["out_sample_year"],
                window["instruments"],
                vol_text,
                window["idm_used"],
                window["rule_sign"],
                window["in_sample_precost_profit"],
                window["stats_natural"]["sharpe_ratio"],
                window["stats_monthly"]["sharpe_ratio"],
            )
        )
    if skipped:
        lines.append("")
        lines.append("Skipped:")
        for item in skipped:
            lines.append("  %s %s: %s" % (item["market_code"], item["name"], item["reason"]))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, STEM + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
