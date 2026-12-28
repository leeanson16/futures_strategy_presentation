"""
Strategy 6 on my portfolio, with EWMAC X, Y pairs and a fitted sign.

The spans are 2, 4, 8, 16, 32, 64, 128, and 256, with the slow span above
the fast span. A pair is dropped when its in-sample forecast correlation
with an already kept pair is at least 0.90. Pairs are considered by slow
span, then fast span. On each instrument, a pair is also dropped when its
in-sample turnover is below EWMAC(64, 256), or when its annual cost is
above 0.15 Sharpe units. Each kept pair is a symmetric Strategy 6 filter.
If that pair's expanding in-sample pre-cost profit is negative, its sign
is reversed for the next year. Costs are deducted after the sign. The
surviving signed filters are averaged equally. Instrument weights come
from the chapter 4 handcraft of in-sample Strategy 4 unit returns.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "strategy4"))
sys.path.insert(0, os.path.join(ROOT, "private", "my_portfolio"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chapter1 import BUSINESS_DAYS_IN_YEAR, MONTH
from chapter5 import ewmac
import expanding_corr
import run_jumbo_handcraft as base

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STEM = "my_portfolio_expanding_stitched_1970_latest_corr_symmetric_xy"
strategy = expanding_corr.load_strategy(
    os.path.join(OUT_DIR, "run_jumbo_expanding_stitched_latest.py"),
    "strategy6_jumbo",
)

SPANS = (2, 4, 8, 16, 32, 64, 128, 256)
PAIRS = tuple(sorted(((fast, slow) for slow in SPANS for fast in SPANS if fast < slow), key=lambda pair: (pair[1], pair[0])))
SLOW_PAIR = (64, 256)
CORR_LIMIT = 0.90
COST_BUDGET = 0.15
DEFAULT_ROLLS = 4
MIN_OBS = 60
JUMBO_PRICES = os.path.join(ROOT, "private/jumbo_data/prices")
MARKET_PRICES = os.path.join(ROOT, "private/market_data/prices")
MERGED = os.path.join(ROOT, "private/merged_prices/merged")

DATA_NOTES = [
    "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
    "sp500_micro uses private/merged_prices/merged/sp500.csv because the root S&P file starts in 2019.",
    "Forecast correlation, turnover, rolls, the cost screen, and the rule sign use the expanding in-sample window only.",
    "Pairs are considered by slow span, then fast span. A pair is kept only when its average forecast correlation with every kept pair is below 0.90.",
    "Turnover is the in-sample one-way trades of the Strategy 6 sign, per year. A pair slower than EWMAC(64, 256) on that instrument is dropped.",
    "Annual cost is the in-sample cost per trade times the pair turnover plus two trades for each roll. A pair above 0.15 Sharpe units is dropped on that instrument.",
    "Rolls are counted from the carry contract when that file exists, otherwise four rolls a year.",
    "2026 is unfinished, so the last scored out-of-sample year is the last complete calendar year.",
    "Jumbo cash cost uses the jumbo instrument config. Added-market cash cost is the copied spread times the multiplier, plus the copied commission.",
]


def pair_name(pair):
    return "%d_%d" % pair


def carry_path(item):
    stub = item["stub"]
    if stub == "sp500_micro":
        path = os.path.join(MERGED, "sp500_carry.csv")
    elif item.get("source") == "market_data":
        path = os.path.join(MARKET_PRICES, "%s_carry.csv" % stub)
    else:
        path = os.path.join(JUMBO_PRICES, "%s_carry.csv" % stub)
    if os.path.exists(path):
        return path
    return None


def rolls_in_sample(item, in_sample_start, in_sample_end):
    path = carry_path(item)
    if path is None:
        return float(DEFAULT_ROLLS)
    carry = expanding_corr.read_price_csv(path)
    if "PRICE_CONTRACT" not in carry.columns:
        return float(DEFAULT_ROLLS)
    contract = pd.to_numeric(carry["PRICE_CONTRACT"], errors="coerce")
    contract = contract.loc[(contract.index >= in_sample_start) & (contract.index <= in_sample_end)].dropna()
    if len(contract) < 2:
        return float(DEFAULT_ROLLS)
    month_id = contract.astype("int64") // 100
    changed = int(month_id.ne(month_id.shift()).iloc[1:].sum())
    years = max((contract.index.max() - contract.index.min()).days / 365.25, 1.0 / 12.0)
    measured = changed / years
    return float(min(12.0, max(1.0, measured)))


def add_pairs(item):
    adjusted = item["frame"]["adjusted"]
    forecasts = {}
    positions = {}
    for pair in PAIRS:
        raw = ewmac(adjusted, fast_span=pair[0], slow_span=pair[1])
        prior = raw.shift(1)
        filtered = item["unit_position"].copy()
        filtered[prior < 0] = -filtered[prior < 0]
        filtered.loc[prior.isna()] = np.nan
        filtered.loc[filtered.index < item["added_on"]] = np.nan
        forecasts[pair] = raw
        positions[pair] = filtered
    item["pair_forecast"] = forecasts
    item["pair_position"] = positions
    return item


def window_slice(series, start, end):
    return series.loc[(series.index >= start) & (series.index <= end)]


def turnover_of(position, start, end):
    sample = window_slice(position, start, end).dropna()
    if len(sample) < MIN_OBS:
        return None
    trades = sample.diff().abs().iloc[1:]
    average = float(sample.abs().mean())
    if average == 0 or trades.empty:
        return None
    years = len(trades) / float(BUSINESS_DAYS_IN_YEAR)
    if years <= 0:
        return None
    # A long-to-short flip trades two average positions, one round trip of two one-way trades.
    return float(trades.sum() / average / years)


def annual_cost(item, turnover, rolls, in_sample_end):
    price = strategy.known_on_or_before(item["frame"]["underlying"], in_sample_end)
    daily_vol = strategy.known_on_or_before(item["prior_daily_price_vol"], in_sample_end)
    if price is None or daily_vol is None or daily_vol == 0 or turnover is None:
        return None
    cash_cost = item["per_block"] + item["percentage"] * price * item["multiplier"] + item["per_trade"]
    annual_risk = daily_vol * item["multiplier"] * (BUSINESS_DAYS_IN_YEAR ** 0.5)
    if annual_risk <= 0:
        return None
    sr_cost = cash_cost / annual_risk
    return float(sr_cost * (turnover + 2.0 * rolls))


def kept_pairs(eligible, in_sample_start, in_sample_end):
    corr_sum = {}
    corr_count = {}
    for item in eligible:
        frame = pd.DataFrame(
            {
                pair: window_slice(item["pair_forecast"][pair], in_sample_start, in_sample_end)
                for pair in PAIRS
            }
        )
        corr = frame.corr(min_periods=MIN_OBS)
        for left in PAIRS:
            for right in PAIRS:
                value = corr.loc[left, right]
                if pd.isna(value):
                    continue
                key = (left, right)
                corr_sum[key] = corr_sum.get(key, 0.0) + float(value)
                corr_count[key] = corr_count.get(key, 0) + 1
    kept = []
    dropped = []
    for pair in PAIRS:
        too_close = False
        for other in kept:
            count = corr_count.get((pair, other), 0)
            if count == 0:
                continue
            average = corr_sum[(pair, other)] / count
            if average >= CORR_LIMIT:
                too_close = True
                break
        if too_close:
            dropped.append(pair)
        else:
            kept.append(pair)
    return kept, dropped


def pair_allowed(item, pair, rolls, slow_turnover, in_sample_start, in_sample_end):
    turnover = turnover_of(item["pair_position"][pair], in_sample_start, in_sample_end)
    if turnover is None:
        return False, None, None
    if slow_turnover is not None and turnover < slow_turnover:
        return False, turnover, None
    cost = annual_cost(item, turnover, rolls, in_sample_end)
    if cost is None or cost > COST_BUDGET:
        return False, turnover, cost
    return True, turnover, cost


def signed_position(item, pair, sign):
    return item["pair_position"][pair] * sign


def combined_position(item, kept_for_item, signs):
    pieces = [signed_position(item, pair, signs[pair]) for pair in kept_for_item]
    if not pieces:
        return pd.Series(np.nan, index=item["frame"].index)
    stacked = pd.concat(pieces, axis=1)
    return stacked.mean(axis=1, skipna=True)


def book_precost(eligible, weights, idm, position_of, in_sample_start, in_sample_end):
    pieces = []
    for item in eligible:
        trial = dict(item)
        trial["filtered_position"] = position_of(item)
        _with_costs, precost = strategy.instrument_returns(
            trial, weights[item["stub"]] * idm, in_sample_end, in_sample_end
        )
        pieces.append(window_slice(precost, in_sample_start, in_sample_end))
    if not pieces:
        return 0.0
    book = pd.concat(pieces, axis=1).sum(axis=1, min_count=1).dropna()
    if book.empty:
        return 0.0
    return float(book.sum())


def main():
    instruments, skipped = expanding_corr.load_book(strategy, with_carry=False)
    prepared, unit_skipped, returns = expanding_corr.prepare_book(
        strategy, instruments, "filtered_position"
    )
    skipped = skipped + unit_skipped
    prepared = [add_pairs(item) for item in prepared]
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

        correlated, dropped_corr = kept_pairs(eligible, in_sample_start, in_sample_end)
        rolls = {
            item["stub"]: rolls_in_sample(item, in_sample_start, in_sample_end) for item in eligible
        }
        slow_turnover = {}
        for item in eligible:
            slow_turnover[item["stub"]] = turnover_of(
                item["pair_position"][SLOW_PAIR], in_sample_start, in_sample_end
            )
        kept_for = {}
        traded = []
        for item in eligible:
            kept_here = []
            for pair in correlated:
                allowed, _turnover, _cost = pair_allowed(
                    item,
                    pair,
                    rolls[item["stub"]],
                    slow_turnover[item["stub"]],
                    in_sample_start,
                    in_sample_end,
                )
                if allowed:
                    kept_here.append(pair)
            if kept_here:
                kept_for[item["stub"]] = kept_here
                traded.append(item)
        if not traded:
            raise ValueError("No EWMAC pair survived for out-of-sample year %d" % out_sample_year)

        weights, shares, active_groups, vol_weight = expanding_corr.weights_for(traded, in_sample)
        idm, raw_idm, variance = strategy.correlation_idm(in_sample, weights)
        signs = {}
        profits = {}
        reversed_pairs = []
        used_pairs = sorted({pair for pairs in kept_for.values() for pair in pairs}, key=lambda pair: (pair[1], pair[0]))
        for pair in used_pairs:
            users = [item for item in traded if pair in kept_for[item["stub"]]]
            profit = book_precost(
                users,
                weights,
                idm,
                lambda item, pair=pair: item["pair_position"][pair],
                in_sample_start,
                in_sample_end,
            )
            profits[pair_name(pair)] = profit
            signs[pair] = -1.0 if profit < 0 else 1.0
            if signs[pair] < 0:
                reversed_pairs.append(pair_name(pair))

        cost_returns = {}
        plain_returns = {}
        for item in traded:
            trial = dict(item)
            trial["filtered_position"] = combined_position(item, kept_for[item["stub"]], signs)
            with_costs, precost = strategy.instrument_returns(
                trial,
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
                correlation_kept=[pair_name(pair) for pair in correlated],
                correlation_dropped=[pair_name(pair) for pair in dropped_corr],
                reversed_pairs=reversed_pairs,
                pair_precost_profit=profits,
                pair_sign={pair_name(pair): signs[pair] for pair in used_pairs},
                pairs_kept_by_instrument={
                    stub: [pair_name(pair) for pair in pairs] for stub, pairs in kept_for.items()
                },
                stats_natural=strategy.stats_row(reported),
                stats_monthly=strategy.stats_row(reported, MONTH),
                stats_natural_precost=strategy.stats_row(reported_precost),
            )
        )
        print(
            "OOS %d instruments %d corr pairs %d traded pairs %d reversed %s daily Sharpe %.4f"
            % (
                out_sample_year,
                len(weights),
                len(correlated),
                len(used_pairs),
                ",".join(reversed_pairs) if reversed_pairs else "none",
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
            correlation_kept=" ".join(window["correlation_kept"]),
            reversed_pairs=" ".join(window["reversed_pairs"]),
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
        strategy="Strategy six, symmetric EWMAC X Y pairs, my portfolio, expanding calendar years, correlation weights",
        method=(
            "EWMAC pairs use spans 2, 4, 8, 16, 32, 64, 128, and 256, with the slow span above the fast span. "
            "A pair is dropped when its in-sample forecast correlation with a kept pair is at least 0.90. "
            "On each instrument a pair is dropped when its turnover is below EWMAC(64, 256), or when its annual cost is above 0.15 Sharpe units. "
            "A negative in-sample pre-cost profit reverses that pair's sign. Costs are deducted after the sign. "
            "The surviving signed Strategy 6 filters are averaged equally."
        ),
        weighting="correlation handcraft of in-sample Strategy 4 unit returns",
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
        correlation_limit=CORR_LIMIT,
        cost_budget=COST_BUDGET,
        slow_pair=pair_name(SLOW_PAIR),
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
        "Strategy 6 my portfolio, symmetric EWMAC X Y pairs, correlation weights",
        "======================================================",
        "Requested window: 1970-01-01 through latest, %s." % sample_end.date(),
        "Loaded %d instruments. Skipped %d." % (len(prepared), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM capped at %.1f."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, base.IDM_CAP),
        "Spans are 2, 4, 8, 16, 32, 64, 128, and 256, with the slow span above the fast span.",
        "A pair is dropped when its in-sample forecast correlation with a kept pair is at least 0.90. Pairs are considered by slow span, then fast span.",
        "On each instrument, a pair is dropped when its turnover is below EWMAC(64, 256), or when its annual cost is above 0.15 Sharpe units.",
        "Each kept pair holds the Strategy 4 position long or short with the previous day's EWMAC sign. A negative in-sample pre-cost profit reverses that pair for the next year. Costs are deducted after the sign.",
        "The surviving signed filters are averaged equally. Weights come from the in-sample correlation of Strategy 4 unit returns.",
        "First in-sample year starts only after one year of prices, on %s." % warmup_end.date(),
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (first_year, first_year + 1, last_year, len(windows)),
        "Risk, FX, the trend filters, correlation, turnover, costs, weights, and each rule sign used on a date are measured before that date.",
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
            "  IS %s to %s (%d year%s), OOS %d, instruments %d, vol weight %s, IDM %.3f, corr pairs %s, reversed %s, daily Sharpe %.4f, monthly Sharpe %.4f"
            % (
                window["in_sample_start"],
                window["in_sample_end"],
                window["in_sample_years"],
                "" if window["in_sample_years"] == 1 else "s",
                window["out_sample_year"],
                window["instruments"],
                vol_text,
                window["idm_used"],
                " ".join(window["correlation_kept"]),
                " ".join(window["reversed_pairs"]) if window["reversed_pairs"] else "none",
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
