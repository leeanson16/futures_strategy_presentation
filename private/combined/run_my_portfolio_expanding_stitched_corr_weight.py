"""
Combined on my portfolio, with expanding calendar-year windows,
correlation weights, and the volatility class fixed at 5.4%.

My portfolio is the 102 jumbo markets plus Euribor, SONIA, Gilt, the
Canadian and Australian 10-year bonds, FTSE 100, Hang Seng, SPI 200,
Sugar No. 11, Cotton No. 2, MSCI EM, and Dutch TTF gas. SOFR is already
in the jumbo set.

The sample is 1970-01-01 through the latest price. Prices start later than
1970, so the book starts when the first price exists. Each in-sample window
and each out-of-sample year is a complete calendar year. The in-sample
window starts at one year and then grows by one year. The next calendar
year is the out-of-sample year. 2026 is unfinished, so it is not scored.

Combined mixes carry and trend. Each instrument keeps the EWMAC speeds
2, 4, 8, 16, 32, and 64 and the carry spans 5, 20, 60, and 120 whose book
turnover is inside the cost limit. The limit is
[0.15 - cost per trade x rolls per year x 2] / cost per trade, because each
roll is charged twice. When both styles remain, trend shares 60% and carry
shares 40%, split equally inside the style. A style that is empty leaves
its share with the style that remains. The weighted forecast is multiplied
by the forecast diversification multiplier for the number of rules kept,
and capped at +/-20. The position is that forecast times the Portfolio risk
position, divided by 10, then a 10% no-trade buffer. variable risk, FX,
each rule, the cost screen, and rolls per year used on a date come from data
before that date. An instrument is added once its one-calendar-month wait
has finished before the out-of-sample year, and once it still has a price
in that year.

Weights come from the in-sample correlation of Portfolio risk unit returns.
That correlation is clustered into two groups, each group is given equal
risk, and the split is repeated until every group has one or two
instruments. When the volatility class is active, those handcrafted weights
are rescaled so the volatility instruments sum to 5.4%, and the other
instruments keep their relative weights and sum to the rest. The
correlation and the instrument diversification multiplier use the same
in-sample returns, then stay fixed through the following out-of-sample
year. IDM is 1 / sqrt(w' C w), capped at 2.5. Capital is 50,000,000 and the
risk target is 20%.

Jumbo costs use the jumbo instrument config. Added-market cash cost is the
copied spread times the multiplier, plus the copied commission. The cash
cost is measured at the price known before the in-sample end, then scaled
by price volatility known before the trade, relative to the volatility
known before the in-sample end. The cost screen uses the cash cost, price,
and volatility known before the trade. Rolls are excluded from profit.
MSCI EM cash cost is the copied spread of 0.18 times the multiplier, plus
the copied PerBlock commission of 2.07.

The out-of-sample years are stitched into one return series. Reported
figures are the after-cost stats of that stitched series.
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from performance_stats import MONTH
from portfolio_handcrafting import correlationEstimate, handcraftPortfolio
from static_instrument_selection import div_multiplier_from_np
import run_jumbo_expanding_stitched_latest as jumbo
import run_jumbo_handcraft as base

# The portfolio risk folder has a file with the same name. Load the Combined book by path.
_portfolio_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "run_my_portfolio_expanding_stitched_latest.py",
)
_portfolio_spec = importlib.util.spec_from_file_location(
    "combined_my_portfolio", _portfolio_path
)
portfolio = importlib.util.module_from_spec(_portfolio_spec)
_portfolio_spec.loader.exec_module(portfolio)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STAT_KEYS = jumbo.STAT_KEYS
VOLATILITY_WEIGHT = base.VOLATILITY_WEIGHT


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


def rescale_volatility(weights, prepared):
    vol_names = [
        item["stub"] for item in prepared if item["group"] == base.VOLATILITY_GROUP
    ]
    if not vol_names:
        return weights, None
    other_names = [name for name in weights if name not in vol_names]
    raw_vol = float(sum(weights[name] for name in vol_names))
    raw_other = float(sum(weights[name] for name in other_names))
    scaled = {}
    if raw_vol <= 0:
        each = VOLATILITY_WEIGHT / len(vol_names)
        for name in vol_names:
            scaled[name] = each
    else:
        for name in vol_names:
            scaled[name] = weights[name] / raw_vol * VOLATILITY_WEIGHT
    if other_names:
        rest = 1.0 - VOLATILITY_WEIGHT
        if raw_other <= 0:
            each = rest / len(other_names)
            for name in other_names:
                scaled[name] = each
        else:
            for name in other_names:
                scaled[name] = weights[name] / raw_other * rest
    return scaled, VOLATILITY_WEIGHT


def weights_for(prepared, in_sample):
    names = [item["stub"] for item in prepared]
    corr_values = correlation_matrix(in_sample, names)
    raw = handcraft_weights(corr_values, names)
    weights, vol_weight = rescale_volatility(raw, prepared)
    by_group = {}
    for item in prepared:
        by_group[item["group"]] = by_group.get(item["group"], 0.0) + weights[item["stub"]]
    active_groups = list(by_group)
    return weights, by_group, active_groups, vol_weight, corr_values


def correlation_idm(corr_values, weights):
    names = list(weights)
    weight_vector = np.array([weights[name] for name in names], dtype=float)
    variance = float(weight_vector.dot(corr_values).dot(weight_vector))
    if variance <= 0 or len(names) == 1:
        raw_idm = 1.0 if len(names) == 1 else base.IDM_CAP
    else:
        raw_idm = float(div_multiplier_from_np(weight_vector, corr_values))
    idm = min(raw_idm, base.IDM_CAP)
    return idm, raw_idm, variance


def expanding_windows(prepared, unit_returns, prices, sample_start, sample_end):
    prices = prices.loc[prices.index <= sample_end]
    if len(prices) == 0:
        raise ValueError("No prices inside the sample")
    in_sample_year, warmup_end = jumbo.first_in_sample_year(prices, sample_start, sample_end)
    first_year = in_sample_year
    last_year = jumbo.last_complete_year(prices, sample_end)
    windows = []
    stitched = []
    stitched_precost = []
    weight_rows = []
    while in_sample_year + 1 <= last_year:
        out_sample_year = in_sample_year + 1
        in_sample_start = jumbo.year_start(first_year)
        in_sample_end = jumbo.year_end(in_sample_year)
        out_sample_start = jumbo.year_start(out_sample_year)
        out_sample_end = jumbo.year_end(out_sample_year)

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
            eligible.append(item)
        if not eligible:
            raise ValueError("No instrument is eligible for out-of-sample year %d" % out_sample_year)

        weights, shares, active_groups, vol_weight, corr_values = weights_for(eligible, in_sample)
        idm, raw_idm, variance = correlation_idm(corr_values, weights)
        cost_returns = {}
        plain_returns = {}
        for item in eligible:
            scale = weights[item["stub"]] * idm
            with_costs, precost = jumbo.instrument_returns(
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
                stats_natural=jumbo.stats_row(reported),
                stats_monthly=jumbo.stats_row(reported, MONTH),
                stats_natural_precost=jumbo.stats_row(reported_precost),
            )
        )
        in_sample_year += 1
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


def write_run(prepared, unit_returns, prices, skipped, sample_start, sample_end):
    (
        windows,
        stitched,
        stitched_precost,
        warmup_end,
        first_year,
        last_year,
        sample_prices,
        weight_rows,
    ) = expanding_windows(prepared, unit_returns, prices, sample_start, sample_end)
    stitched_daily = jumbo.stats_row(stitched)
    stitched_monthly = jumbo.stats_row(stitched, MONTH)
    precost_daily = jumbo.stats_row(stitched_precost)
    stem = "my_portfolio_expanding_stitched_1970_latest_vol54_corr"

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
        for key in STAT_KEYS:
            row["daily_" + key] = window["stats_natural"][key]
            row["monthly_" + key] = window["stats_monthly"][key]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, stem + "_windows.csv"), index=False)
    stitched.rename("stitched_perc_return").to_csv(os.path.join(OUT_DIR, stem + "_returns.csv"))
    pd.DataFrame(weight_rows).to_csv(os.path.join(OUT_DIR, stem + "_weights.csv"), index=False)

    first_vol_year = None
    for window in windows:
        if window["volatility_weight"]:
            first_vol_year = window["out_sample_year"]
            break

    summary = dict(
        strategy=(
            "Combined, my portfolio, expanding calendar years, "
            "correlation weights, volatility class fixed at 5.4%, stitched out of sample"
        ),
        method=(
            "Combined keeps the EWMAC speeds 2, 4, 8, 16, 32, and 64 and the "
            "carry spans 5, 20, 60, and 120 whose book turnover is inside the cost "
            "limit measured before the trading date. The limit charges each roll "
            "twice. When both styles remain, trend shares 60% and carry shares 40%. "
            "A style that is empty leaves its share with the style that remains. "
            "The weighted forecast is multiplied by the forecast diversification "
            "multiplier for the number of rules kept, and capped at +/-20. The "
            "position is that forecast times the Portfolio risk position, divided by 10. "
            "A 10% no-trade buffer then holds the last trade while the optimal "
            "position stays inside the band. Risk, FX, each rule, the cost screen, "
            "and rolls per year used on a date come from data before that date. "
            "Instrument weights come from the in-sample correlation of Portfolio risk "
            "unit returns, clustered by the portfolio handcraft. When the volatility "
            "class is active, those weights are rescaled so the volatility instruments "
            "sum to 5.4%. IDM uses the same in-sample correlation and the rescaled "
            "weights, then stays fixed through the next out-of-sample year. Costs use "
            "the price and volatility known before the in-sample end as the reference, "
            "and the volatility known before the trade. The out-of-sample years are "
            "stitched into one return series, and the reported figures are the "
            "after-cost stats of that series."
        ),
        fix_volatility_class=True,
        volatility_class="volatility class fixed at 5.4%",
        volatility_weight_rule="5.4% when the volatility class is active",
        weighting=(
            "Correlation of in-sample Portfolio risk unit returns is clustered into two "
            "groups. Each group gets equal risk, and the split repeats until every "
            "group has one or two instruments. The volatility instruments are then "
            "rescaled to 5.4% when that class is active."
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
        costs=(
            "jumbo instrument config cash cost for jumbo markets; added-market "
            "cash cost is copied spread times multiplier plus commission; both "
            "scaled by prior price volatility; no roll costs"
        ),
        added_groups=portfolio.ADDED_GROUPS,
        data_notes=[
            "My portfolio is the jumbo markets plus the twelve copied markets that are not already in jumbo.",
            "sp500_micro uses private/merged_prices/merged/sp500.csv and sp500_carry.csv because the root S&P files start in 2019.",
            "Carry uses the previous day's carry prices, contracts, and volatility. Missing carry dates are forward filled after annualising, as in carry.",
            "AUD FX starts on 1994-05-27, so SPI 200 and the Australian 10-year have no FX before that date.",
            "EUR FX starts on 1999-09-06, so Euribor and Dutch TTF gas have no FX before that date.",
            "MSCI EM cash cost is the copied spread of 0.18 times the multiplier, plus the copied PerBlock commission of 2.07.",
            "An instrument trades in an out-of-sample year only after its one-month wait has finished by the in-sample end, and only if it still has a price in that year.",
            "2026 is unfinished, so the last scored out-of-sample year is the last complete calendar year.",
            "Rolls per year are the median number of priced-contract changes in years known before the trading date. The first year uses 4.",
            "A missing in-sample correlation is filled with zero before the handcraft. The diagonal is 1.",
        ],
        stitched_out_sample_stats_natural=stitched_daily,
        stitched_out_sample_stats_monthly=stitched_monthly,
        stitched_out_sample_stats_natural_precost=precost_daily,
        windows=windows,
    )
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        "Combined my portfolio, stitched expanding calendar years, correlation weights, volatility class fixed at 5.4%",
        "======================================================",
        "Requested window: %s through latest, %s." % (sample_start.date(), sample_end.date()),
        "My portfolio dates %s -> %s. The sample starts on the requested date, or on the first price if prices begin later."
        % (sample_prices.index.min().date(), sample_prices.index.max().date()),
        "Loaded %d instruments. Skipped %d." % (len(prepared), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM capped at %.1f."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, base.IDM_CAP),
        "Volatility class fixed at 5.4% when that class is active. The other instruments keep their correlation-handcrafted weights, rescaled to the rest.",
        "Weights come from the in-sample correlation of Portfolio risk unit returns. That correlation is clustered into two groups, each group gets equal risk, and the split repeats until every group has one or two instruments.",
        "Rules whose turnover is not inside [0.15 - cost x rolls x 2] / cost are dropped. Trend 60%, carry 40% when both remain. FDM follows the number of rules kept. Cap +/-20, times the position divided by 10, then a 10% no-trade buffer. Costs included, rolls excluded.",
        "First in-sample year starts only after one year of prices, on %s." % warmup_end.date(),
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (first_year, first_year + 1, last_year, len(windows)),
        "Risk, FX, each rule, the cost screen, and rolls per year used on a date are measured before that date.",
        "Weights, correlation, and IDM use in-sample Portfolio risk returns only.",
        "Stitched out-of-sample returns: %d, %s -> %s."
        % (stitched.shape[0], stitched.index.min().date(), stitched.index.max().date()),
        "The figures below are the after-cost stats of the stitched out-of-sample returns.",
        "",
        "Stitched out-of-sample stats (natural / daily):",
    ]
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, stitched_daily[key]))
    lines.append("")
    lines.append("Stitched out-of-sample stats (monthly):")
    for key in STAT_KEYS:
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
    with open(os.path.join(OUT_DIR, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)
    return summary


def main():
    instruments, skipped = portfolio.load_book()
    fx_cache = {}
    prepared = []
    unit_skipped = []
    unit_returns = {}
    for item in instruments:
        ready = jumbo.prepare_instrument(item, fx_cache)
        if ready["unit_position"].dropna().empty or ready["unit_return"].dropna().empty:
            unit_skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="risk or FX produced no positions",
                )
            )
            continue
        if ready["forecast"].dropna().empty:
            unit_skipped.append(
                dict(
                    market_code=item["market_code"],
                    name=item["name"],
                    reason="combined forecast produced no values",
                )
            )
            continue
        unit_returns[ready["stub"]] = ready["unit_return"]
        prepared.append(ready)
    skipped = skipped + unit_skipped
    returns = pd.DataFrame(unit_returns).sort_index()
    price_index = prepared[0]["frame"].index
    for item in prepared[1:]:
        price_index = price_index.union(item["frame"].index)
    prices = pd.DataFrame(index=price_index.sort_values())
    sample_end = prices.index.max()
    sample_start = pd.Timestamp("1970-01-01")
    write_run(prepared, returns, prices, skipped, sample_start, sample_end)


if __name__ == "__main__":
    main()
