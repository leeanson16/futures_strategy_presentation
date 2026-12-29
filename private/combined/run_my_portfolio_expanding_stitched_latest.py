"""
Combined on my portfolio, with expanding calendar-year windows.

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
in that year. Grouped handcraft weights, the correlation of Portfolio risk unit
returns, and the instrument diversification multiplier are estimated from
in-sample data only, then held through the following out-of-sample year.
IDM is 1 / sqrt(w' C w), capped at 2.5. Capital is 50,000,000 and the risk
target is 20%.

Jumbo costs use the jumbo instrument config. Added-market cash cost is the
copied spread times the multiplier, plus the copied commission. The cash
cost is measured at the price known before the in-sample end, then scaled
by price volatility known before the trade, relative to the volatility
known before the in-sample end. The cost screen uses the cash cost, price,
and volatility known before the trade. Rolls are excluded from profit.
MSCI EM cash cost is the copied spread of 0.18 times the multiplier, plus
the copied PerBlock commission of 2.07.

Two volatility labels are run. Fixed gives the volatility class 5.4% when
that class is active. Unfixed gives every active asset class, including
volatility, an equal share. Inside a class, similar groups and then
instruments share equally.

The out-of-sample years are stitched into one return series. Reported
figures are the after-cost stats of that stitched series.
"""

import json
import os
import sys

import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from performance_stats import MONTH
import run_jumbo_expanding_stitched_latest as jumbo
import run_jumbo_handcraft as base

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
COSTS = os.path.join(ROOT, "private/my_portfolio/costs.csv")
MARKET_PRICES = os.path.join(ROOT, "private/market_data/prices")
STAT_KEYS = jumbo.STAT_KEYS
VOL_MODES = jumbo.VOL_MODES

# Similar groups for the markets that are not already in the jumbo book.
# Existing jumbo groups stay as they are. A new market joins the matching
# similar group, or a new similar group inside its asset class.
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
    # The copied file stores the spread in price points and the commission
    # in cash. Combined uses one cash cost per contract.
    commission = max(
        float(row.per_block_cost),
        float(row.per_trade_cost),
        float(row.percentage_cost),
    )
    return float(row.spread_cost) * float(row.multiplier) + commission


def load_added():
    costs = pd.read_csv(COSTS).set_index("instrument")
    instruments = []
    skipped = []
    for stub, (group, subgroup) in ADDED_GROUPS.items():
        path = os.path.join(MARKET_PRICES, "%s.csv" % stub)
        if not os.path.exists(path):
            skipped.append(dict(market_code=stub, name=stub, reason="no price file"))
            continue
        frame = jumbo.read_price_csv(path)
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
        carry_path = os.path.join(MARKET_PRICES, "%s_carry.csv" % stub)
        if jumbo.usable_carry(carry_path) is None:
            skipped.append(dict(market_code=stub, name=stub, reason="no carry file"))
            continue
        row = costs.loc[stub]
        instruments.append(
            dict(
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
                carry_path=carry_path,
                note=None,
            )
        )
    return instruments, skipped


def load_book():
    instruments, skipped = jumbo.load_book()
    added, added_skipped = load_added()
    return instruments + added, skipped + added_skipped


def write_run(
    prepared,
    unit_returns,
    prices,
    skipped,
    sample_start,
    sample_end,
    fix_volatility,
    vol_stem,
    vol_text,
):
    windows, stitched, stitched_precost, warmup_end, first_year, last_year, sample_prices = (
        jumbo.expanding_windows(
            prepared, unit_returns, prices, sample_start, sample_end, fix_volatility
        )
    )
    stitched_daily = jumbo.stats_row(stitched)
    stitched_monthly = jumbo.stats_row(stitched, MONTH)
    precost_daily = jumbo.stats_row(stitched_precost)
    stem = "my_portfolio_expanding_stitched_1970_latest_%s" % vol_stem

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

    first_vol_year = None
    for window in windows:
        if window["volatility_weight"]:
            first_vol_year = window["out_sample_year"]
            break

    summary = dict(
        strategy="Combined, my portfolio, expanding calendar years, stitched out of sample",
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
            "Grouped handcraft weights, the correlation of Portfolio risk unit returns, "
            "and IDM are estimated from in-sample data, then held through the next "
            "out-of-sample year. Costs use the price and volatility known before "
            "the in-sample end as the reference, and the volatility known before "
            "the trade. The out-of-sample years are stitched into one return "
            "series, and the reported figures are the after-cost stats of that series."
        ),
        fix_volatility_class=fix_volatility,
        volatility_class=vol_text,
        volatility_weight_rule=(
            "5.4% when the volatility class is active"
            if fix_volatility
            else "equal share of each active asset class, including volatility"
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
        added_groups=ADDED_GROUPS,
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
        "Combined my portfolio, stitched expanding calendar years, %s" % vol_text,
        "======================================================",
        "Requested window: %s through latest, %s." % (sample_start.date(), sample_end.date()),
        "My portfolio dates %s -> %s. The sample starts on the requested date, or on the first price if prices begin later."
        % (sample_prices.index.min().date(), sample_prices.index.max().date()),
        "Loaded %d instruments. Skipped %d." % (len(prepared), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM capped at %.1f."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, base.IDM_CAP),
        (
            "Volatility class fixed at 5.4% when that class is active. The other active classes share the rest equally."
            if fix_volatility
            else "Each active asset class, including volatility, gets an equal share."
        ),
        "Inside a class, similar groups share equally, and instruments share their group equally.",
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
    instruments, skipped = load_book()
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

    for fix_volatility, vol_stem, vol_text in VOL_MODES:
        write_run(
            prepared,
            returns,
            prices,
            skipped,
            sample_start,
            sample_end,
            fix_volatility,
            vol_stem,
            vol_text,
        )


if __name__ == "__main__":
    main()
