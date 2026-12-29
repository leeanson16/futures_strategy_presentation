"""
Risk target with expanding calendar-year windows through the latest prices.

Two sample windows are used: 1970-01-01 through the latest price, and
2000-01-01 through the latest price. The long book series starts on
1982-09-14 and ends on 2022-09-30, so the 1970 window uses that series
and a requested 1970 start begins when the future exists. The full-size
S&P series starts on 1997-12-11 and ends on 2026-12-16, so the 2000
window uses that series. The two series are not spliced.

The first in-sample year starts only after at least one year of prices,
and only on a complete calendar year. Each in-sample window and each
out-of-sample year is a complete calendar year. The in-sample window
starts at one year and then grows by one year. The next calendar year is
the out-of-sample year. An unfinished calendar year is not scored.

Every fitted parameter is measured on in-sample prices only. Risk target
risk is the standard deviation of the last 30 percentage changes on or
before the in-sample end. That risk is held fixed through the following
out-of-sample year. Capital is 100,000, the risk target is 20%, and the
multiplier is 5. No forecast and no costs.

Risk target trades the S&P 500 only. There is no volatility market, so
fixing the volatility-class weight at 5.4%, and leaving that class
unfixed, are the same book.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)

import performance_stats
from performance_stats import MONTH, calculate_perc_returns, calculate_stats
from risk_target import (
    calculate_position_series_given_fixed_risk,
    calculate_standard_deviation_for_risk_targeting,
)


def _sum_at_frequency(perc_return, at_frequency=performance_stats.NATURAL):
    # Pandas no longer accepts the "1M" offset. Month-end is the same bucket.
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return performance_stats._sum_at_frequency_original(perc_return, at_frequency=at_frequency)


performance_stats._sum_at_frequency_original = performance_stats.sum_at_frequency
performance_stats.sum_at_frequency = _sum_at_frequency

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MULTIPLIER = 5.0
CAPITAL = 100000.0
RISK_TARGET = 0.2
STAT_KEYS = (
    "ann_mean",
    "ann_std",
    "sharpe_ratio",
    "skew",
    "avg_drawdown",
    "max_drawdown",
    "quant_ratio_lower",
    "quant_ratio_upper",
)
SAMPLES = (
    (
        "1970-01-01",
        "1970_latest",
        "sp500_sample.csv",
        "Sample S&P 500",
    ),
    (
        "2000-01-01",
        "2000_latest",
        "sp500_full_size.csv",
        "Full-size S&P 500",
    ),
)
VOL_MODES = (
    (True, "vol54", "volatility class fixed at 5.4%"),
    (False, "vol_equal", "volatility class not fixed"),
)


def stats_row(series, at_frequency=performance_stats.NATURAL):
    # The quantile functions write NaN back into the series they are given.
    clean = series.copy()
    return {key: float(value) for key, value in calculate_stats(clean, at_frequency).items()}


def year_end(year):
    return pd.Timestamp("%d-12-31" % year)


def year_start(year):
    return pd.Timestamp("%d-01-01" % year)


def last_complete_year(prices, sample_end):
    last_year = min(prices.index.max().year, sample_end.year)
    while last_year >= prices.index.min().year:
        end = year_end(last_year)
        if end <= sample_end and prices.index.max() >= end:
            return last_year
        last_year -= 1
    raise ValueError("No complete calendar year inside the sample")


def first_in_sample_year(prices, sample_start, sample_end):
    first_price = prices.index.min()
    warmup_end = first_price + pd.DateOffset(years=1)
    year = max(sample_start.year, warmup_end.year)
    if year_start(year) < warmup_end:
        year += 1
    if year_start(year) < sample_start:
        year = sample_start.year
        if year_start(year) < warmup_end:
            year += 1
    last_year = last_complete_year(prices, sample_end)
    # The first out-of-sample year also has to be a complete calendar year.
    if year + 1 > last_year:
        raise ValueError("Sample is too short for one in-sample year and one out-of-sample year")
    return year, warmup_end


def expanding_windows(data, sample_start, sample_end):
    prices = data.loc[data.index <= sample_end].copy()
    if prices.empty:
        raise ValueError("No prices inside the sample")
    in_sample_year = first_in_sample_year(prices, sample_start, sample_end)[0]
    warmup_end = first_in_sample_year(prices, sample_start, sample_end)[1]
    first_year = in_sample_year
    last_year = last_complete_year(prices, sample_end)
    windows = []
    while in_sample_year + 1 <= last_year:
        out_sample_year = in_sample_year + 1
        in_sample_end = year_end(in_sample_year)
        out_sample_start = year_start(out_sample_year)
        out_sample_end = year_end(out_sample_year)

        # Risk uses only prices known at the in-sample end.
        in_sample_prices = prices.loc[:in_sample_end]
        risk = float(
            calculate_standard_deviation_for_risk_targeting(
                adjusted_price=in_sample_prices.adjusted,
                current_price=in_sample_prices.underlying,
            )
        )
        path = prices.loc[:out_sample_end]
        fx_series = pd.Series(1.0, index=path.index)
        position = calculate_position_series_given_fixed_risk(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            current_price=path.underlying,
            fx=fx_series,
            multiplier=MULTIPLIER,
            instrument_risk_ann_perc=risk,
        )
        capital_required = pd.Series(CAPITAL, index=path.index)
        perc_return = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=path.adjusted,
            fx_series=fx_series,
            capital_required=capital_required,
            multiplier=MULTIPLIER,
        )
        reported = perc_return[
            (perc_return.index >= out_sample_start) & (perc_return.index <= out_sample_end)
        ].dropna()
        windows.append(
            dict(
                in_sample_start=str(year_start(first_year).date()),
                in_sample_end=str(in_sample_end.date()),
                in_sample_years=in_sample_year - first_year + 1,
                out_sample_year=out_sample_year,
                out_sample_start=str(reported.index.min().date()),
                out_sample_end=str(reported.index.max().date()),
                out_sample_rows=int(reported.shape[0]),
                fixed_instrument_risk_ann_perc=risk,
                stats_natural=stats_row(reported),
                stats_monthly=stats_row(reported, MONTH),
            )
        )
        in_sample_year += 1
    return windows, warmup_end, first_year, last_year, prices


def average_stats(windows, key):
    return {
        stat: float(pd.Series([window[key][stat] for window in windows]).mean())
        for stat in STAT_KEYS
    }


def load_prices(filename):
    data = pd.read_csv(os.path.join(OUT_DIR, filename))
    data.index = pd.to_datetime(data["index"], format="mixed")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    return data.dropna(subset=["adjusted", "underlying"])


def write_run(data, sample_start, sample_end, label, data_file, data_name, fix_volatility, vol_stem, vol_text):
    windows, warmup_end, first_year, last_year, prices = expanding_windows(
        data, sample_start, sample_end
    )
    average_daily = average_stats(windows, "stats_natural")
    average_monthly = average_stats(windows, "stats_monthly")
    stem = "expanding_%s_%s" % (label, vol_stem)

    rows = []
    for window in windows:
        row = dict(
            in_sample_start=window["in_sample_start"],
            in_sample_end=window["in_sample_end"],
            in_sample_years=window["in_sample_years"],
            out_sample_year=window["out_sample_year"],
            out_sample_rows=window["out_sample_rows"],
            fixed_instrument_risk_ann_perc=window["fixed_instrument_risk_ann_perc"],
        )
        for key in STAT_KEYS:
            row["daily_" + key] = window["stats_natural"][key]
            row["monthly_" + key] = window["stats_monthly"][key]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, stem + "_windows.csv"), index=False)

    summary = dict(
        strategy="Risk target, S&P 500 only, expanding calendar years",
        method=(
            "In-sample risk is the risk target estimate from the last 30 percentage "
            "changes on or before the in-sample end. That fixed risk sizes the "
            "following calendar year. The in-sample window expands by one year "
            "after each out-of-sample year. Reported figures are the equal-weight "
            "average of the out-of-sample window stats. Every fitted parameter is "
            "measured on in-sample prices only."
        ),
        data_file="private/risk_target/%s" % data_file,
        data_name=data_name,
        instrument="sp500",
        snp_only=True,
        fix_volatility_class=fix_volatility,
        volatility_weight_applied=False,
        volatility_weight_reason="one instrument and no volatility market",
        volatility_class=vol_text,
        requested_start=str(sample_start.date()),
        requested_end="latest",
        latest_price=str(sample_end.date()),
        data_start=str(prices.index.min().date()),
        data_end=str(prices.index.max().date()),
        warmup_end=str(warmup_end.date()),
        first_in_sample_year=first_year,
        last_out_sample_year=last_year,
        window_count=len(windows),
        multiplier=MULTIPLIER,
        capital=CAPITAL,
        risk_target_tau=RISK_TARGET,
        average_out_sample_stats_natural=average_daily,
        average_out_sample_stats_monthly=average_monthly,
        windows=windows,
    )
    with open(os.path.join(OUT_DIR, stem + "_average_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        "Risk target, expanding calendar years, %s" % vol_text,
        "==========================================",
        "Requested window: %s through latest, %s." % (sample_start.date(), sample_end.date()),
        "%s. Data %s -> %s." % (data_name, prices.index.min().date(), prices.index.max().date()),
        "One instrument. The 5.4% volatility-class weight is not used.",
        "First in-sample year starts only after one year of prices, on %s."
        % warmup_end.date(),
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (first_year, first_year + 1, last_year, len(windows)),
        "Each window estimates risk target risk from the last 30 changes at the in-sample end,",
        "then holds that risk fixed through the next calendar year. Parameters are in-sample only.",
        "No forecast and no costs.",
        "The figures below are the average of the out-of-sample window stats.",
        "",
        "Average out-of-sample stats (natural / daily):",
    ]
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, average_daily[key]))
    lines.append("")
    lines.append("Average out-of-sample stats (monthly):")
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, average_monthly[key]))
    lines.append("")
    lines.append("Out-of-sample windows:")
    for window in windows:
        lines.append(
            "  IS %s to %s (%d year%s), OOS %d, risk %.6f, daily Sharpe %.4f, monthly Sharpe %.4f"
            % (
                window["in_sample_start"],
                window["in_sample_end"],
                window["in_sample_years"],
                "" if window["in_sample_years"] == 1 else "s",
                window["out_sample_year"],
                window["fixed_instrument_risk_ann_perc"],
                window["stats_natural"]["sharpe_ratio"],
                window["stats_monthly"]["sharpe_ratio"],
            )
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, stem + "_average_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)
    return summary


def main():
    for sample_start, label, data_file, data_name in SAMPLES:
        data = load_prices(data_file)
        sample_start = pd.Timestamp(sample_start)
        sample_end = data.index.max()
        for fix_volatility, vol_stem, vol_text in VOL_MODES:
            write_run(
                data,
                sample_start,
                sample_end,
                label,
                data_file,
                data_name,
                fix_volatility,
                vol_stem,
                vol_text,
            )


if __name__ == "__main__":
    main()
