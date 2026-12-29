"""
Risk target on the full-size S&P 500, with expanding calendar-year windows.

The in-sample window starts only after at least one year of prices. Each
step uses complete calendar years: one in-sample year, then the next year
out of sample; then two in-sample years and the following year; and so on.
The in-sample estimate is the risk target fixed annual risk, the standard
deviation of the last 30 percentage changes on or before the in-sample end.
That risk is held fixed through the out-of-sample year. Capital is 100,000,
the risk target is 20%, and the multiplier is 5. No costs.

The shipped sp500.csv is the micro series from 2019. This run uses the
full-size S&P series in sp500_full_size.csv, from 1997-12-11 to 2026-12-16.
The unfinished year 2026 is not an out-of-sample year.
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
DATA_FILE = os.path.join(OUT_DIR, "sp500_full_size.csv")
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


def stats_row(series, at_frequency=performance_stats.NATURAL):
    return {key: float(value) for key, value in calculate_stats(series, at_frequency).items()}


def year_is_complete(prices, year):
    year_end = pd.Timestamp("%d-12-31" % year)
    return prices.index.max() >= year_end


def main():
    data = pd.read_csv(DATA_FILE)
    data.index = pd.to_datetime(data["index"], format="mixed")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    data = data.dropna(subset=["adjusted", "underlying"])

    first_price = data.index.min()
    warmup_end = first_price + pd.DateOffset(years=1)
    first_in_sample_year = warmup_end.year
    if pd.Timestamp("%d-01-01" % first_in_sample_year) < warmup_end:
        first_in_sample_year += 1

    last_complete_year = data.index.max().year
    if not year_is_complete(data, last_complete_year):
        last_complete_year -= 1

    windows = []
    in_sample_year = first_in_sample_year
    while in_sample_year + 1 <= last_complete_year:
        out_sample_year = in_sample_year + 1
        in_sample_start = pd.Timestamp("%d-01-01" % first_in_sample_year)
        in_sample_end = pd.Timestamp("%d-12-31" % in_sample_year)
        out_sample_start = pd.Timestamp("%d-01-01" % out_sample_year)
        out_sample_end = pd.Timestamp("%d-12-31" % out_sample_year)

        # Risk uses only prices known at the in-sample end.
        in_sample_prices = data.loc[:in_sample_end]
        risk = float(
            calculate_standard_deviation_for_risk_targeting(
                adjusted_price=in_sample_prices.adjusted,
                current_price=in_sample_prices.underlying,
            )
        )
        prices = data.loc[:out_sample_end]
        fx_series = pd.Series(1.0, index=prices.index)
        position = calculate_position_series_given_fixed_risk(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            current_price=prices.underlying,
            fx=fx_series,
            multiplier=MULTIPLIER,
            instrument_risk_ann_perc=risk,
        )
        capital_required = pd.Series(CAPITAL, index=prices.index)
        perc_return = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=prices.adjusted,
            fx_series=fx_series,
            capital_required=capital_required,
            multiplier=MULTIPLIER,
        )
        reported = perc_return[
            (perc_return.index >= out_sample_start) & (perc_return.index <= out_sample_end)
        ].dropna()
        daily = stats_row(reported)
        monthly = stats_row(reported, MONTH)
        windows.append(
            dict(
                in_sample_start=str(in_sample_start.date()),
                in_sample_end=str(in_sample_end.date()),
                in_sample_years=in_sample_year - first_in_sample_year + 1,
                out_sample_year=out_sample_year,
                out_sample_start=str(reported.index.min().date()),
                out_sample_end=str(reported.index.max().date()),
                out_sample_rows=int(reported.shape[0]),
                fixed_instrument_risk_ann_perc=risk,
                stats_natural=daily,
                stats_monthly=monthly,
            )
        )
        in_sample_year += 1

    average_daily = {
        key: float(pd.Series([window["stats_natural"][key] for window in windows]).mean())
        for key in STAT_KEYS
    }
    average_monthly = {
        key: float(pd.Series([window["stats_monthly"][key] for window in windows]).mean())
        for key in STAT_KEYS
    }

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
    pd.DataFrame(rows).to_csv(
        os.path.join(OUT_DIR, "expanding_oos_windows.csv"), index=False
    )

    summary = dict(
        strategy="Risk target, S&P 500 only, expanding calendar years",
        method=(
            "In-sample risk is the risk target estimate from the last 30 percentage "
            "changes on or before the in-sample end. That fixed risk sizes the "
            "following calendar year. The in-sample window expands by one year "
            "after each out-of-sample year. Reported figures are the equal-weight "
            "average of the out-of-sample window stats."
        ),
        data_file="private/risk_target/sp500_full_size.csv",
        instrument="SP500",
        multiplier=MULTIPLIER,
        capital=CAPITAL,
        risk_target_tau=RISK_TARGET,
        data_start=str(data.index.min().date()),
        data_end=str(data.index.max().date()),
        warmup_end=str(warmup_end.date()),
        first_in_sample_year=first_in_sample_year,
        last_out_sample_year=last_complete_year,
        window_count=len(windows),
        average_out_sample_stats_natural=average_daily,
        average_out_sample_stats_monthly=average_monthly,
        windows=windows,
    )
    with open(os.path.join(OUT_DIR, "expanding_oos_average_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        "Risk target, expanding calendar years",
        "====================================",
        "Full-size S&P 500. Data %s -> %s."
        % (data.index.min().date(), data.index.max().date()),
        "First in-sample year starts only after one year of prices, on %s."
        % warmup_end.date(),
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (
            first_in_sample_year,
            first_in_sample_year + 1,
            last_complete_year,
            len(windows),
        ),
        "Each window estimates risk target risk from the last 30 changes at the in-sample end,",
        "then holds that risk fixed through the next calendar year. No costs.",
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
    with open(os.path.join(OUT_DIR, "expanding_oos_average_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
