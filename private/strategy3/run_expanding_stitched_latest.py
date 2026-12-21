"""
Strategy 3 on the merged S&P 500, with expanding calendar-year windows.

Two sample windows are used: 1970-01-01 through the latest price, and
2000-01-01 through the latest price. The merged file keeps the original
shipped S&P rows, marked source=shipped, from 1982-09-14 to 2022-09-30,
then the updated rows, marked source=updated, through 2026-12-16. A
requested 1970 start begins when the future exists.

The first in-sample year starts only after at least one year of prices,
and only on a complete calendar year. Each in-sample window and each
out-of-sample year is a complete calendar year. The in-sample window
starts at one year and then grows by one year. The next calendar year is
the out-of-sample year. 2026 is unfinished, so it is not scored.

Chapter 3 risk is the blend of the 32-day exponential standard deviation
and its ten-year average. The position set on a date uses the estimate
from the previous date. Capital is 100,000, the risk target is 20%, and
the multiplier is 5. No forecast and no costs.

The out-of-sample years are stitched into one return series. Reported
figures are the stats of that stitched series.

Strategy 3 trades the S&P 500 only. There is no volatility market, so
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

import chapter1
from chapter1 import BUSINESS_DAYS_IN_YEAR, MONTH, calculate_perc_returns, calculate_stats
from chapter3 import standardDeviation


def _sum_at_frequency(perc_return, at_frequency=chapter1.NATURAL):
    # Pandas no longer accepts the book's "1M" offset. Month-end is the same bucket.
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return chapter1._sum_at_frequency_original(perc_return, at_frequency=at_frequency)


chapter1._sum_at_frequency_original = chapter1.sum_at_frequency
chapter1.sum_at_frequency = _sum_at_frequency

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(ROOT, "private", "merged_prices", "merged", "sp500.csv")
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
    ("1970-01-01", "1970_latest"),
    ("2000-01-01", "2000_latest"),
)
VOL_MODES = (
    (True, "vol54", "volatility class fixed at 5.4%"),
    (False, "vol_equal", "volatility class not fixed"),
)


def position_from_prior_risk(path, fx_series, instrument_risk):
    # The estimate on each date uses prices through that date.
    # Shift it so the position set on a date uses only the previous date.
    lagged_risk = instrument_risk.shift(1)
    daily_risk_price_terms = (
        lagged_risk / (BUSINESS_DAYS_IN_YEAR ** 0.5)
    ) * path.underlying
    return (
        CAPITAL
        * RISK_TARGET
        / (
            MULTIPLIER
            * fx_series
            * daily_risk_price_terms
            * (BUSINESS_DAYS_IN_YEAR ** 0.5)
        )
    )


def stats_row(series, at_frequency=chapter1.NATURAL):
    # The book quantile functions write NaN back into the series they are given.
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
    stitched = []
    while in_sample_year + 1 <= last_year:
        out_sample_year = in_sample_year + 1
        in_sample_end = year_end(in_sample_year)
        out_sample_start = year_start(out_sample_year)
        out_sample_end = year_end(out_sample_year)

        # Prices after the out-of-sample year stay out of this window.
        # The estimate on a date uses prices through that date, then it is
        # shifted so the trade uses only the previous date.
        path = prices.loc[:out_sample_end]
        instrument_risk = standardDeviation(
            adjusted_price=path.adjusted,
            current_price=path.underlying,
            use_perc_returns=True,
            annualise_stdev=True,
        )
        fx_series = pd.Series(1.0, index=path.index)
        position = position_from_prior_risk(path, fx_series, instrument_risk)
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
        stitched.append(reported)
        risk_before_out_sample = float(instrument_risk.loc[:in_sample_end].dropna().iloc[-1])
        windows.append(
            dict(
                in_sample_start=str(year_start(first_year).date()),
                in_sample_end=str(in_sample_end.date()),
                in_sample_years=in_sample_year - first_year + 1,
                out_sample_year=out_sample_year,
                out_sample_start=str(reported.index.min().date()),
                out_sample_end=str(reported.index.max().date()),
                out_sample_rows=int(reported.shape[0]),
                instrument_risk_ann_perc_before_out_sample=risk_before_out_sample,
                stats_natural=stats_row(reported),
                stats_monthly=stats_row(reported, MONTH),
            )
        )
        in_sample_year += 1
    stitched_returns = pd.concat(stitched).sort_index()
    stitched_returns = stitched_returns[~stitched_returns.index.duplicated(keep="last")]
    return windows, stitched_returns, warmup_end, first_year, last_year, prices


def write_run(data, sample_start, sample_end, label, fix_volatility, vol_stem, vol_text):
    windows, stitched, warmup_end, first_year, last_year, prices = expanding_windows(
        data, sample_start, sample_end
    )
    stitched_daily = stats_row(stitched)
    stitched_monthly = stats_row(stitched, MONTH)
    stem = "expanding_stitched_%s_%s" % (label, vol_stem)

    rows = []
    for window in windows:
        row = dict(
            in_sample_start=window["in_sample_start"],
            in_sample_end=window["in_sample_end"],
            in_sample_years=window["in_sample_years"],
            out_sample_year=window["out_sample_year"],
            out_sample_rows=window["out_sample_rows"],
            instrument_risk_ann_perc_before_out_sample=window[
                "instrument_risk_ann_perc_before_out_sample"
            ],
        )
        for key in STAT_KEYS:
            row["daily_" + key] = window["stats_natural"][key]
            row["monthly_" + key] = window["stats_monthly"][key]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, stem + "_windows.csv"), index=False)
    stitched.rename("stitched_perc_return").to_csv(
        os.path.join(OUT_DIR, stem + "_returns.csv")
    )

    summary = dict(
        strategy="Strategy three, S&P 500 only, expanding calendar years, stitched out of sample",
        method=(
            "Chapter 3 risk on each date uses prices through the previous date. "
            "The in-sample window expands by one year after each out-of-sample "
            "year. The out-of-sample years are stitched into one return series, "
            "and the reported figures are the stats of that series."
        ),
        data_file="private/merged_prices/merged/sp500.csv",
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
        stitched_start=str(stitched.index.min().date()),
        stitched_end=str(stitched.index.max().date()),
        stitched_rows=int(stitched.shape[0]),
        multiplier=MULTIPLIER,
        capital=CAPITAL,
        risk_target_tau=RISK_TARGET,
        stitched_out_sample_stats_natural=stitched_daily,
        stitched_out_sample_stats_monthly=stitched_monthly,
        windows=windows,
    )
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        "Strategy 3, stitched expanding calendar years, %s" % vol_text,
        "==========================================",
        "Requested window: %s through latest, %s." % (sample_start.date(), sample_end.date()),
        "Merged S&P 500. Data %s -> %s." % (prices.index.min().date(), prices.index.max().date()),
        "Shipped rows stay marked source=shipped. Later rows are source=updated.",
        "One instrument. The 5.4% volatility-class weight is not used.",
        "First in-sample year starts only after one year of prices, on %s."
        % warmup_end.date(),
        "First in-sample year: %d. Out-of-sample years: %d through %d. Windows: %d."
        % (first_year, first_year + 1, last_year, len(windows)),
        "Chapter 3 risk used on a date is estimated from prices before that date.",
        "No forecast and no costs.",
        "Stitched out-of-sample returns: %d, %s -> %s."
        % (stitched.shape[0], stitched.index.min().date(), stitched.index.max().date()),
        "The figures below are the stats of the stitched out-of-sample returns.",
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
    lines.append("Out-of-sample windows:")
    for window in windows:
        lines.append(
            "  IS %s to %s (%d year%s), OOS %d, risk before OOS %.6f, daily Sharpe %.4f, monthly Sharpe %.4f"
            % (
                window["in_sample_start"],
                window["in_sample_end"],
                window["in_sample_years"],
                "" if window["in_sample_years"] == 1 else "s",
                window["out_sample_year"],
                window["instrument_risk_ann_perc_before_out_sample"],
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
    data = pd.read_csv(DATA_FILE)
    data.index = pd.to_datetime(data["index"], format="mixed")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    data = data.dropna(subset=["adjusted", "underlying"])
    sample_end = data.index.max()

    for sample_start, label in SAMPLES:
        sample_start = pd.Timestamp(sample_start)
        for fix_volatility, vol_stem, vol_text in VOL_MODES:
            write_run(
                data,
                sample_start,
                sample_end,
                label,
                fix_volatility,
                vol_stem,
                vol_text,
            )


if __name__ == "__main__":
    main()
