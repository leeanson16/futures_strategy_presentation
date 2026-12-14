"""
Strategy 1 on the shipped S&P 500 future.

Chapter 1 holds one contract. Capital required is multiplier times the current
price, so the percentage return is the futures move divided by that price.
There is no second instrument and no volatility market, so the 5.4%
volatility-class weight is not used. The position starts after one calendar
month of prices. No forecast and no costs.

The shipped file starts on 1982-09-14 and ends on 2022-09-30. A requested
1970 start therefore begins when the future exists.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chapter1
from chapter1 import MONTH, calculate_perc_returns, calculate_stats


def _sum_at_frequency(perc_return, at_frequency=chapter1.NATURAL):
    # Pandas no longer accepts the book's "1M" offset. Month-end is the same bucket.
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return chapter1._sum_at_frequency_original(perc_return, at_frequency=at_frequency)


chapter1._sum_at_frequency_original = chapter1.sum_at_frequency
chapter1.sum_at_frequency = _sum_at_frequency

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MULTIPLIER = 5.0
WINDOWS = (
    ("1970-01-01", "2022-12-31", "sp500_1970_2022"),
    ("2000-01-01", "2022-12-31", "sp500_2000_2022"),
    ("2000-01-01", "2021-12-31", "sp500_2000_2021"),
)


def stats_row(series, at_frequency=chapter1.NATURAL):
    return {key: float(value) for key, value in calculate_stats(series, at_frequency).items()}


def write_window(perc_return, prices, sample_start, sample_end, stem, wait_one_month):
    sample_start = pd.Timestamp(sample_start)
    sample_end = pd.Timestamp(sample_end)
    reported = perc_return[(perc_return.index >= sample_start) & (perc_return.index <= sample_end)]
    reported = reported.dropna()
    natural = stats_row(reported)
    monthly = stats_row(reported, MONTH)
    start_rule = (
        "The position starts after one calendar month of prices."
        if wait_one_month
        else "The position starts on the first price."
    )
    summary = dict(
        strategy="Strategy one, S&P 500 only",
        method=(
            "Chapter 1: hold one S&P 500 contract. Capital required is multiplier "
            "times the current price. One instrument, so the 5.4%% volatility-class "
            "weight is not used. %s No forecast and no costs."
            % start_rule
        ),
        wait_one_month=wait_one_month,
        instrument="sp500",
        snp_only=True,
        volatility_weight_applied=False,
        volatility_weight_reason="one instrument and no volatility market",
        data_file="sp500.csv",
        requested_start=str(sample_start.date()),
        requested_end=str(sample_end.date()),
        data_start=str(prices.index.min().date()),
        data_end=str(prices.index.max().date()),
        return_start=str(reported.index.min().date()),
        return_end=str(reported.index.max().date()),
        return_rows=int(reported.shape[0]),
        parameters=dict(
            multiplier=MULTIPLIER,
            position_contracts=1.0,
            capital="multiplier times the current underlying price",
            fx=1.0,
        ),
        stats_natural=natural,
        stats_monthly=monthly,
    )
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    reported.rename("perc_return").to_csv(os.path.join(OUT_DIR, stem + "_returns.csv"))

    lines = [
        "Strategy 1, S&P 500 only",
        "========================",
        "Requested window: %s through %s." % (sample_start.date(), sample_end.date()),
        "One contract. The 5.4% volatility-class weight is not used.",
        "%s No forecast and no costs." % start_rule,
        "Data: sp500.csv (%s -> %s, %d price rows)."
        % (prices.index.min().date(), prices.index.max().date(), len(prices)),
        "Reported returns: %d, %s -> %s."
        % (reported.shape[0], reported.index.min().date(), reported.index.max().date()),
        "Position: 1 contract. Capital required: multiplier %.0f times the current price."
        % MULTIPLIER,
        "",
        "Stats (natural / daily):",
    ]
    for key, value in natural.items():
        lines.append("  %s: %.6f" % (key, value))
    lines.append("")
    lines.append("Stats (monthly):")
    for key, value in monthly.items():
        lines.append("  %s: %.6f" % (key, value))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


def percentage_returns(data, wait_one_month):
    position = pd.Series(1.0, index=data.index)
    if wait_one_month:
        add_on = pd.Timestamp(data.index.min()) + pd.DateOffset(months=1)
        position.loc[position.index < add_on] = float("nan")
    capital_required = MULTIPLIER * data.underlying
    fx_series = pd.Series(1.0, index=data.index)
    return calculate_perc_returns(
        position_contracts_held=position,
        adjusted_price=data.adjusted,
        fx_series=fx_series,
        capital_required=capital_required,
        multiplier=MULTIPLIER,
    )


def main():
    data = pd.read_csv(os.path.join(ROOT, "sp500.csv"))
    data.index = pd.to_datetime(data["index"], format="mixed")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    data = data.dropna(subset=["adjusted", "underlying"])

    by_rule = {True: percentage_returns(data, True), False: percentage_returns(data, False)}
    for sample_start, sample_end, stem in WINDOWS:
        write_window(by_rule[True], data, sample_start, sample_end, stem, True)
    for sample_start, sample_end, wait_one_month, stem in (
        ("1970-01-01", "2022-12-31", True, "sp500_1970_2022_one_month"),
        ("1970-01-01", "2022-12-31", False, "sp500_1970_2022_from_first_price"),
        ("2000-01-01", "2021-12-31", True, "sp500_2000_2021_one_month"),
        ("2000-01-01", "2021-12-31", False, "sp500_2000_2021_from_first_price"),
    ):
        write_window(by_rule[wait_one_month], data, sample_start, sample_end, stem, wait_one_month)


if __name__ == "__main__":
    main()
