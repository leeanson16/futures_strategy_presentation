"""
Risk target on the shipped S&P 500 future.

Risk target sizes one contract with a single annual risk estimate: the standard
deviation of the last 30 percentage price changes in the window, annualised.
Capital is 100,000 and the risk target is 20%. There is no second instrument
and no volatility market, so the 5.4% volatility-class weight is not used.
Each window is saved twice: the position starts after one calendar month of
prices, and the position starts on the first price. No forecast and no costs.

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

import performance_stats
from performance_stats import MONTH, calculate_perc_returns, calculate_stats
from risk_target import (
    calculate_minimum_capital,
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
RUNS = (
    ("1970-01-01", "2022-12-31", True, "sp500_1970_2022_one_month"),
    ("1970-01-01", "2022-12-31", False, "sp500_1970_2022_from_first_price"),
    ("2000-01-01", "2021-12-31", True, "sp500_2000_2021_one_month"),
    ("2000-01-01", "2021-12-31", False, "sp500_2000_2021_from_first_price"),
)


def stats_row(series, at_frequency=performance_stats.NATURAL):
    return {key: float(value) for key, value in calculate_stats(series, at_frequency).items()}


def write_window(reported, prices, sample_start, sample_end, stem, wait_one_month, risk, final_position):
    natural = stats_row(reported)
    monthly = stats_row(reported, MONTH)
    final_price = float(prices.underlying.iloc[-1])
    minimum_capital = float(
        calculate_minimum_capital(
            multiplier=MULTIPLIER,
            price=final_price,
            fx=1.0,
            instrument_risk_ann_perc=risk,
            risk_target=RISK_TARGET,
        )
    )
    start_rule = (
        "The position starts after one calendar month of prices."
        if wait_one_month
        else "The position starts on the first price."
    )
    summary = dict(
        strategy="Risk target, S&P 500 only",
        method=(
            "Risk target: one fixed annual risk from the last 30 percentage changes "
            "in the window. Capital 100,000, risk target 20%%, multiplier 5. "
            "One instrument, so the 5.4%% volatility-class weight is not used. "
            "%s No forecast and no costs."
            % start_rule
        ),
        instrument="sp500",
        snp_only=True,
        volatility_weight_applied=False,
        volatility_weight_reason="one instrument and no volatility market",
        wait_one_month=wait_one_month,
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
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            fx=1.0,
            fixed_instrument_risk_ann_perc=risk,
            risk_window_days=30,
            final_price=final_price,
            final_position_contracts=final_position,
            minimum_capital=minimum_capital,
        ),
        stats_natural=natural,
        stats_monthly=monthly,
    )
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    reported.rename("perc_return").to_csv(os.path.join(OUT_DIR, stem + "_returns.csv"))

    lines = [
        "Risk target, S&P 500 only",
        "========================",
        "Requested window: %s through %s." % (sample_start.date(), sample_end.date()),
        "One instrument. The 5.4% volatility-class weight is not used.",
        "%s No forecast and no costs." % start_rule,
        "Fixed annual risk from the last 30 percentage changes: %.6f." % risk,
        "Data in the risk estimate: %s -> %s, %d price rows."
        % (prices.index.min().date(), prices.index.max().date(), len(prices)),
        "Reported returns: %d, %s -> %s."
        % (reported.shape[0], reported.index.min().date(), reported.index.max().date()),
        "Capital %s, risk target %.0f%%, multiplier %.0f."
        % (f"{CAPITAL:,.0f}", RISK_TARGET * 100, MULTIPLIER),
        "Final position contracts: %.4f. Minimum capital: %s."
        % (final_position, f"{minimum_capital:,.2f}"),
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


def main():
    data = pd.read_csv(os.path.join(ROOT, "sp500.csv"))
    data.index = pd.to_datetime(data["index"], format="mixed")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    data = data.dropna(subset=["adjusted", "underlying"])
    first = data.index.min()
    add_on = pd.Timestamp(first) + pd.DateOffset(months=1)

    for sample_start, sample_end, wait_one_month, stem in RUNS:
        sample_start = pd.Timestamp(sample_start)
        sample_end = pd.Timestamp(sample_end)
        # The fixed risk is the last 30 changes on or before the window end.
        prices = data.loc[:sample_end]
        risk = float(
            calculate_standard_deviation_for_risk_targeting(
                adjusted_price=prices.adjusted,
                current_price=prices.underlying,
            )
        )
        fx_series = pd.Series(1.0, index=prices.index)
        position = calculate_position_series_given_fixed_risk(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            current_price=prices.underlying,
            fx=fx_series,
            multiplier=MULTIPLIER,
            instrument_risk_ann_perc=risk,
        )
        if wait_one_month:
            position = position.copy()
            position.loc[position.index < add_on] = float("nan")
        capital_required = pd.Series(CAPITAL, index=prices.index)
        perc_return = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=prices.adjusted,
            fx_series=fx_series,
            capital_required=capital_required,
            multiplier=MULTIPLIER,
        )
        reported = perc_return[(perc_return.index >= sample_start) & (perc_return.index <= sample_end)]
        reported = reported.dropna()
        final_position = float(position.dropna().iloc[-1])
        write_window(
            reported,
            prices,
            sample_start,
            sample_end,
            stem,
            wait_one_month,
            risk,
            final_position,
        )


if __name__ == "__main__":
    main()
