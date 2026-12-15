"""
Strategy 3 on the shipped S&P 500 future.

Chapter 3 sizes one instrument. The example is the S&P 500, multiplier 5,
capital 100,000, risk target 20%. There is no second instrument and no
volatility market, so the 5.4% volatility-class weight is not used. Reported
returns run from 1970-01-01 through 2022-12-31. The shipped file starts on
1982-09-14 and ends on 2022-09-30, so that is the span inside the window.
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
from chapter1 import calculate_perc_returns, calculate_stats, MONTH

def _sum_at_frequency(perc_return, at_frequency=chapter1.NATURAL):
    # Pandas no longer accepts the book's "1M" offset. Month-end is the same bucket.
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return chapter1._sum_at_frequency_original(perc_return, at_frequency=at_frequency)


chapter1._sum_at_frequency_original = chapter1.sum_at_frequency
chapter1.sum_at_frequency = _sum_at_frequency
from chapter2 import calculate_minimum_capital
from chapter3 import (
    calculate_position_series_given_variable_risk,
    calculate_turnover,
    standardDeviation,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_START = pd.Timestamp("1970-01-01")
SAMPLE_END = pd.Timestamp("2022-12-31")
CAPITAL = 100000.0
MULTIPLIER = 5.0
RISK_TARGET = 0.2
RUNS = (
    ("1970-01-01", "2022-12-31", True, "sp500_1970_2022_one_month"),
    ("1970-01-01", "2022-12-31", False, "sp500_1970_2022_from_first_price"),
    ("2000-01-01", "2021-12-31", True, "sp500_2000_2021_one_month"),
    ("2000-01-01", "2021-12-31", False, "sp500_2000_2021_from_first_price"),
)


def main():
    data = pd.read_csv(os.path.join(ROOT, "sp500.csv"))
    data.index = pd.to_datetime(data["index"], format="mixed")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    data = data.dropna(subset=["adjusted", "underlying"])

    adjusted_price = data.adjusted
    current_price = data.underlying
    fx_series = pd.Series(1.0, index=data.index)
    instrument_risk = standardDeviation(
        adjusted_price=adjusted_price,
        current_price=current_price,
        use_perc_returns=True,
        annualise_stdev=True,
    )
    position = calculate_position_series_given_variable_risk(
        capital=CAPITAL,
        fx=fx_series,
        instrument_risk=instrument_risk,
        risk_target_tau=RISK_TARGET,
        multiplier=MULTIPLIER,
    )
    capital_series = pd.Series(CAPITAL, index=data.index)
    perc_return = calculate_perc_returns(
        position_contracts_held=position,
        adjusted_price=adjusted_price,
        fx_series=fx_series,
        capital_required=capital_series,
        multiplier=MULTIPLIER,
    )
    reported = perc_return[(perc_return.index >= SAMPLE_START) & (perc_return.index <= SAMPLE_END)]
    reported = reported.dropna()
    position_reported = position.reindex(reported.index)
    natural = calculate_stats(reported)
    monthly = calculate_stats(reported, MONTH)
    final_risk = float(instrument_risk.iloc[-1])
    final_price = float(current_price.iloc[-1])
    final_position = float(position.dropna().iloc[-1])
    minimum_capital = float(
        calculate_minimum_capital(
            multiplier=MULTIPLIER,
            risk_target=RISK_TARGET,
            fx=1,
            instrument_risk_ann_perc=final_risk,
            price=final_price,
        )
    )
    turnover = float(calculate_turnover(position, average_position=position))
    natural_row = {key: float(value) for key, value in natural.items()}
    monthly_row = {key: float(value) for key, value in monthly.items()}

    summary = dict(
        strategy="Strategy three, S&P 500 only",
        method=(
            "Chapter 3 variable risk sizing on the shipped S&P 500 future. "
            "One instrument, so the 5.4% volatility-class weight is not used. "
            "Capital 100,000, risk target 20%, multiplier 5. No forecast and no costs."
        ),
        instrument="sp500",
        snp_only=True,
        volatility_weight_applied=False,
        volatility_weight_reason="one instrument and no volatility market",
        data_file="sp500.csv",
        requested_start=str(SAMPLE_START.date()),
        requested_end=str(SAMPLE_END.date()),
        data_start=str(data.index.min().date()),
        data_end=str(data.index.max().date()),
        return_start=str(reported.index.min().date()),
        return_end=str(reported.index.max().date()),
        return_rows=int(reported.shape[0]),
        parameters=dict(
            multiplier=MULTIPLIER,
            risk_target_tau=RISK_TARGET,
            capital=CAPITAL,
            fx=1.0,
            final_instrument_risk_ann_perc=final_risk,
            final_price=final_price,
            final_position_contracts=final_position,
            minimum_capital=minimum_capital,
            annualised_turnover=turnover,
        ),
        stats_natural=natural_row,
        stats_monthly=monthly_row,
    )
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    frame = pd.DataFrame(
        dict(
            perc_return=reported,
            position=position_reported,
        )
    )
    frame.to_csv(os.path.join(OUT_DIR, "returns_and_positions.csv"))

    lines = [
        "Strategy 3, S&P 500 only",
        "========================",
        "Requested window: 1970-01-01 through 2022-12-31.",
        "One instrument. The 5.4% volatility-class weight is not used.",
        "Data: sp500.csv (%s -> %s, %d price rows)."
        % (data.index.min().date(), data.index.max().date(), len(data)),
        "Reported returns: %d, %s -> %s."
        % (reported.shape[0], reported.index.min().date(), reported.index.max().date()),
        "Capital %s, risk target %.0f%%, multiplier %.0f."
        % (f"{CAPITAL:,.0f}", RISK_TARGET * 100, MULTIPLIER),
        "Final instrument risk (ann %%): %.6f" % final_risk,
        "Minimum capital: %s" % f"{minimum_capital:,.2f}",
        "Final position contracts: %.4f" % final_position,
        "Annualised turnover: %.6f" % turnover,
        "",
        "Stats (natural / daily):",
    ]
    for key, value in natural_row.items():
        lines.append("  %s: %.6f" % (key, value))
    lines.append("")
    lines.append("Stats (monthly):")
    for key, value in monthly_row.items():
        lines.append("  %s: %.6f" % (key, value))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as handle:
        handle.write(text)
    print(text)
    save_start_rules(data)


def save_start_rules(data):
    # The first month stays in the EWMA volatility estimate and is not traded.
    first = data.index.min()
    add_on = pd.Timestamp(first) + pd.DateOffset(months=1)
    for sample_start, sample_end, wait_one_month, stem in RUNS:
        sample_start = pd.Timestamp(sample_start)
        sample_end = pd.Timestamp(sample_end)
        prices = data.loc[:sample_end]
        fx_series = pd.Series(1.0, index=prices.index)
        instrument_risk = standardDeviation(
            adjusted_price=prices.adjusted,
            current_price=prices.underlying,
            use_perc_returns=True,
            annualise_stdev=True,
        )
        position = calculate_position_series_given_variable_risk(
            capital=CAPITAL,
            fx=fx_series,
            instrument_risk=instrument_risk,
            risk_target_tau=RISK_TARGET,
            multiplier=MULTIPLIER,
        )
        if wait_one_month:
            position = position.copy()
            position.loc[position.index < add_on] = float("nan")
        capital_series = pd.Series(CAPITAL, index=prices.index)
        perc_return = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=prices.adjusted,
            fx_series=fx_series,
            capital_required=capital_series,
            multiplier=MULTIPLIER,
        )
        reported = perc_return[(perc_return.index >= sample_start) & (perc_return.index <= sample_end)]
        reported = reported.dropna()
        final_risk = float(instrument_risk.dropna().iloc[-1])
        final_price = float(prices.underlying.iloc[-1])
        final_position = float(position.dropna().iloc[-1])
        minimum_capital = float(
            calculate_minimum_capital(
                multiplier=MULTIPLIER,
                risk_target=RISK_TARGET,
                fx=1,
                instrument_risk_ann_perc=final_risk,
                price=final_price,
            )
        )
        position_reported = position.reindex(reported.index)
        turnover = float(calculate_turnover(position_reported, average_position=position_reported))
        natural_row = {key: float(value) for key, value in calculate_stats(reported).items()}
        monthly_row = {key: float(value) for key, value in calculate_stats(reported, MONTH).items()}
        start_rule = (
            "The position starts after one calendar month of prices."
            if wait_one_month
            else "The position starts when the volatility estimate exists."
        )
        summary = dict(
            strategy="Strategy three, S&P 500 only",
            method=(
                "Chapter 3 variable risk sizing on the shipped S&P 500 future. "
                "One instrument, so the 5.4%% volatility-class weight is not used. "
                "Capital 100,000, risk target 20%%, multiplier 5. %s "
                "No forecast and no costs."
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
            return_start=str(reported.index.min().date()),
            return_end=str(reported.index.max().date()),
            return_rows=int(reported.shape[0]),
            parameters=dict(
                multiplier=MULTIPLIER,
                risk_target_tau=RISK_TARGET,
                capital=CAPITAL,
                fx=1.0,
                final_instrument_risk_ann_perc=final_risk,
                final_price=final_price,
                final_position_contracts=final_position,
                minimum_capital=minimum_capital,
                annualised_turnover=turnover,
            ),
            stats_natural=natural_row,
            stats_monthly=monthly_row,
        )
        with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")
        reported.rename("perc_return").to_csv(os.path.join(OUT_DIR, stem + "_returns.csv"))
        lines = [
            "Strategy 3, S&P 500 only",
            "========================",
            "Requested window: %s through %s." % (sample_start.date(), sample_end.date()),
            "One instrument. The 5.4% volatility-class weight is not used.",
            "%s No forecast and no costs." % start_rule,
            "Reported returns: %d, %s -> %s."
            % (reported.shape[0], reported.index.min().date(), reported.index.max().date()),
            "Capital %s, risk target %.0f%%, multiplier %.0f."
            % (f"{CAPITAL:,.0f}", RISK_TARGET * 100, MULTIPLIER),
            "Final instrument risk (ann %%): %.6f" % final_risk,
            "Minimum capital: %s" % f"{minimum_capital:,.2f}",
            "Final position contracts: %.4f" % final_position,
            "Annualised turnover: %.6f" % turnover,
            "",
            "Stats (natural / daily):",
        ]
        for key, value in natural_row.items():
            lines.append("  %s: %.6f" % (key, value))
        lines.append("")
        lines.append("Stats (monthly):")
        for key, value in monthly_row.items():
            lines.append("  %s: %.6f" % (key, value))
        text = "\n".join(lines) + "\n"
        with open(os.path.join(OUT_DIR, stem + "_summary.txt"), "w") as handle:
            handle.write(text)
        print(text)


if __name__ == "__main__":
    main()
