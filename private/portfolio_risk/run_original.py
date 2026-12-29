"""
Original portfolio risk: the portfolio risk example.

Half the risk is the S&P 500 future and half is the US 10-year future.
The instrument diversification multiplier is 1.5, capital is $1,000,000, and
the risk target is 20%. There is no forecast and no cost. There is no
volatility instrument, so the 5.4% volatility-class weight is not used.
Reported returns run from 1970-01-01 through 2022-12-31. The shipped files
start in 1982.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import pandas as pd

ROOT = "/workspace"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import performance_stats
from performance_stats import calculate_stats, MONTH
from portfolio_risk import (
    aggregate_returns,
    calculate_perc_returns_for_dict,
    calculate_position_series_given_variable_risk_for_dict,
    calculate_variable_standard_deviation_for_risk_targeting_from_dict,
    create_fx_series_given_adjusted_prices_dict,
    get_data_dict,
    minimum_capital_for_sub_strategy,
    perc_returns_to_df,
)


def _sum_at_frequency(perc_return, at_frequency=performance_stats.NATURAL):
    # Pandas no longer accepts the "1M" offset. Month-end is the same bucket.
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return performance_stats._sum_at_frequency_original(perc_return, at_frequency=at_frequency)


performance_stats._sum_at_frequency_original = performance_stats.sum_at_frequency
performance_stats.sum_at_frequency = _sum_at_frequency

SAMPLE_START = pd.Timestamp("1970-01-01")
SAMPLE_END = pd.Timestamp("2022-12-31")
CAPITAL = 1_000_000
RISK_TARGET = 0.2
IDM = 1.5
WEIGHTS = dict(sp500=0.5, us10=0.5)
MULTIPLIERS = dict(sp500=5, us10=1000)


def flat(row):
    return {key: float(value) for key, value in row.items()}


def main():
    adjusted_prices, current_prices = get_data_dict()
    fx_series_dict = create_fx_series_given_adjusted_prices_dict(adjusted_prices)
    std_dev_dict = calculate_variable_standard_deviation_for_risk_targeting_from_dict(
        adjusted_prices=adjusted_prices,
        current_prices=current_prices,
        annualise_stdev=True,
        use_perc_returns=True,
    )
    positions = calculate_position_series_given_variable_risk_for_dict(
        capital=CAPITAL,
        risk_target_tau=RISK_TARGET,
        idm=IDM,
        weights=WEIGHTS,
        fx_series_dict=fx_series_dict,
        multipliers=MULTIPLIERS,
        std_dev_dict=std_dev_dict,
    )
    perc_return_dict = calculate_perc_returns_for_dict(
        position_contracts_dict=positions,
        fx_series=fx_series_dict,
        multipliers=MULTIPLIERS,
        capital=CAPITAL,
        adjusted_prices=adjusted_prices,
    )
    aggregate = aggregate_returns(perc_return_dict)
    reported = aggregate[(aggregate.index >= SAMPLE_START) & (aggregate.index <= SAMPLE_END)].dropna()
    natural = calculate_stats(reported)
    monthly = calculate_stats(reported, MONTH)
    instrument_code = "us10"
    minimum_capital = float(
        minimum_capital_for_sub_strategy(
            multiplier=MULTIPLIERS[instrument_code],
            risk_target=RISK_TARGET,
            fx=float(fx_series_dict[instrument_code].iloc[-1]),
            idm=IDM,
            weight=WEIGHTS[instrument_code],
            instrument_risk_ann_perc=float(std_dev_dict[instrument_code].iloc[-1]),
            price=float(current_prices[instrument_code].iloc[-1]),
        )
    )
    coverage = {}
    for code in ("sp500", "us10"):
        series = adjusted_prices[code].dropna()
        coverage[code] = dict(
            rows=int(series.shape[0]),
            start=str(series.index.min().date()),
            end=str(series.index.max().date()),
        )
    summary = dict(
        strategy="Portfolio risk, original example",
        method=(
            "Portfolio risk variable-risk portfolio. Half S&P 500, half US 10-year, "
            "IDM 1.5, capital 1,000,000, risk target 20%. No volatility instrument, "
            "so the 5.4% volatility-class weight is not used. No forecast and no costs."
        ),
        volatility_weight_applied=False,
        volatility_instrument_weight=0.0,
        volatility_weight_reason="the original book is S&P 500 and US 10-year only",
        instrument_weights=WEIGHTS,
        requested_start=str(SAMPLE_START.date()),
        requested_end=str(SAMPLE_END.date()),
        return_start=str(reported.index.min().date()),
        return_end=str(reported.index.max().date()),
        return_rows=int(reported.shape[0]),
        data_coverage=coverage,
        parameters=dict(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            idm=IDM,
            multipliers=MULTIPLIERS,
            us10_minimum_capital_for_sub_strategy=minimum_capital,
            final_positions={
                code: float(positions[code].dropna().iloc[-1]) for code in positions
            },
        ),
        stats_natural=flat(natural),
        stats_monthly=flat(monthly),
    )
    with open(os.path.join(HERE, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    returns = perc_returns_to_df(perc_return_dict)
    frame = pd.DataFrame(
        {
            "sp500_position": positions["sp500"],
            "us10_position": positions["us10"],
            "sp500_perc_return": returns["sp500"],
            "us10_perc_return": returns["us10"],
            "aggregate_perc_return": aggregate,
        }
    )
    frame = frame.loc[(frame.index >= SAMPLE_START) & (frame.index <= SAMPLE_END)]
    frame.to_csv(os.path.join(HERE, "returns_and_positions.csv"))

    lines = [
        "Portfolio risk, original example",
        "====================================",
        "Requested window: 1970-01-01 through 2022-12-31.",
        "Instruments: S&P 500 50%, US 10-year 50%. IDM 1.5. Capital $1,000,000. Risk target 20%.",
        "No volatility instrument. Volatility instrument weight: 0. The 5.4% rule is not used.",
        "No forecast and no costs.",
    ]
    for code, row in coverage.items():
        lines.append("  %s: %s -> %s (%d price rows)" % (code, row["start"], row["end"], row["rows"]))
    lines.append(
        "Reported portfolio returns: %d, %s -> %s."
        % (reported.shape[0], reported.index.min().date(), reported.index.max().date())
    )
    lines.append("US 10-year sub-strategy minimum capital: %s" % f"{minimum_capital:,.2f}")
    lines.append("")
    lines.append("Portfolio stats (natural / daily):")
    for key, value in flat(natural).items():
        lines.append("  %s: %.6f" % (key, value))
    lines.append("")
    lines.append("Portfolio stats (monthly, the monthly method):")
    for key, value in flat(monthly).items():
        lines.append("  %s: %.6f" % (key, value))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(HERE, "summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
