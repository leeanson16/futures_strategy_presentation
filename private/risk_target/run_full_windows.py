"""
Risk target on the sample S&P 500, full sample windows.

Windows are 1970-01-01 through 2022-09-30, and 2000-01-01 through
2021-12-31. Each window is run with and without the one-month wait before
the instrument is added, and with the volatility-class weight fixed at
5.4% and left unfixed. Risk target trades the S&P 500 only, so the two
volatility-class labels are the same book.

The fixed annual risk is measured from in-sample prices only. It is the
standard deviation of the last 30 percentage changes, or of every change
available if fewer than 30 exist, on the date the position is first set.
That risk is then held for the rest of the window. Capital is 100,000,
the risk target is 20%, and the multiplier is 5. No forecast and no costs.

The shipped sp500.csv is the micro series from 2019. This run uses
sp500_sample.csv, the sample series from 1982-09-14 to 2022-09-30. A requested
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
DATA_FILE = os.path.join(OUT_DIR, "sp500_sample.csv")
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
    ("1970-01-01", "2022-09-30", "1970_2022"),
    ("2000-01-01", "2021-12-31", "2000_2021"),
)
START_RULES = (
    (True, "one_month", "The instrument is added after one calendar month of prices."),
    (False, "from_first_price", "The instrument is added once the risk estimate exists."),
)
VOL_MODES = (
    (True, "vol54", "volatility class fixed at 5.4%"),
    (False, "vol_equal", "volatility class not fixed"),
)


def stats_row(series, at_frequency=performance_stats.NATURAL):
    # The quantile functions write NaN back into the series they are given.
    clean = series.copy()
    return {key: float(value) for key, value in calculate_stats(clean, at_frequency).items()}


def percentage_change_count(prices, as_of):
    changes = (prices.adjusted.diff() / prices.underlying.shift(1)).loc[:as_of].dropna()
    return int(changes.shape[0])


def first_risk_date(prices):
    # A standard deviation needs two percentage changes.
    changes = (prices.adjusted.diff() / prices.underlying.shift(1)).dropna()
    if changes.shape[0] < 2:
        raise ValueError("Not enough prices for a risk estimate")
    return changes.index[1]


def run_one(data, sample_start, sample_end, wait_one_month):
    prices = data.loc[data.index <= sample_end].copy()
    first_price = prices.index.min()
    add_on = pd.Timestamp(first_price) + pd.DateOffset(months=1)
    risk_ready = first_risk_date(prices)
    if wait_one_month:
        hold_candidates = prices.index[prices.index >= max(add_on, risk_ready)]
    else:
        hold_candidates = prices.index[prices.index >= risk_ready]
    hold_from = hold_candidates[0]

    # If the sample starts after trading is already allowed, the position
    # that earns the first sample return is set on the last prior price.
    prior = prices.index[prices.index < sample_start]
    if len(prior) and prior[-1] >= hold_from:
        estimate_on = prior[-1]
    else:
        estimate_on = hold_from

    in_sample = prices.loc[:estimate_on]
    risk = float(
        calculate_standard_deviation_for_risk_targeting(
            adjusted_price=in_sample.adjusted,
            current_price=in_sample.underlying,
        )
    )
    change_count = min(30, percentage_change_count(prices, estimate_on))

    fx_series = pd.Series(1.0, index=prices.index)
    position = calculate_position_series_given_fixed_risk(
        capital=CAPITAL,
        risk_target_tau=RISK_TARGET,
        current_price=prices.underlying,
        fx=fx_series,
        multiplier=MULTIPLIER,
        instrument_risk_ann_perc=risk,
    )
    position = position.copy()
    position.loc[position.index < hold_from] = float("nan")
    capital_required = pd.Series(CAPITAL, index=prices.index)
    perc_return = calculate_perc_returns(
        position_contracts_held=position,
        adjusted_price=prices.adjusted,
        fx_series=fx_series,
        capital_required=capital_required,
        multiplier=MULTIPLIER,
    )
    reported = perc_return[
        (perc_return.index >= sample_start) & (perc_return.index <= sample_end)
    ].dropna()
    return dict(
        prices=prices,
        reported=reported,
        risk=risk,
        change_count=change_count,
        estimate_on=estimate_on,
        hold_from=hold_from,
        add_on=add_on,
        final_position=float(position.dropna().iloc[-1]),
        final_price=float(prices.loc[:sample_end].underlying.iloc[-1]),
    )


def write_run(result, sample_start, sample_end, label, start_stem, start_text, fix_volatility, vol_stem, vol_text):
    reported = result["reported"]
    daily = stats_row(reported)
    monthly = stats_row(reported, MONTH)
    minimum_capital = float(
        calculate_minimum_capital(
            multiplier=MULTIPLIER,
            price=result["final_price"],
            fx=1.0,
            instrument_risk_ann_perc=result["risk"],
            risk_target=RISK_TARGET,
        )
    )
    stem = "full_%s_%s_%s" % (label, start_stem, vol_stem)
    reported.rename("perc_return").to_csv(os.path.join(OUT_DIR, stem + "_returns.csv"))
    summary = dict(
        strategy="Risk target, S&P 500 only",
        method=(
            "Risk target fixed risk, measured only from in-sample prices on the "
            "date the first held position is set. The risk is the standard "
            "deviation of the last 30 percentage changes, or of every available "
            "change if fewer than 30 exist. That risk is held for the rest of "
            "the window. %s One instrument, so the 5.4%% volatility-class "
            "weight is not used. No forecast and no costs."
            % start_text
        ),
        instrument="sp500",
        snp_only=True,
        fix_volatility_class=fix_volatility,
        volatility_weight_applied=False,
        volatility_weight_reason="one instrument and no volatility market",
        volatility_class=vol_text,
        wait_one_month=start_stem == "one_month",
        data_file="private/risk_target/sp500_sample.csv",
        requested_start=str(sample_start.date()),
        requested_end=str(sample_end.date()),
        data_start=str(result["prices"].index.min().date()),
        data_end=str(result["prices"].index.max().date()),
        risk_estimate_date=str(pd.Timestamp(result["estimate_on"]).date()),
        risk_change_count=result["change_count"],
        position_start=str(pd.Timestamp(result["hold_from"]).date()),
        return_start=str(reported.index.min().date()),
        return_end=str(reported.index.max().date()),
        return_rows=int(reported.shape[0]),
        parameters=dict(
            multiplier=MULTIPLIER,
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            fx=1.0,
            fixed_instrument_risk_ann_perc=result["risk"],
            risk_window_days=30,
            final_price=result["final_price"],
            final_position_contracts=result["final_position"],
            minimum_capital=minimum_capital,
        ),
        stats_natural=daily,
        stats_monthly=monthly,
    )
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        "Risk target, S&P 500 only, %s" % vol_text,
        "================================",
        "Requested window: %s through %s." % (sample_start.date(), sample_end.date()),
        "One instrument. The 5.4% volatility-class weight is not used.",
        start_text,
        "In-sample risk date: %s. Percentage changes used: %d of the last 30."
        % (pd.Timestamp(result["estimate_on"]).date(), result["change_count"]),
        "Fixed annual risk: %.6f." % result["risk"],
        "Position starts: %s. Reported returns: %d, %s -> %s."
        % (
            pd.Timestamp(result["hold_from"]).date(),
            reported.shape[0],
            reported.index.min().date(),
            reported.index.max().date(),
        ),
        "Capital %s, risk target %.0f%%, multiplier %.0f. No forecast and no costs."
        % (f"{CAPITAL:,.0f}", RISK_TARGET * 100, MULTIPLIER),
        "Final position contracts: %.4f. Minimum capital: %s."
        % (result["final_position"], f"{minimum_capital:,.2f}"),
        "",
        "Stats (natural / daily):",
    ]
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, daily[key]))
    lines.append("")
    lines.append("Stats (monthly):")
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, monthly[key]))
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

    for sample_start, sample_end, label in SAMPLES:
        sample_start = pd.Timestamp(sample_start)
        sample_end = pd.Timestamp(sample_end)
        for wait_one_month, start_stem, start_text in START_RULES:
            result = run_one(data, sample_start, sample_end, wait_one_month)
            for fix_volatility, vol_stem, vol_text in VOL_MODES:
                write_run(
                    result,
                    sample_start,
                    sample_end,
                    label,
                    start_stem,
                    start_text,
                    fix_volatility,
                    vol_stem,
                    vol_text,
                )


if __name__ == "__main__":
    main()
