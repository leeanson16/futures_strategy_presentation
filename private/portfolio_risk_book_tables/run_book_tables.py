"""
Portfolio risk, the two instrument sets in the chapter, through 2021-12-31.

Portfolio risk holds each instrument long. The number of contracts is capital
times the instrument diversification multiplier times the instrument weight
times the 20% risk target, divided by the multiplier, price, FX rate, and
percentage volatility.

The chapter's worked portfolio is half S&P 500 and half US 10-year, with an
instrument diversification multiplier of 1.5 and capital of $1,000,000. That
is the portfolio in the portfolio risk spreadsheet. The chapter then gives an
all-weather mix: 25% S&P 500, 12.5% US 10-year, 12.5% US 5-year, 12.5% WTI
crude mini, 12.5% corn, and 25% gold. Its multiplier is 1 divided by the
standard deviation of the weighted correlation matrix, capped at 2.5.

The printed statistics are the ones in the book's performance tables: annual
mean, annual standard deviation, Sharpe ratio, skew, and the lower and upper
tail ratios. Costs are not charged. Portfolio risk comes before the cost chapter.
Returns end on 2021-12-31.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.use = lambda *args, **kwargs: None
import pandas as pd

sys.path.insert(0, "/workspace")

from book_stats import (
    calculate_quant_ratio_lower,
    calculate_quant_ratio_upper,
    calculate_stats,
)
from portfolio_risk import (
    aggregate_returns,
    calculate_perc_returns_for_dict,
    calculate_position_series_given_variable_risk_for_dict,
    calculate_variable_standard_deviation_for_risk_targeting_from_dict,
)
from static_instrument_selection import div_multiplier_from_np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = "/workspace"
CAPITAL = 1_000_000
RISK_TARGET = 0.2
IDM_CAP = 2.5
SAMPLE_END = pd.Timestamp("2021-12-31")
SAMPLE_START = pd.Timestamp("2000-01-01")

# The portfolio risk spreadsheet: equal risk on the S&P 500 and the US 10-year.
PAIR = dict(
    name="sp500_us10",
    idm=1.5,
    instruments=dict(
        sp500=dict(file="sp500.csv", multiplier=5.0, weight=0.5),
        us10=dict(file="us10.csv", multiplier=1000.0, weight=0.5),
    ),
)
# The chapter's all-weather mix. The IDM is estimated from the returns.
ALL_WEATHER = dict(
    name="all_weather",
    idm=None,
    instruments=dict(
        sp500=dict(file="sp500.csv", multiplier=5.0, weight=0.25),
        us10=dict(file="us10.csv", multiplier=1000.0, weight=0.125),
        us5=dict(file="us5.csv", multiplier=1000.0, weight=0.125),
        crude_w_mini=dict(
            file="private/jumbo_data/prices/crude_w_mini.csv", multiplier=500.0, weight=0.125
        ),
        corn=dict(file="private/jumbo_data/prices/corn.csv", multiplier=50.0, weight=0.125),
        gold_micro=dict(
            file="private/jumbo_data/prices/gold_micro.csv", multiplier=10.0, weight=0.25
        ),
    ),
)


def read_prices(path):
    frame = pd.read_csv(os.path.join(ROOT, path))
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.loc[:SAMPLE_END]
    return frame


def book_metrics(perc):
    stats = calculate_stats(perc.dropna())
    # calculate_stats assigns the upper-tail function to both tail fields.
    stats["quant_ratio_lower"] = float(calculate_quant_ratio_lower(perc.dropna().copy()))
    stats["quant_ratio_upper"] = float(calculate_quant_ratio_upper(perc.dropna().copy()))
    return {key: float(value) for key, value in stats.items()}


def window_frame(perc, start):
    return perc[(perc.index >= start) & (perc.index <= SAMPLE_END)]


def run_book(spec):
    adjusted = {}
    current = {}
    multipliers = {}
    weights = {}
    fx = {}
    for code, meta in spec["instruments"].items():
        prices = read_prices(meta["file"])
        adjusted[code] = prices["adjusted"].astype(float)
        current[code] = prices["underlying"].astype(float)
        multipliers[code] = meta["multiplier"]
        weights[code] = meta["weight"]
        fx[code] = pd.Series(1.0, index=adjusted[code].index)
    risk = calculate_variable_standard_deviation_for_risk_targeting_from_dict(
        adjusted_prices=adjusted, current_prices=current
    )
    unit_positions = calculate_position_series_given_variable_risk_for_dict(
        capital=CAPITAL,
        risk_target_tau=RISK_TARGET,
        idm=1.0,
        weights=weights,
        std_dev_dict=risk,
        fx_series_dict=fx,
        multipliers=multipliers,
    )
    unit_returns = calculate_perc_returns_for_dict(
        position_contracts_dict=unit_positions,
        fx_series=fx,
        multipliers=multipliers,
        capital=CAPITAL,
        adjusted_prices=adjusted,
    )
    aligned = pd.DataFrame(unit_returns).dropna(how="any")
    if spec["idm"] is None:
        corr = aligned.corr().values
        weight_vector = pd.Series(weights).reindex(aligned.columns).values
        idm = min(IDM_CAP, float(div_multiplier_from_np(weight_vector, corr)))
    else:
        idm = spec["idm"]
    scaled = {code: series * idm for code, series in unit_returns.items()}
    aggregate = aggregate_returns(scaled)
    blocks = {}
    for label, start in (("through_2021", aligned.index.min()), ("from_2000", SAMPLE_START)):
        instrument_rows = {}
        for code, series in scaled.items():
            sample = window_frame(series, start).dropna()
            instrument_rows[code] = dict(
                weight=weights[code],
                rows=int(sample.shape[0]),
                start=str(sample.index.min().date()),
                end=str(sample.index.max().date()),
                **book_metrics(sample),
            )
        total = window_frame(aggregate, start).dropna()
        blocks[label] = dict(
            aggregate=dict(
                rows=int(total.shape[0]),
                start=str(total.index.min().date()),
                end=str(total.index.max().date()),
                **book_metrics(total),
            ),
            instruments=instrument_rows,
        )
    return dict(
        name=spec["name"],
        idm=idm,
        capital=CAPITAL,
        risk_target=RISK_TARGET,
        windows=blocks,
    ), scaled, aggregate


def metric_line(stats):
    return (
        "mean=%.4f std=%.4f sharpe=%.4f skew=%.4f lower_tail=%.4f upper_tail=%.4f "
        "avg_dd=%.4f max_dd=%.4f"
        % (
            stats["ann_mean"],
            stats["ann_std"],
            stats["sharpe_ratio"],
            stats["skew"],
            stats["quant_ratio_lower"],
            stats["quant_ratio_upper"],
            stats["avg_drawdown"],
            stats["max_drawdown"],
        )
    )


def main():
    results = []
    lines = [
        "Portfolio risk, book instrument sets",
        "================================",
        "Long only. Position = capital x IDM x weight x 20% / (multiplier x price x FX x percentage volatility).",
        "Capital $1,000,000. No costs. Returns cut at 2021-12-31.",
        "Table columns: annual mean, annual standard deviation, Sharpe, skew, lower tail, upper tail.",
        "Average and maximum drawdown are included with those columns.",
    ]
    return_columns = {}
    stat_rows = []
    for spec in (PAIR, ALL_WEATHER):
        result, scaled, aggregate = run_book(spec)
        results.append(result)
        lines.append("")
        lines.append(result["name"] + "  IDM=%.4f" % result["idm"])
        for window_name, block in result["windows"].items():
            lines.append("  " + window_name)
            total = block["aggregate"]
            lines.append(
                "    portfolio  "
                + metric_line(total)
                + "  rows=%d %s -> %s" % (total["rows"], total["start"], total["end"])
            )
            for code, row in block["instruments"].items():
                lines.append(
                    "    %-14s weight=%.3f  %s" % (code, row["weight"], metric_line(row))
                )
                if window_name == "from_2000":
                    stat_rows.append(
                        dict(
                            book=result["name"],
                            instrument=code,
                            weight=row["weight"],
                            idm=result["idm"],
                            rows=row["rows"],
                            start=row["start"],
                            end=row["end"],
                            ann_mean=row["ann_mean"],
                            ann_std=row["ann_std"],
                            sharpe_ratio=row["sharpe_ratio"],
                            skew=row["skew"],
                            quant_ratio_lower=row["quant_ratio_lower"],
                            quant_ratio_upper=row["quant_ratio_upper"],
                            avg_drawdown=row["avg_drawdown"],
                            max_drawdown=row["max_drawdown"],
                        )
                    )
            if window_name == "from_2000":
                stat_rows.append(
                    dict(
                        book=result["name"],
                        instrument="portfolio",
                        weight=1.0,
                        idm=result["idm"],
                        rows=total["rows"],
                        start=total["start"],
                        end=total["end"],
                        ann_mean=total["ann_mean"],
                        ann_std=total["ann_std"],
                        sharpe_ratio=total["sharpe_ratio"],
                        skew=total["skew"],
                        quant_ratio_lower=total["quant_ratio_lower"],
                        quant_ratio_upper=total["quant_ratio_upper"],
                        avg_drawdown=total["avg_drawdown"],
                        max_drawdown=total["max_drawdown"],
                    )
                )
                sample = window_frame(aggregate, SAMPLE_START).dropna()
                return_columns[result["name"]] = sample
                for code, series in scaled.items():
                    return_columns["%s_%s" % (result["name"], code)] = window_frame(
                        series, SAMPLE_START
                    ).reindex(sample.index)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "book_summary.json"), "w") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")
    pd.DataFrame(stat_rows).to_csv(os.path.join(OUT_DIR, "book_metrics.csv"), index=False)
    pd.DataFrame(return_columns).to_csv(os.path.join(OUT_DIR, "book_returns.csv"))
    with open(os.path.join(OUT_DIR, "book_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
