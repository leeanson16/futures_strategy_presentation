"""
Risk target in-sample vol-target search on the merged S&P 500.

For each expanding in-sample window, the Risk target book is scored at vol
targets of 10%, 15%, 20%, 25%, and 30%. Risk target holds the S&P 500 only.
Risk target risk on a trading date is the standard deviation of the last 30
percentage changes before that date. Capital is 100,000 and the multiplier
is 5. The position is not rounded. There is no forecast and no cost.

Two sample windows are used: 1970-01-01 through the latest price, and
2000-01-01 through the latest price. The first in-sample year starts only
after at least one year of prices, and only on a complete calendar year.
Each in-sample window is a complete set of calendar years, starting at one
year and growing by one year. 2026 is unfinished, so the last in-sample
window ends in 2024, the year before the last scored out-of-sample year.

The best vol target in a window is the one with the highest daily Sharpe
on that in-sample window. Sharpe differences smaller than 1e-10 are treated
as a tie, because the unrounded position scales with the vol target and the
Sharpe does not change. A remaining tie goes to the higher annual mean.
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

import run_expanding_stitched_latest as strat2
from performance_stats import calculate_perc_returns
from risk_target import calculate_position_series_given_fixed_risk

VOL_TARGETS = (0.10, 0.15, 0.20, 0.25, 0.30)
SHARPE_TIE = 1e-10
OUT_DIR = HERE


def windows_for(prices, sample_start, sample_end):
    in_sample_year, warmup_end = strat2.first_in_sample_year(prices, sample_start, sample_end)
    first_year = in_sample_year
    last_year = strat2.last_complete_year(prices, sample_end)
    windows = []
    while in_sample_year + 1 <= last_year:
        windows.append(
            dict(
                first_year=first_year,
                in_sample_year=in_sample_year,
                in_sample_start=strat2.year_start(first_year),
                in_sample_end=strat2.year_end(in_sample_year),
                warmup_end=warmup_end,
            )
        )
        in_sample_year += 1
    return windows


def returns_at(prices, vol_target, through):
    path = prices.loc[:through]
    risk = strat2.risk_before_trading_date(path.adjusted, path.underlying)
    fx_series = pd.Series(1.0, index=path.index)
    position = calculate_position_series_given_fixed_risk(
        capital=strat2.CAPITAL,
        risk_target_tau=vol_target,
        current_price=path.underlying,
        fx=fx_series,
        multiplier=strat2.MULTIPLIER,
        instrument_risk_ann_perc=risk,
    )
    capital_required = pd.Series(strat2.CAPITAL, index=path.index)
    return calculate_perc_returns(
        position_contracts_held=position,
        adjusted_price=path.adjusted,
        fx_series=fx_series,
        capital_required=capital_required,
        multiplier=strat2.MULTIPLIER,
    )


def score_window(prices, window):
    candidates = []
    for vol_target in VOL_TARGETS:
        perc_return = returns_at(prices, vol_target, window["in_sample_end"])
        reported = perc_return[
            (perc_return.index >= window["in_sample_start"])
            & (perc_return.index <= window["in_sample_end"])
        ].dropna()
        daily = strat2.stats_row(reported)
        candidates.append(
            dict(
                vol_target=vol_target,
                sharpe_ratio=daily["sharpe_ratio"],
                ann_mean=daily["ann_mean"],
                ann_std=daily["ann_std"],
                max_drawdown=daily["max_drawdown"],
                rows=int(reported.shape[0]),
            )
        )
    best_sharpe = max(row["sharpe_ratio"] for row in candidates)
    tied = [
        row for row in candidates if best_sharpe - row["sharpe_ratio"] <= SHARPE_TIE
    ]
    tied = sorted(tied, key=lambda row: row["ann_mean"], reverse=True)
    rest = [row for row in candidates if row not in tied]
    rest = sorted(rest, key=lambda row: (row["sharpe_ratio"], row["ann_mean"]), reverse=True)
    return tied + rest, len(tied) == len(candidates)


def write_book(prices, sample_start, sample_end, label):
    windows = windows_for(prices, sample_start, sample_end)
    best_rows = []
    all_rows = []
    for window in windows:
        ranked, all_tied = score_window(prices, window)
        years = window["in_sample_year"] - window["first_year"] + 1
        for rank, candidate in enumerate(ranked, start=1):
            row = dict(
                in_sample_start=str(window["in_sample_start"].date()),
                in_sample_end=str(window["in_sample_end"].date()),
                in_sample_years=years,
                rank=rank,
                vol_target=candidate["vol_target"],
                sharpe_ratio=candidate["sharpe_ratio"],
                ann_mean=candidate["ann_mean"],
                ann_std=candidate["ann_std"],
                max_drawdown=candidate["max_drawdown"],
                rows=candidate["rows"],
                all_targets_tied=all_tied,
            )
            all_rows.append(row)
        best_rows.append(
            dict(
                in_sample_start=str(window["in_sample_start"].date()),
                in_sample_end=str(window["in_sample_end"].date()),
                in_sample_years=years,
                vol_target=None if all_tied else ranked[0]["vol_target"],
                sharpe_ratio=ranked[0]["sharpe_ratio"],
                ann_mean=None if all_tied else ranked[0]["ann_mean"],
                ann_std=None if all_tied else ranked[0]["ann_std"],
                max_drawdown=None if all_tied else ranked[0]["max_drawdown"],
                rows=ranked[0]["rows"],
                all_targets_tied=all_tied,
            )
        )
        if all_tied:
            print(
                "%s IS %s to %s all targets tied Sharpe %.6f"
                % (
                    label,
                    window["in_sample_start"].date(),
                    window["in_sample_end"].date(),
                    ranked[0]["sharpe_ratio"],
                ),
                flush=True,
            )
        else:
            print(
                "%s IS %s to %s best %.0f%% Sharpe %.6f"
                % (
                    label,
                    window["in_sample_start"].date(),
                    window["in_sample_end"].date(),
                    ranked[0]["vol_target"] * 100,
                    ranked[0]["sharpe_ratio"],
                ),
                flush=True,
            )

    stem = "in_sample_vol_targets_%s" % label
    pd.DataFrame(best_rows).to_csv(os.path.join(OUT_DIR, stem + "_best.csv"), index=False)
    pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, stem + "_all.csv"), index=False)

    sharpe_span = max(row["sharpe_ratio"] for row in all_rows) - min(
        row["sharpe_ratio"] for row in all_rows
    )
    summary = dict(
        strategy="Risk target, S&P 500, best in-sample vol target on each expanding window",
        data_file="private/merged_prices/merged/sp500.csv",
        requested_start=str(sample_start.date()),
        requested_end="latest",
        latest_price=str(sample_end.date()),
        data_start=str(prices.index.min().date()),
        data_end=str(prices.index.max().date()),
        vol_targets=list(VOL_TARGETS),
        capital=strat2.CAPITAL,
        multiplier=strat2.MULTIPLIER,
        risk_window=strat2.RISK_WINDOW,
        position_rounded=False,
        costs=False,
        window_count=len(windows),
        first_in_sample_year=windows[0]["first_year"],
        last_in_sample_end=str(windows[-1]["in_sample_end"].date()),
        sharpe_span_across_all_scores=sharpe_span,
        best=best_rows,
    )
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        "Risk target, best vol target in each in-sample window",
        "Sample: %s through latest, %s" % (sample_start.date(), sample_end.date()),
        "Merged S&P 500. Data %s -> %s." % (prices.index.min().date(), prices.index.max().date()),
        "Vol targets: 10%, 15%, 20%, 25%, 30%.",
        "Ranked by daily Sharpe on the in-sample window. Sharpe differences below 1e-10 are a tie.",
        "Risk on a trading date uses the last 30 percentage changes before that date.",
        "Capital 100,000, multiplier 5. The position is not rounded. No forecast and no costs.",
        "",
    ]
    for row in best_rows:
        if row["all_targets_tied"]:
            lines.append(
                "In sample %s to %s (%d year%s): every vol target has Sharpe %.6f"
                % (
                    row["in_sample_start"],
                    row["in_sample_end"],
                    row["in_sample_years"],
                    "" if row["in_sample_years"] == 1 else "s",
                    row["sharpe_ratio"],
                )
            )
        else:
            lines.append(
                "In sample %s to %s (%d year%s): best vol target %.0f%%, Sharpe %.6f, ann mean %.6f, ann std %.6f"
                % (
                    row["in_sample_start"],
                    row["in_sample_end"],
                    row["in_sample_years"],
                    "" if row["in_sample_years"] == 1 else "s",
                    row["vol_target"] * 100,
                    row["sharpe_ratio"],
                    row["ann_mean"],
                    row["ann_std"],
                )
            )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, stem + "_best.txt"), "w") as handle:
        handle.write(text)
    print(text, flush=True)
    return summary


def main():
    data = pd.read_csv(strat2.DATA_FILE)
    data.index = pd.to_datetime(data["index"], format="mixed")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]
    data = data.dropna(subset=["adjusted", "underlying"])
    sample_end = data.index.max()
    for sample_start, label in strat2.SAMPLES:
        write_book(data, pd.Timestamp(sample_start), sample_end, label)


if __name__ == "__main__":
    main()
