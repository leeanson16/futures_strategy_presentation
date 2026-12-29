"""
Multiple moving averages in-sample risk-target search on the Appendix C jumbo portfolio.

For each expanding in-sample window, the Multiple moving averages book is scored at risk
targets of 10%, 15%, 20%, 25%, and 30%. Multiple moving averages keeps the EWMAC speeds
2, 4, 8, 16, 32, and 64 whose book turnover is inside the cost limit. Kept
forecasts are equally weighted, multiplied by the forecast diversification
multiplier for that count, and capped at +/-20. The position is that
forecast times the Portfolio risk position, divided by 10, then a 10% no-trade
buffer.

Two sample windows are used: 1970-01-01 through the latest price, and
2000-01-01 through the latest price. Jumbo prices start on 1975-04-01. The
first in-sample year starts only after at least one year of prices, and only
on a complete calendar year. Each in-sample window is a complete set of
calendar years, starting at one year and growing by one year. 2026 is
unfinished, so the last in-sample window ends in 2024, the year before the
last scored out-of-sample year.

Risk, FX, each speed, the cost screen, and rolls per year used on a date
come from data before that date. Grouped handcraft weights, the correlation
of Portfolio risk unit returns, and IDM are estimated from that same in-sample
window, at the risk target being scored. IDM is capped at 2.5. Capital is
50,000,000. Costs use the jumbo instrument config. The cash cost is measured
at the price and volatility known before the in-sample end, then scaled by
price volatility known before the trade. Rolls are excluded from profit.

Two volatility labels are scored. Fixed gives the volatility class 5.4% when
that class is active. Unfixed gives every active asset class, including
volatility, an equal share.

The best two risk targets in a window are the two with the highest
after-cost daily Sharpe on that in-sample window. A tie goes to the higher
annual mean.
"""

import importlib.util
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

ROOT = "/workspace"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))
sys.path.insert(0, HERE)

# portfolio_risk also has this module name. Load the Multiple moving averages runner by path.
_spec = importlib.util.spec_from_file_location(
    "multiple_moving_averages_jumbo_expanding",
    os.path.join(HERE, "run_jumbo_expanding_stitched_latest.py"),
)
strat9 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(strat9)
from book_stats import calculate_perc_returns
import run_jumbo_handcraft as base

RISK_TARGETS = (0.10, 0.15, 0.20, 0.25, 0.30)
OUT_DIR = HERE


@njit
def ffill(values):
    filled = values.copy()
    last = np.nan
    for i in range(filled.shape[0]):
        if np.isnan(filled[i]):
            filled[i] = last
        else:
            last = filled[i]
    return filled


@njit
def buffer_loop(optimal, upper, lower, start):
    n = optimal.shape[0]
    out = np.empty(n)
    for i in range(n):
        out[i] = np.nan
    current = optimal[start]
    out[start] = current
    for idx in range(start + 1, n):
        top = upper[idx]
        bot = lower[idx]
        if current > top:
            current = top
        elif current < bot:
            current = bot
        out[idx] = current
    return out


def apply_buffer(optimal, average):
    # Same 10% band and contract rounding as the Multiple moving averages jumbo runner.
    buffer = np.abs(average) * 0.10
    upper = np.round(ffill(optimal + buffer))
    lower = np.round(ffill(optimal - buffer))
    use_optimal = ffill(optimal)
    valid = ~np.isnan(optimal) & ~np.isnan(average)
    if not bool(valid.any()):
        return optimal.copy()
    start = int(np.flatnonzero(valid)[0])
    return buffer_loop(use_optimal, upper, lower, start)


def unit_position_at(item, risk_target):
    return item["unit_position"] * (risk_target / base.RISK_TARGET)


def unit_returns_at(prepared, risk_target):
    columns = {}
    for item in prepared:
        position = unit_position_at(item, risk_target)
        columns[item["stub"]] = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
    return pd.DataFrame(columns).sort_index()


def instrument_return(item, unit_position, scale, in_sample_end):
    frame = item["frame"].loc[:in_sample_end]
    average = unit_position.reindex(frame.index).to_numpy(dtype=float) * scale
    optimal = item["forecast"].reindex(frame.index).to_numpy(dtype=float) * average / 10.0
    position = pd.Series(apply_buffer(optimal, average), index=frame.index)
    position.loc[position.index < item["added_on"]] = np.nan
    reference_price = strat9.known_on_or_before(frame["underlying"], in_sample_end)
    reference_vol = strat9.known_on_or_before(
        item["prior_daily_price_vol"].reindex(frame.index), in_sample_end
    )
    if reference_price is None or reference_vol is None or reference_vol == 0:
        raise ValueError("No in-sample cost reference for %s" % item["stub"])
    cost_scalar = (
        item["per_block"]
        + item["percentage"] * reference_price * item["multiplier"]
        + item["per_trade"]
    )
    prior_vol = item["prior_daily_price_vol"].reindex(frame.index)
    cost_per_contract = cost_scalar * prior_vol / reference_vol
    trades = position.round().diff().abs()
    costs = trades * cost_per_contract
    fx = item["fx"].reindex(frame.index)
    precost = (
        (frame["adjusted"] - frame["adjusted"].shift(1))
        * position.shift(1)
        * item["multiplier"]
        * fx
    ) / base.CAPITAL
    return (precost * base.CAPITAL - costs * fx) / base.CAPITAL


def eligible_instruments(prepared, unit_returns, window):
    in_sample = unit_returns.loc[
        (unit_returns.index >= window["in_sample_start"])
        & (unit_returns.index <= window["in_sample_end"])
    ]
    eligible = []
    for item in prepared:
        if item["added_on"] > window["in_sample_end"]:
            continue
        observed = in_sample[item["stub"]].dropna()
        if observed.empty:
            continue
        oos_prices = item["frame"].loc[
            (item["frame"].index >= window["out_sample_start"])
            & (item["frame"].index <= window["out_sample_end"])
        ]
        if oos_prices.empty:
            continue
        eligible.append(item)
    if not eligible:
        raise ValueError(
            "No instrument is eligible for in-sample end %s" % window["in_sample_end"].date()
        )
    return eligible, in_sample


def portfolio_in_sample(eligible, unit_positions, weights, idm, window):
    columns = {}
    for item in eligible:
        scale = weights[item["stub"]] * idm
        columns[item["stub"]] = instrument_return(
            item,
            unit_positions[item["stub"]],
            scale,
            window["in_sample_end"],
        )
    reported = pd.DataFrame(columns).sort_index().sum(axis=1, min_count=1)
    reported = reported[
        (reported.index >= window["in_sample_start"])
        & (reported.index <= window["in_sample_end"])
    ].dropna()
    return reported


def windows_for(prices, sample_start, sample_end):
    prices = prices.loc[prices.index <= sample_end]
    in_sample_year, _warmup_end = strat9.first_in_sample_year(prices, sample_start, sample_end)
    first_year = in_sample_year
    last_year = strat9.last_complete_year(prices, sample_end)
    windows = []
    while in_sample_year + 1 <= last_year:
        windows.append(
            dict(
                first_year=first_year,
                in_sample_year=in_sample_year,
                in_sample_start=strat9.year_start(first_year),
                in_sample_end=strat9.year_end(in_sample_year),
                out_sample_start=strat9.year_start(in_sample_year + 1),
                out_sample_end=strat9.year_end(in_sample_year + 1),
            )
        )
        in_sample_year += 1
    return windows


def score_window(prepared, unit_returns_by_risk, window, fix_volatility):
    candidates = []
    instrument_count = None
    for risk_target in RISK_TARGETS:
        unit_returns = unit_returns_by_risk[risk_target]
        eligible, in_sample = eligible_instruments(prepared, unit_returns, window)
        instrument_count = len(eligible)
        weights, _shares, _groups, _vol_weight = strat9.weights_for(eligible, fix_volatility)
        idm, _raw, _variance = strat9.correlation_idm(in_sample, weights)
        unit_positions = {
            item["stub"]: unit_position_at(item, risk_target) for item in eligible
        }
        reported = portfolio_in_sample(eligible, unit_positions, weights, idm, window)
        daily = strat9.stats_row(reported)
        candidates.append(
            dict(
                risk_target=risk_target,
                sharpe_ratio=daily["sharpe_ratio"],
                ann_mean=daily["ann_mean"],
                ann_std=daily["ann_std"],
                max_drawdown=daily["max_drawdown"],
                rows=int(reported.shape[0]),
                instruments=instrument_count,
                idm=idm,
            )
        )
    ranked = sorted(
        candidates,
        key=lambda row: (row["sharpe_ratio"], row["ann_mean"]),
        reverse=True,
    )
    return ranked, instrument_count


def write_book(
    prepared,
    unit_returns_by_risk,
    prices,
    sample_start,
    sample_end,
    label,
    fix_volatility,
    vol_stem,
    vol_text,
):
    windows = windows_for(prices, sample_start, sample_end)
    best_rows = []
    all_rows = []
    for window in windows:
        ranked, instrument_count = score_window(
            prepared, unit_returns_by_risk, window, fix_volatility
        )
        for rank, candidate in enumerate(ranked, start=1):
            row = dict(
                in_sample_start=str(window["in_sample_start"].date()),
                in_sample_end=str(window["in_sample_end"].date()),
                in_sample_years=window["in_sample_year"] - window["first_year"] + 1,
                instruments=instrument_count,
                rank=rank,
                risk_target=candidate["risk_target"],
                sharpe_ratio=candidate["sharpe_ratio"],
                ann_mean=candidate["ann_mean"],
                ann_std=candidate["ann_std"],
                max_drawdown=candidate["max_drawdown"],
                rows=candidate["rows"],
                idm=candidate["idm"],
            )
            all_rows.append(row)
            if rank <= 2:
                best_rows.append(row)
        print(
            "%s %s IS %s to %s best %.0f%% Sharpe %.4f; second %.0f%% Sharpe %.4f"
            % (
                label,
                vol_stem,
                window["in_sample_start"].date(),
                window["in_sample_end"].date(),
                ranked[0]["risk_target"] * 100,
                ranked[0]["sharpe_ratio"],
                ranked[1]["risk_target"] * 100,
                ranked[1]["sharpe_ratio"],
            ),
            flush=True,
        )
    stem = "jumbo_in_sample_risk_targets_%s_%s" % (label, vol_stem)
    pd.DataFrame(best_rows).to_csv(os.path.join(OUT_DIR, stem + "_best.csv"), index=False)
    pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, stem + "_all.csv"), index=False)
    lines = [
        "Multiple moving averages jumbo, best two risk targets in each in-sample window",
        "Volatility: %s" % vol_text,
        "Sample: %s through latest, %s" % (sample_start.date(), sample_end.date()),
        "Risk targets: 10%, 15%, 20%, 25%, 30%.",
        "Ranked by after-cost daily Sharpe on the in-sample window.",
        "",
    ]
    current = None
    for row in best_rows:
        key = (row["in_sample_start"], row["in_sample_end"])
        if key != current:
            current = key
            lines.append(
                "In sample %s to %s (%d year%s), instruments %d"
                % (
                    row["in_sample_start"],
                    row["in_sample_end"],
                    row["in_sample_years"],
                    "" if row["in_sample_years"] == 1 else "s",
                    row["instruments"],
                )
            )
        lines.append(
            "  %d. risk target %.0f%%, Sharpe %.6f, ann mean %.6f, ann std %.6f"
            % (
                row["rank"],
                row["risk_target"] * 100,
                row["sharpe_ratio"],
                row["ann_mean"],
                row["ann_std"],
            )
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, stem + "_best.txt"), "w") as handle:
        handle.write(text)
    print(text, flush=True)
    return best_rows


def main():
    instruments, skipped = strat9.load_book()
    if skipped:
        raise RuntimeError("Jumbo book skipped %d instruments" % len(skipped))
    fx_cache = {}
    prepared = []
    for item in instruments:
        ready = strat9.prepare_instrument(item, fx_cache)
        if ready["unit_position"].dropna().empty or ready["forecast"].dropna().empty:
            raise RuntimeError("No Multiple moving averages position or forecast for %s" % item["stub"])
        prepared.append(ready)
    print("Prepared %d instruments" % len(prepared), flush=True)
    unit_returns_by_risk = {}
    for risk_target in RISK_TARGETS:
        unit_returns_by_risk[risk_target] = unit_returns_at(prepared, risk_target)
        print("Unit returns at %.0f%%" % (risk_target * 100), flush=True)
    price_index = prepared[0]["frame"].index
    for item in prepared[1:]:
        price_index = price_index.union(item["frame"].index)
    prices = pd.DataFrame(index=price_index.sort_values())
    sample_end = prices.index.max()
    for sample_start, label in strat9.SAMPLES:
        sample_start = pd.Timestamp(sample_start)
        for fix_volatility, vol_stem, vol_text in strat9.VOL_MODES:
            write_book(
                prepared,
                unit_returns_by_risk,
                prices,
                sample_start,
                sample_end,
                label,
                fix_volatility,
                vol_stem,
                vol_text,
            )


if __name__ == "__main__":
    main()
