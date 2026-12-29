"""
Dynamic optimisation on the jumbo book.

The unrounded book is an equal mix of EWMAC 16, 32, and 64, with the
three-rule forecast multiplier, capped at +/-20, times the variable-risk
position divided by 10. Each day a greedy search adds one contract at a
time, in the sign of that unrounded position, to minimise tracking error
plus 50 times the cost of the trade. If the tracking error of the position
already held is inside 1%, the trade is scaled back. The search is the same
one as the single-window runner.

The book uses the grouped asset classes. One set of results fixes the volatility
class at 5.4%. The other gives every asset class the same share. The
multiplier is capped at 2.5. Capital is $50,000,000.

Each weighting is saved with and without the one-month wait, for 1970
through 2022-09-30 and for 2000-2021. With the wait on, an instrument is
not a target until one calendar month after its first price.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from numba import njit

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))
sys.path.insert(0, os.path.join(ROOT, "private/portfolio_risk"))
sys.path.insert(0, os.path.join(ROOT, "private/dynamic_optimisation"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from variable_risk import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
)
from static_instrument_selection import div_multiplier_from_np
from trading_costs import calculate_perc_returns_with_costs
from combined import calculate_combined_forecast
from correlation_estimate import get_weekly_df_of_percentage_returns
import run_jumbo_grouped as grouped_runner
import run_jumbo_handcraft as base
import window_loop

RULES = [
    dict(function="ewmac", fast_span=16),
    dict(function="ewmac", fast_span=32),
    dict(function="ewmac", fast_span=64),
]
SHADOW_COST = 50.0
TRACKING_ERROR_BUFFER = 0.01
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
METHOD = (
    "Unrounded book is EWMAC 16, 32, and 64, equal weight, FDM 1.03, cap +/-20. "
    "Dynamic optimisation adds one contract at a time to minimise tracking error plus 50 times trade cost, "
    "then a 1%% tracking-error buffer. Costs included, rolls excluded. Ran %d instruments."
)


@njit
def greedy_weights(optimal, previous, per_contract, cost, covariance):
    # Same one-contract search as the single-window runner.
    n = optimal.shape[0]
    direction = np.sign(optimal)
    delta = direction * per_contract
    active = np.empty(n, dtype=np.bool_)
    for i in range(n):
        active[i] = (
            np.isfinite(delta[i])
            and delta[i] != 0.0
            and np.isfinite(optimal[i])
            and np.isfinite(cost[i])
        )
    weights = np.zeros(n)
    any_active = False
    for i in range(n):
        if active[i]:
            any_active = True
            break
    if not any_active:
        return weights
    for i in range(n):
        for j in range(n):
            value = covariance[i, j]
            if not np.isfinite(value):
                covariance[i, j] = 0.0
    for i in range(n):
        if not active[i]:
            optimal[i] = 0.0
        if not np.isfinite(previous[i]):
            previous[i] = 0.0
        if not np.isfinite(cost[i]):
            cost[i] = 0.0
    gap = weights - optimal
    covariance_gap = covariance @ gap
    quad = 0.0
    for i in range(n):
        quad += gap[i] * covariance_gap[i]
    trades = weights - previous
    cost_total = 0.0
    for i in range(n):
        cost_total += abs(trades[i]) * cost[i]
    best = np.sqrt(max(quad, 0.0)) + SHADOW_COST * cost_total
    diagonal = np.empty(n)
    for i in range(n):
        diagonal[i] = covariance[i, i]
    max_steps = 1
    for i in range(n):
        if active[i] and per_contract[i] != 0.0:
            max_steps += int(np.ceil(abs(optimal[i] / per_contract[i])))
    objective = np.empty(n)
    new_quad = np.empty(n)
    new_cost = np.empty(n)
    for _ in range(max_steps):
        for i in range(n):
            new_quad[i] = (
                quad
                + 2.0 * delta[i] * covariance_gap[i]
                + delta[i] * delta[i] * diagonal[i]
            )
            if new_quad[i] < 0.0:
                te = 0.0
            else:
                te = np.sqrt(new_quad[i])
            step_cost = cost_total - abs(trades[i]) * cost[i] + abs(trades[i] + delta[i]) * cost[i]
            new_cost[i] = step_cost
            if active[i]:
                objective[i] = te + SHADOW_COST * step_cost
            else:
                objective[i] = np.inf
        chosen = 0
        for i in range(1, n):
            if objective[i] < objective[chosen]:
                chosen = i
        if not np.isfinite(objective[chosen]) or objective[chosen] >= best - 1e-15:
            break
        step = delta[chosen]
        weights[chosen] += step
        gap[chosen] += step
        for i in range(n):
            covariance_gap[i] += step * covariance[i, chosen]
        quad = new_quad[chosen]
        trades[chosen] += step
        cost_total = new_cost[chosen]
        best = objective[chosen]
    return weights


def check_greedy_matches():
    rng = np.random.default_rng(25)
    for _ in range(12):
        n = int(rng.integers(2, 8))
        raw = rng.normal(size=(n, n))
        covariance = raw @ raw.T / n
        optimal = rng.normal(scale=0.01, size=n)
        previous = rng.normal(scale=0.005, size=n)
        per_contract = np.abs(rng.normal(scale=0.002, size=n)) + 1e-4
        cost = np.abs(rng.normal(scale=0.01, size=n))
        got = greedy_weights(
            optimal.copy(),
            previous.copy(),
            per_contract.copy(),
            cost.copy(),
            covariance.copy(),
        )
        expect = grouped_runner.greedy_weights(
            optimal.copy(), previous.copy(), per_contract.copy(), cost.copy(), covariance.copy()
        )
        if not np.allclose(got, expect, rtol=1e-8, atol=1e-10):
            raise RuntimeError("dynamic optimisation search does not match the single-window runner")


def shrunk_correlation(raw):
    values = np.array(raw, dtype=float, copy=True)
    shrunk = 0.5 * values
    np.fill_diagonal(shrunk, 1.0)
    return shrunk


def weekly_correlations(prepared):
    ordered = [item["stub"] for item in prepared]
    weekly = get_weekly_df_of_percentage_returns(
        adjusted_prices_dict={item["stub"]: item["frame"]["adjusted"] for item in prepared},
        current_prices_dict={item["stub"]: item["frame"]["underlying"] for item in prepared},
    )
    weekly = weekly.reindex(columns=ordered)
    exponential = weekly.ewm(span=25, min_periods=3, ignore_na=True).corr(pairwise=True)
    week_dates = []
    week_corr = []
    for stamp, block in exponential.groupby(level=0):
        matrix = block.droplevel(0).reindex(index=ordered, columns=ordered)
        week_dates.append(pd.Timestamp(stamp))
        week_corr.append(shrunk_correlation(matrix.to_numpy()))
    return ordered, pd.DatetimeIndex(week_dates), np.stack(week_corr)


def optimise_window(by_stub, names, weights, idm, start, end, wait, ordered_all, week_dates, week_corr):
    items = [by_stub[name] for name in names]
    columns = [ordered_all.index(name) for name in names]
    unrounded = []
    for item in items:
        average = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL * idm * weights[item["stub"]],
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        optimal = item["forecast"].reindex(average.index).ffill() * average / 10
        optimal = optimal[(optimal.index >= start) & (optimal.index <= end)]
        if wait:
            optimal = window_loop.held_position(optimal, item["frame"]["adjusted"], True)
        unrounded.append(optimal)
    calendar = pd.DatetimeIndex([])
    for optimal in unrounded:
        calendar = calendar.union(optimal.index)
    calendar = calendar.sort_values()
    count = len(names)
    dates = len(calendar)
    optimal_contracts = np.full((dates, count), np.nan)
    prices = np.full((dates, count), np.nan)
    fx_rates = np.full((dates, count), np.nan)
    annual_vol = np.full((dates, count), np.nan)
    cost_base = np.full((dates, count), np.nan)
    multipliers = np.array([item["multiplier"] for item in items], dtype=float)
    for column, item in enumerate(items):
        optimal_contracts[:, column] = unrounded[column].reindex(calendar).to_numpy()
        prices[:, column] = item["frame"]["underlying"].reindex(calendar).to_numpy()
        fx_rates[:, column] = item["fx"].reindex(calendar, method="ffill").to_numpy()
        annual_vol[:, column] = pd.Series(item["risk"]).reindex(calendar, method="ffill").to_numpy()
        local_cost = window_loop._deflated_costs(item["risk"], item["cost"])
        cost_base[:, column] = (
            local_cost.reindex(calendar, method="ffill") * item["fx"].reindex(calendar, method="ffill")
        ).to_numpy()
    positions = np.zeros((dates, count))
    held = np.zeros(count)
    for row, stamp in enumerate(calendar):
        week_index = int(week_dates.searchsorted(stamp, side="left")) - 1
        if week_index < 0:
            positions[row] = held
            continue
        vol = annual_vol[row]
        correlation = week_corr[week_index][np.ix_(columns, columns)]
        per_contract = prices[row] * multipliers * fx_rates[row] / base.CAPITAL
        usable = (
            np.isfinite(optimal_contracts[row])
            & np.isfinite(per_contract)
            & (per_contract > 0)
            & np.isfinite(vol)
            & (vol > 0)
            & np.isfinite(cost_base[row])
        )
        if np.any(usable):
            index = np.flatnonzero(usable)
            block = correlation[np.ix_(index, index)]
            complete = np.isfinite(block).all(axis=1)
            usable[index[~complete]] = False
        if not np.any(usable):
            held = np.zeros(count)
            positions[row] = held
            continue
        index = np.flatnonzero(usable)
        covariance = correlation * vol[:, None] * vol[None, :]
        block = np.ascontiguousarray(covariance[np.ix_(index, index)], dtype=np.float64)
        chosen = greedy_weights(
            np.ascontiguousarray(optimal_contracts[row, index] * per_contract[index], dtype=np.float64),
            np.ascontiguousarray(held[index] * per_contract[index], dtype=np.float64),
            np.ascontiguousarray(per_contract[index], dtype=np.float64),
            np.ascontiguousarray((cost_base[row, index] / base.CAPITAL) / per_contract[index], dtype=np.float64),
            block.copy(),
        )
        buffered = grouped_runner.buffer_weights(
            chosen,
            held[index] * per_contract[index],
            per_contract[index],
            block,
        )
        contracts = np.zeros(count)
        contracts[index] = buffered / per_contract[index]
        contracts = np.where(np.isfinite(contracts), np.round(contracts), 0.0)
        held = contracts
        positions[row] = held
        if row % 1000 == 0:
            print("optimised %d of %d days" % (row, dates), flush=True)
    return pd.DataFrame(positions, index=calendar, columns=names)


def save_configured_book(by_stub, names, position_frame, corr, start, end, label, wait, fix_volatility):
    weights, vol_weight, class_shares = window_loop.grouped_weights(
        [by_stub[name] for name in names], fix_volatility
    )
    costs = {}
    plain = {}
    for name in names:
        item = by_stub[name]
        position = position_frame[name]
        costs[name] = calculate_perc_returns_with_costs(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            fx_series=item["fx"],
            stdev_series=item["risk"],
            multiplier=item["multiplier"],
            capital_required=base.CAPITAL,
            cost_per_contract=item["cost"],
        )
        plain[name] = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
    aggregate = window_loop.window_of(
        pd.DataFrame(costs).sort_index().sum(axis=1, min_count=1), start, end
    ).dropna()
    precost = window_loop.window_of(
        pd.DataFrame(plain).sort_index().sum(axis=1, min_count=1), start, end
    ).dropna()
    daily, monthly = window_loop.stats_rows(aggregate)
    pre_daily, _pre_monthly = window_loop.stats_rows(precost)
    vector = np.array([weights[name] for name in names], dtype=float)
    raw_idm = float(div_multiplier_from_np(vector, corr.loc[names, names].values))
    idm = min(raw_idm, base.IDM_CAP)
    rule = "after one calendar month" if wait else "when the volatility estimate exists"
    title = "Dynamic optimisation, jumbo portfolio, grouped handcraft"
    class_line = "Asset classes: %s." % ", ".join(
        "%s %.1f%%" % (group, 100 * share) for group, share in sorted(class_shares.items())
    )
    summary = dict(
        book="jumbo",
        fix_volatility_weight=fix_volatility,
        volatility_class_weight=vol_weight,
        asset_class_weights=class_shares,
        wait_one_month=wait,
        instruments=len(names),
        idm_raw=raw_idm,
        idm_used=idm,
        sample_start=str(start.date()),
        sample_end=str(end.date()),
        return_start=str(aggregate.index.min().date()),
        return_end=str(aggregate.index.max().date()),
        return_rows=int(aggregate.shape[0]),
        stats_daily_with_costs=daily,
        stats_monthly_with_costs=monthly,
        stats_daily_precost=pre_daily,
    )
    lines = [
        title,
        "=" * len(title),
        "Window %s through %s. Position starts %s." % (start.date(), end.date(), rule),
        window_loop.weight_line(vol_weight, fix_volatility, idm, raw_idm),
        class_line,
        METHOD % len(names),
        "Returns: %d, %s -> %s. Capital %s."
        % (
            aggregate.shape[0],
            aggregate.index.min().date(),
            aggregate.index.max().date(),
            f"{base.CAPITAL:,.0f}",
        ),
    ]
    lines.extend(window_loop.format_block("With costs", daily, monthly))
    lines.append(
        "Before costs daily: Sharpe=%.4f, ann_mean=%.4f, ann_std=%.4f"
        % (pre_daily["sharpe_ratio"], pre_daily["ann_mean"], pre_daily["ann_std"])
    )
    warmup = "one_month" if wait else "from_first_vol"
    vol_label = "vol54" if fix_volatility else "vol_equal"
    stem = "jumbo_%s_%s_%s" % (label, warmup, vol_label)
    window_loop.write_result(OUT_DIR, stem, "\n".join(lines) + "\n", summary, aggregate)


def main():
    check_greedy_matches()
    prepared = window_loop.load_book(require_carry=False)
    for item in prepared:
        item["forecast"] = calculate_combined_forecast(
            adjusted_price=item["frame"]["adjusted"],
            stdev_ann_perc=item["risk"],
            carry_price=pd.DataFrame(),
            rule_spec=RULES,
        )
    by_stub = {item["stub"]: item for item in prepared}
    print("weekly correlations", flush=True)
    ordered_all, week_dates, week_corr = weekly_correlations(prepared)
    unit = {}
    for item in prepared:
        position = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL,
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        unit[item["stub"]] = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
    for start_text, end_text, label in window_loop.WINDOWS:
        start = pd.Timestamp(start_text)
        end = pd.Timestamp(end_text)
        alive = [item for item in prepared if item["frame"]["adjusted"].dropna().index.min() <= end]
        panel = pd.DataFrame({item["stub"]: unit[item["stub"]] for item in alive}).sort_index()
        panel = panel[(panel.index >= start) & (panel.index <= end)]
        full_names = [name for name in panel.columns if panel[name].dropna().shape[0] >= base.MIN_ROWS]
        values = np.array(panel[full_names].corr().fillna(0.0).values, dtype=float, copy=True)
        np.fill_diagonal(values, 1.0)
        full_corr = pd.DataFrame(values, index=full_names, columns=full_names)
        for wait in (True, False):
            names = list(full_names)
            corr = full_corr
            # The long-only correlation above matches the no-wait book. The one-month
            # book drops the first month of each instrument before the correlation.
            if wait:
                waited = {}
                for item in alive:
                    held = window_loop.held_position(
                        calculate_position_series_given_variable_risk(
                            capital=base.CAPITAL,
                            risk_target_tau=base.RISK_TARGET,
                            fx=item["fx"],
                            multiplier=item["multiplier"],
                            instrument_risk=item["risk"],
                        ),
                        item["frame"]["adjusted"],
                        True,
                    )
                    waited[item["stub"]] = calculate_perc_returns(
                        position_contracts_held=held,
                        adjusted_price=item["frame"]["adjusted"],
                        multiplier=item["multiplier"],
                        fx_series=item["fx"],
                        capital_required=base.CAPITAL,
                    )
                panel_wait = pd.DataFrame(waited).sort_index()
                panel_wait = panel_wait[(panel_wait.index >= start) & (panel_wait.index <= end)]
                names = [
                    name
                    for name in panel_wait.columns
                    if panel_wait[name].dropna().shape[0] >= base.MIN_ROWS
                ]
                values = np.array(panel_wait[names].corr().fillna(0.0).values, dtype=float, copy=True)
                np.fill_diagonal(values, 1.0)
                corr = pd.DataFrame(values, index=names, columns=names)
            for fix_volatility in (True, False):
                weights, _vol_weight, _shares = window_loop.grouped_weights(
                    [by_stub[name] for name in names], fix_volatility
                )
                vector = np.array([weights[name] for name in names], dtype=float)
                raw_idm = float(div_multiplier_from_np(vector, corr.loc[names, names].values))
                idm = min(raw_idm, base.IDM_CAP)
                print(
                    "window %s wait %s vol %s idm %.3f" % (label, wait, fix_volatility, idm),
                    flush=True,
                )
                position_frame = optimise_window(
                    by_stub, names, weights, idm, start, end, wait, ordered_all, week_dates, week_corr
                )
                save_configured_book(
                    by_stub, names, position_frame, corr, start, end, label, wait, fix_volatility
                )


if __name__ == "__main__":
    main()
