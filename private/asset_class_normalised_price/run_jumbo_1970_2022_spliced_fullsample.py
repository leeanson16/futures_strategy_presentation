"""
Asset-class normalised price on the spliced jumbo portfolio, as one book from 1970
through 2022-09-30. There is no expanding window.

The jumbo prices keep the old daily files through their last date and join
the later prices after that date. Old adjusted prices are shifted onto the
current anchor.

This run does not limit risk, FX, the forecast, weights, correlation, IDM,
or the cost reference to data before the trading date. Risk and FX on a
date use that date. The forecast on a date uses prices and volatility
through that date. Grouped weights, the correlation of Portfolio risk unit
returns, and IDM use the whole sample through 2022-09-30. The cash cost is
measured at the last price on or before 2022-09-30, then scaled by that
instrument's volatility relative to the sample's last volatility.

Prices after 2022-09-30 stay out of the sample. Jumbo prices start on
1970-02-03, so a requested 1970 start begins when the first jumbo price
exists. The S&P 500 micro substitute uses the merged S&P 500 series, which
matches the root S&P 500 file through 2022-09-30.

Asset-class normalised price follows the asset-class trend. Each instrument's normalised
price is the cumulative sum of 100 times its adjusted-price change divided
by its daily price volatility. The asset-class price is the cumulative
average of those normalised changes inside one of the seven handcraft
groups. The forecast is an equal mix of EWMAC speeds 2, 4, 8, 16, 32, and
64 on that asset-class price, divided by the instrument's own daily price
volatility, scaled by 1.26, and capped at +/-20. Profits use the adjusted
futures price. The position is that forecast times the Portfolio risk position,
divided by 10, then a 10% no-trade buffer. An instrument is added once its
one-calendar-month wait has finished. Instruments without a usable carry
file stay out, matching the earlier Asset-class normalised price jumbo book.

IDM is 1 / sqrt(w' C w), capped at 2.5. Capital is 50,000,000 and the risk
target is 20%. Costs use the jumbo instrument config. Rolls are excluded
from profit.

Two volatility labels are run. Fixed gives the volatility class 5.4%.
Unfixed gives every asset class, including volatility, an equal share.
Inside a class, similar groups and then instruments share equally.

Reported figures are the after-cost stats of this one book.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private"))
sys.path.insert(0, os.path.join(ROOT, "private", "portfolio_risk"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import performance_stats
from performance_stats import MONTH, calculate_stats
from variable_risk import calculate_perc_returns, calculate_position_series_given_variable_risk
from static_instrument_selection import div_multiplier_from_np
from trading_costs import calculate_perc_returns_with_costs, ewmac
from normalised_price import calculate_normalised_price
from asset_class_normalised_price import get_normalised_price_for_asset_class
import run_jumbo_handcraft as base
import window_loop

# Asset-class normalised price sets the Tk backend. This run writes no interactive plots.
matplotlib.use("Agg")

# Read through 2022-09-30. Later jumbo and merged prices stay out.
base.SAMPLE_START = pd.Timestamp("1970-01-01")
base.SAMPLE_END = pd.Timestamp("2022-09-30")
window_loop.base.SAMPLE_START = base.SAMPLE_START
window_loop.base.SAMPLE_END = base.SAMPLE_END


def _sum_at_frequency(perc_return, at_frequency=performance_stats.NATURAL):
    # Pandas no longer accepts the "1M" offset. Month-end is the same bucket.
    if at_frequency == MONTH:
        return perc_return.resample("ME").sum()
    return performance_stats._sum_at_frequency_original(perc_return, at_frequency=at_frequency)


if not hasattr(performance_stats, "_sum_at_frequency_original"):
    performance_stats._sum_at_frequency_original = performance_stats.sum_at_frequency
performance_stats.sum_at_frequency = _sum_at_frequency

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MERGED_SP500 = os.path.join(ROOT, "private", "merged_prices", "merged", "sp500.csv")
MERGED_SP500_CARRY = os.path.join(ROOT, "private", "merged_prices", "merged", "sp500_carry.csv")
FAST_SPANS = [2, 4, 8, 16, 32, 64]
FORECAST_SCALAR = {64: 1.91, 32: 2.79, 16: 4.1, 8: 5.95, 4: 8.53, 2: 12.1}
FORECAST_DIVERSIFICATION_MULTIPLIER = 1.26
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
VOL_MODES = (
    (True, "vol54", "volatility class fixed at 5.4%"),
    (False, "vol_equal", "volatility class not fixed"),
)


def stats_row(series, at_frequency=performance_stats.NATURAL):
    # The quantile functions write NaN back into the series they are given.
    clean = series.copy()
    return {key: float(value) for key, value in calculate_stats(clean, at_frequency).items()}


def resolve_price_path(stub):
    if stub == "sp500_micro":
        # Keep the merged S&P 500 series used by the earlier Asset-class normalised price jumbo book.
        return MERGED_SP500
    path, _source = base.resolve_price_path(stub)
    return path


def resolve_carry_path(stub):
    if stub == "sp500_micro":
        # Keep the merged S&P 500 carry used by the earlier Asset-class normalised price jumbo book.
        return MERGED_SP500_CARRY
    return window_loop.carry_path_for(stub)


def load_book():
    config = pd.read_csv(os.path.join(ROOT, "private/jumbo_data/meta/instrument_config_jumbo.csv")).set_index(
        "instrument"
    )
    mapping = pd.read_csv(base.MAPPING)
    import run_jumbo_grouped_handcraft as grouped

    items = []
    skipped = []
    for _, row in mapping.iterrows():
        stub = row.stub
        if not isinstance(stub, str) or not stub or stub not in config.index:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.instrument_name,
                    reason="no price file in the source dataset",
                )
            )
            continue
        group = grouped.CLASS_TO_GROUP.get(config.loc[stub, "asset_class"])
        if group is None:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.instrument_name,
                    reason="no suggested asset group",
                )
            )
            continue
        path = resolve_price_path(stub)
        if path is None:
            skipped.append(
                dict(market_code=row.market_code, name=row.instrument_name, reason="no price file")
            )
            continue
        frame = base.read_price_csv(path)
        if len(frame[["adjusted", "underlying"]].dropna()) < base.MIN_ROWS:
            skipped.append(
                dict(
                    market_code=row.market_code,
                    name=row.instrument_name,
                    reason="fewer than %d aligned prices" % base.MIN_ROWS,
                )
            )
            continue
        carry = window_loop.read_carry(resolve_carry_path(stub))
        if carry is None:
            skipped.append(
                dict(market_code=row.market_code, name=row.instrument_name, reason="no carry file")
            )
            continue
        similar_group, subgroup = grouped.subgroup_of(stub)
        if similar_group != group or subgroup is None:
            raise RuntimeError("No similar group for %s" % stub)
        meta = config.loc[stub]
        items.append(
            dict(
                stub=stub,
                market_code=row.market_code,
                name=row.instrument_name,
                currency=str(row.currency).lower(),
                multiplier=float(row.multiplier),
                frame=frame,
                carry=carry,
                group=group,
                subgroup=subgroup,
                per_block=float(meta.per_block_cost),
                percentage=float(meta.percentage_cost),
                per_trade=float(meta.per_trade_cost),
            )
        )
    fx_cache = {}
    prepared = []
    for item in items:
        risk, fx = base.instrument_risk_and_fx(item, fx_cache)
        item["risk"] = risk
        item["fx"] = fx
        price = float(item["frame"]["underlying"].dropna().iloc[-1])
        item["cost"] = (
            item["per_block"] + item["percentage"] * price * item["multiplier"] + item["per_trade"]
        )
        prepared.append(item)
    return prepared, skipped


def attach_forecasts(prepared):
    normalised = {}
    groupings = {}
    for item in prepared:
        normalised[item["stub"]] = calculate_normalised_price(
            adjusted_price=item["frame"]["adjusted"],
            instrument_risk=item["risk"],
        )
        groupings.setdefault(item["group"], []).append(item["stub"])
    class_ewmac = {}
    for group in groupings:
        asset_class_price = get_normalised_price_for_asset_class(
            asset_class=group,
            normalised_price_dict=normalised,
            asset_class_groupings=groupings,
        )
        class_ewmac[group] = dict(
            [
                (span, ewmac(asset_class_price, fast_span=span, slow_span=span * 4))
                for span in FAST_SPANS
            ]
        )
    for item in prepared:
        daily_vol = item["risk"].daily_risk_price_terms()
        scaled = []
        for span in FAST_SPANS:
            risk_adjusted = class_ewmac[item["group"]][span] / daily_vol
            scaled.append((risk_adjusted * FORECAST_SCALAR[span]).clip(-20, 20))
        average = pd.concat(scaled, axis=1, sort=False).mean(axis=1)
        item["forecast"] = (average * FORECAST_DIVERSIFICATION_MULTIPLIER).clip(-20, 20)


def position_for(average, item):
    optimal = (item["forecast"] * average / 10).reindex(average.index)
    return window_loop.buffer_position(optimal, average)


def unit_returns(prepared):
    unit = {}
    for item in prepared:
        position = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL,
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        position = window_loop.held_position(position, item["frame"]["adjusted"], True)
        unit[item["stub"]] = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=item["frame"]["adjusted"],
            multiplier=item["multiplier"],
            fx_series=item["fx"],
            capital_required=base.CAPITAL,
        )
    return unit


def sample_names(prepared, unit, sample_start, sample_end):
    alive = [
        item for item in prepared if item["frame"]["adjusted"].dropna().index.min() <= sample_end
    ]
    panel = pd.DataFrame({item["stub"]: unit[item["stub"]] for item in alive}).sort_index()
    panel = panel[(panel.index >= sample_start) & (panel.index <= sample_end)]
    names = [name for name in panel.columns if panel[name].dropna().shape[0] >= base.MIN_ROWS]
    values = np.array(panel[names].corr().fillna(0.0).values, dtype=float, copy=True)
    np.fill_diagonal(values, 1.0)
    corr = pd.DataFrame(values, index=names, columns=names)
    return names, corr


def run_one(by_stub, names, corr, sample_start, sample_end, fix_volatility):
    weights, vol_weight, class_shares = window_loop.grouped_weights(
        [by_stub[name] for name in names], fix_volatility
    )
    vector = np.array([weights[name] for name in names], dtype=float)
    raw_idm = float(div_multiplier_from_np(vector, corr.loc[names, names].values))
    idm = min(raw_idm, base.IDM_CAP)
    costs = {}
    plain = {}
    for name in names:
        item = by_stub[name]
        average = calculate_position_series_given_variable_risk(
            capital=base.CAPITAL * idm * weights[name],
            risk_target_tau=base.RISK_TARGET,
            fx=item["fx"],
            multiplier=item["multiplier"],
            instrument_risk=item["risk"],
        )
        position = position_for(average, item)
        position = window_loop.held_position(position, item["frame"]["adjusted"], True)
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
        pd.DataFrame(costs).sort_index().sum(axis=1, min_count=1), sample_start, sample_end
    ).dropna()
    precost = window_loop.window_of(
        pd.DataFrame(plain).sort_index().sum(axis=1, min_count=1), sample_start, sample_end
    ).dropna()
    return aggregate, precost, weights, vol_weight, class_shares, idm, raw_idm


def write_run(aggregate, precost, skipped, names, weights, vol_weight, class_shares, idm, raw_idm, sample_end, fix_volatility, vol_stem, vol_text):
    daily = stats_row(aggregate)
    monthly = stats_row(aggregate, MONTH)
    pre_daily = stats_row(precost)
    stem = "jumbo_1970_2022_spliced_fullsample_%s" % vol_stem
    aggregate.rename("aggregate_perc_return").to_csv(os.path.join(OUT_DIR, stem + "_returns.csv"))
    summary = dict(
        strategy="Asset-class normalised price, spliced jumbo portfolio, one book from 1970 through 2022-09-30",
        expanding_window=False,
        limit_to_data_before_trade=False,
        method=(
            "Asset-class normalised price follows the asset-class trend. The asset-class price is "
            "the cumulative average normalised price of the handcraft group. The "
            "forecast is an equal mix of EWMAC speeds 2, 4, 8, 16, 32, and 64 on "
            "that price, divided by the instrument's own daily price volatility, "
            "multiplied by 1.26, and capped at +/-20. Profits use the adjusted "
            "futures price. The position is that forecast times the Portfolio risk "
            "position, divided by 10, then a 10% no-trade buffer. Risk, FX, and "
            "the forecast on a date use that date. Weights, correlation, and IDM "
            "use the whole sample through 2022-09-30. The cash cost is measured "
            "at the last price on or before 2022-09-30."
        ),
        fix_volatility_class=fix_volatility,
        volatility_class=vol_text,
        volatility_class_weight=vol_weight,
        asset_class_weights=class_shares,
        instrument_weights=weights,
        requested_start="1970-01-01",
        requested_end="2022-09-30",
        sample_end=str(sample_end.date()),
        return_start=str(aggregate.index.min().date()),
        return_end=str(aggregate.index.max().date()),
        return_rows=int(aggregate.shape[0]),
        instruments=len(names),
        skipped=skipped,
        wait_one_month=True,
        capital=base.CAPITAL,
        risk_target_tau=base.RISK_TARGET,
        idm_raw=raw_idm,
        idm_used=idm,
        idm_cap=base.IDM_CAP,
        costs="jumbo instrument config cash cost at the sample's last price, scaled by volatility; no roll costs",
        data_notes=[
            "Prices after 2022-09-30 are excluded from risk, FX, the forecast, weights, correlation, IDM, and costs.",
            "Jumbo prices keep the old daily files through their last date and join the later prices after that date.",
            "Jumbo prices start on 1970-02-03. The requested 1970 start begins there.",
            "sp500_micro uses private/merged_prices/merged/sp500.csv and sp500_carry.csv. Those files match the root S&P files through 2022-09-30.",
            "us2, us5, us10, eurostx, vix1, and gas come from the root CSVs. vix uses shipped vix1.",
            "FX files cover the sample through 2022-09-30.",
            "Instruments without a usable carry file stay out, matching the earlier Asset-class normalised price jumbo book.",
        ],
        stats_daily_with_costs=daily,
        stats_monthly_with_costs=monthly,
        stats_daily_precost=pre_daily,
    )
    with open(os.path.join(OUT_DIR, stem + "_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    lines = [
        "Asset-class normalised price spliced jumbo, one book, %s" % vol_text,
        "================================",
        "Requested window: 1970-01-01 through 2022-09-30. Prices used through %s." % sample_end.date(),
        "No expanding window. Risk, FX, the forecast, weights, correlation, IDM, and the cost reference are not limited to data before the trade.",
        "Position starts after one calendar month. Loaded instruments in the sample: %d. Skipped %d."
        % (len(names), len(skipped)),
        "Capital %s, risk target %.0f%%, IDM %.3f (raw %.3f, cap %.1f)."
        % (f"{base.CAPITAL:,.0f}", base.RISK_TARGET * 100, idm, raw_idm, base.IDM_CAP),
        (
            "Volatility class fixed at 5.4%. The other asset classes share the rest equally."
            if fix_volatility
            else "Each asset class, including volatility, gets an equal share."
        ),
        "Asset classes: %s."
        % ", ".join("%s %.1f%%" % (group, 100 * share) for group, share in sorted(class_shares.items())),
        "EWMAC 2, 4, 8, 16, 32, and 64 on the asset-class normalised price, divided by the instrument's own daily volatility. FDM 1.26, cap +/-20, times the position divided by 10, then a 10% no-trade buffer. Profits use the adjusted price. Costs included, rolls excluded.",
        "Returns: %d, %s -> %s."
        % (aggregate.shape[0], aggregate.index.min().date(), aggregate.index.max().date()),
        "The figures below are the after-cost stats of this one book.",
        "",
        "Stats (natural / daily):",
    ]
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, daily[key]))
    lines.append("")
    lines.append("Stats (monthly):")
    for key in STAT_KEYS:
        lines.append("  %s: %.6f" % (key, monthly[key]))
    lines.append("")
    lines.append(
        "Before costs daily: Sharpe=%.6f, ann_mean=%.6f, ann_std=%.6f"
        % (pre_daily["sharpe_ratio"], pre_daily["ann_mean"], pre_daily["ann_std"])
    )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, stem + "_summary.txt"), "w") as handle:
        handle.write(text)
    print(text)


def main():
    prepared, skipped = load_book()
    attach_forecasts(prepared)
    unit = unit_returns(prepared)
    price_end = max(item["frame"].index.max() for item in prepared)
    sample_start = pd.Timestamp("1970-01-01")
    sample_end = min(price_end, pd.Timestamp("2022-09-30"))
    names, corr = sample_names(prepared, unit, sample_start, sample_end)
    by_stub = {item["stub"]: item for item in prepared}
    for fix_volatility, vol_stem, vol_text in VOL_MODES:
        aggregate, precost, weights, vol_weight, class_shares, idm, raw_idm = run_one(
            by_stub, names, corr, sample_start, sample_end, fix_volatility
        )
        write_run(
            aggregate,
            precost,
            skipped,
            names,
            weights,
            vol_weight,
            class_shares,
            idm,
            raw_idm,
            sample_end,
            fix_volatility,
            vol_stem,
            vol_text,
        )


if __name__ == "__main__":
    main()
