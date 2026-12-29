"""
Cost screen for the new markets in my portfolio.

My portfolio is the 102 jumbo markets plus the markets copied into
private/market_data. SOFR is already in the jumbo set, so it is not added twice.

Cash cost per contract is the spread cost times the multiplier, plus the
commission. Commission is the largest of the block, per-trade, and percentage
charges. The risk-adjusted cost divides that cash cost by price, multiplier,
and the variable risk annual volatility. Price and volatility are the latest
values in each price file.

Variable risk passes when the annual cost is below 0.10 SR units:
cost per trade times (rolls per year times 2, plus turnover of 3).

Combined passes when at least one of its rules has turnover below
(0.15 - cost per trade times rolls per year times 2) / cost per trade.
The rule turnovers are the book figures used by combined.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = "/workspace"
sys.path.insert(0, ROOT)

from variable_risk import standardDeviation

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
COSTS = os.path.join(OUT_DIR, "costs.csv")
JUMBO_PRICES = os.path.join(ROOT, "private/jumbo_data/prices")
MARKET_PRICES = os.path.join(ROOT, "private/market_data/prices")
VARIABLE_RISK_LIMIT = 0.10
VARIABLE_RISK_TURNOVER = 3.0
COMBINED_LIMIT = 0.15
EWMAC_TURNOVER = [(2, 98.5), (4, 50.2), (8, 25.4), (16, 13.2), (32, 7.6), (64, 5.2)]
CARRY_TURNOVER = [(5, 5.75), (20, 3.12), (60, 1.82), (120, 1.22)]

# SOFR is already a jumbo market. The other twelve prices live in market_data.
PRICE_SOURCE = {
    "sofr": JUMBO_PRICES,
}


def price_dir(stub):
    return PRICE_SOURCE.get(stub, MARKET_PRICES)


def read_prices(stub):
    path = os.path.join(price_dir(stub), "%s.csv" % stub)
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame


def read_carry(stub):
    path = os.path.join(price_dir(stub), "%s_carry.csv" % stub)
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame


def rolls_per_year(carry):
    # Median number of times the priced contract month changes in a year.
    contract = pd.to_numeric(carry["PRICE_CONTRACT"], errors="coerce").dropna()
    if contract.empty:
        return 4
    month_id = contract.astype("int64") // 100
    changed = month_id.ne(month_id.shift())
    changed.iloc[0] = False
    counts = changed.groupby(changed.index.year).sum()
    if counts.empty:
        return 4
    rolls = int(round(float(counts.median())))
    return min(12, max(1, rolls))


def cash_cost(row, price):
    value = abs(price) * float(row.multiplier)
    commission = max(
        float(row.per_block_cost),
        float(row.per_trade_cost),
        float(row.percentage_cost) * value,
    )
    spread = float(row.spread_cost) * float(row.multiplier)
    return spread + commission, spread, commission


def kept_rules(limit):
    ewmac = [span for span, turnover in EWMAC_TURNOVER if turnover < limit]
    carry = [span for span, turnover in CARRY_TURNOVER if turnover < limit]
    return ewmac, carry


def screen_row(row):
    stub = row.instrument
    prices = read_prices(stub)
    carry = read_carry(stub)
    price = float(prices["underlying"].dropna().iloc[-1])
    asof = prices["underlying"].dropna().index[-1]
    risk = standardDeviation(
        adjusted_price=prices["adjusted"],
        current_price=prices["underlying"],
        use_perc_returns=True,
        annualise_stdev=True,
    )
    ann_vol = float(pd.Series(risk).dropna().iloc[-1])
    rolls = rolls_per_year(carry)
    cash, _spread, commission = cash_cost(row, price)
    missing_cost = (
        float(row.spread_cost) == 0
        and float(row.per_block_cost) == 0
        and float(row.per_trade_cost) == 0
        and float(row.percentage_cost) == 0
    )
    denom = price * float(row.multiplier) * ann_vol
    sr_cost = cash / denom if denom > 0 and ann_vol > 0 else np.nan
    variable_risk_cost = sr_cost * (rolls * 2 + VARIABLE_RISK_TURNOVER) if np.isfinite(sr_cost) else np.nan
    if np.isfinite(sr_cost) and sr_cost > 0:
        combined_limit = (COMBINED_LIMIT - sr_cost * rolls * 2) / sr_cost
    else:
        combined_limit = np.nan
    ewmac, carry_spans = kept_rules(combined_limit) if np.isfinite(combined_limit) else ([], [])
    variable_risk_pass = bool(np.isfinite(variable_risk_cost) and variable_risk_cost < VARIABLE_RISK_LIMIT and not missing_cost)
    combined_pass = bool((ewmac or carry_spans) and not missing_cost)
    return dict(
        instrument=stub,
        symbol=row.symbol,
        name=row.description,
        asof=str(asof.date()),
        price=price,
        ann_vol=ann_vol,
        multiplier=float(row.multiplier),
        currency=row.currency,
        spread_cost=float(row.spread_cost),
        commission=commission,
        cash_cost=cash,
        rolls_per_year=rolls,
        sr_cost=None if not np.isfinite(sr_cost) else float(sr_cost),
        variable_risk_annual_cost=None if not np.isfinite(variable_risk_cost) else float(variable_risk_cost),
        variable_risk_pass=variable_risk_pass,
        combined_max_turnover=None if not np.isfinite(combined_limit) else float(combined_limit),
        combined_ewmac=ewmac,
        combined_carry=carry_spans,
        combined_pass=combined_pass,
        cost_missing=missing_cost,
    )


def main():
    costs = pd.read_csv(COSTS)
    rows = [screen_row(row) for row in costs.itertuples(index=False)]
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "cost_screen.csv"), index=False)
    summary = dict(
        variable_risk_limit=VARIABLE_RISK_LIMIT,
        variable_risk_turnover=VARIABLE_RISK_TURNOVER,
        combined_limit=COMBINED_LIMIT,
        variable_risk_pass=[row["instrument"] for row in rows if row["variable_risk_pass"]],
        variable_risk_fail=[row["instrument"] for row in rows if not row["variable_risk_pass"] and not row["cost_missing"]],
        combined_pass=[row["instrument"] for row in rows if row["combined_pass"]],
        combined_fail=[row["instrument"] for row in rows if not row["combined_pass"] and not row["cost_missing"]],
        cost_missing=[row["instrument"] for row in rows if row["cost_missing"]],
        rows=rows,
    )
    with open(os.path.join(OUT_DIR, "cost_screen.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    lines = [
        "Cost screen for the new markets",
        "Cash cost is spread times multiplier, plus commission.",
        "Variable risk passes below 0.10 SR a year, using turnover 3 and two trades per roll.",
        "Combined passes when at least one rule stays inside the 0.15 SR speed limit.",
        "",
    ]
    for row in rows:
        if row["cost_missing"]:
            lines.append("%s (%s): costs are missing, so neither screen can be scored." % (row["instrument"], row["symbol"]))
            continue
        lines.append(
            "%s (%s): SR cost %.4f, rolls %d, variable risk annual cost %.4f %s, combined max turnover %.2f %s"
            % (
                row["instrument"],
                row["symbol"],
                row["sr_cost"],
                row["rolls_per_year"],
                row["variable_risk_annual_cost"],
                "pass" if row["variable_risk_pass"] else "fail",
                row["combined_max_turnover"],
                "pass" if row["combined_pass"] else "fail",
            )
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "cost_screen.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
