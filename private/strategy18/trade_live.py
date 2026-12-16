"""
Keep the live strategy 18 futures position aligned with Interactive Brokers.

The book is the initial possible pool of the jumbo portfolio. A market stays
only when four contracts fit this account at a one-fifth weight, an instrument
diversification multiplier of 2.5, and a 20% risk target. Markets that pass
keep the jumbo handcraft: page-142 groups, the 5.4% volatility class weight,
and the strategy 18 mix of EWMAC 2, 4, 8, 16, 32, and 64 on the handcraft
group price, divided by each instrument's own daily price volatility, times
1.26, capped at +/-20, then a 10% buffer. The multiplier is 1/sqrt(w'Cw),
capped at 2.5.

Capital is the live account, $81,871, and the risk target is 20%. Port 4001.
Orders go to account U3205788 only. Leave this process running.
"""

import os
import sys
import time
import traceback
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private/strategy4"))
os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from ib_insync import IB, ContFuture, Contract, Forex, Future, MarketOrder

from chapter3 import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
    standardDeviation,
)
from chapter4 import (
    calculate_variable_standard_deviation_for_risk_targeting_from_dict,
    minimum_capital_for_sub_strategy,
)
from chapter4_static_instrument_selection import div_multiplier_from_np
from chapter5 import ewmac
from chapter8 import apply_buffering_to_position_dict
from chapter17 import calculate_normalised_price_dict
from chapter18 import calculate_asset_class_price_dict
import run_jumbo_grouped_handcraft as grouped
import run_jumbo_handcraft as base

PORT = 4001
ACCOUNT = "U3205788"
CAPITAL = 81871.0
RISK_TARGET = 0.2
CLIENT_ID = 18
INTERVAL_MINUTES = 60
HOST = "127.0.0.1"
MIN_ROWS = 60
# Chapter 4 opening test: four contracts in a one-fifth slot.
APPROX_INSTRUMENTS = 5
APPROX_IDM = 2.5
JUMBO_FX = os.path.join(ROOT, "private", "jumbo_data", "fx")

PST = r"C:\Users\Anson\Documents\python workspace\pysystemtrade_ori\data\futures"
APPENDIX = os.path.join(ROOT, "private/strategy4/jumbo_appendix_c_instruments.csv")
# Book exchange names, then the exchange IB uses for the same contract.
IB_EXCHANGE = {
    "ECBOT": "CBOT",
    "GLOBEX": "CME",
    "DTB": "EUREX",
    "SOFFEX": "EUREX",
    "Osaka": "OSE",
    "Korea": "KRX",
    "Euronext": "FTA",
    "MONEP": "MONEP",
    "NYMEX": "NYMEX",
    "CFE": "CFE",
    "SGX": "SGX",
    "CME": "CME",
}
# The jumbo code is the price series. These are the contracts the account can hold.
SYMBOL_OVERRIDE = {"N1U": "YIY", "GE": "SR3"}
# IB quote is USD per one unit of the currency, or the inverse.
FX_DIRECT = {"eur": "EURUSD", "gbp": "GBPUSD"}
FX_INVERT = {"jpy": "USDJPY", "krw": "USDKRW", "chf": "USDCHF", "sgd": "USDSGD", "cnh": "USDCNH"}
FAST_SPANS = [2, 4, 8, 16, 32, 64]
FORECAST_SCALAR = {64: 1.91, 32: 2.79, 16: 4.1, 8: 5.95, 4: 8.53, 2: 12.1}
FORECAST_DIVERSIFICATION_MULTIPLIER = 1.26

INSTRUMENTS = {}
BOOK = {}


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def daily_last(series):
    series = series.sort_index()
    daily = series.resample("1D").last().dropna()
    daily.index = daily.index.normalize()
    return daily


def load_pst(code):
    adjusted = pd.read_csv(os.path.join(PST, "adjusted_prices_csv", "%s.csv" % code))
    adjusted["DATETIME"] = pd.to_datetime(adjusted["DATETIME"])
    adjusted = adjusted.set_index("DATETIME")["price"]
    underlying = pd.read_csv(os.path.join(PST, "multiple_prices_csv", "%s.csv" % code))
    underlying["DATETIME"] = pd.to_datetime(underlying["DATETIME"])
    underlying = underlying.set_index("DATETIME")["PRICE"]
    return daily_last(adjusted), daily_last(underlying)


def extend_history(hist_adj, hist_und, live):
    overlap = hist_und.index.intersection(live.index)
    if len(overlap):
        anchor = overlap.max()
        after = live.index[live.index > anchor]
        extra = hist_adj.loc[anchor] + live.diff().loc[after].cumsum()
        adj = pd.concat([hist_adj.loc[:anchor], extra])
        und = pd.concat([hist_und.loc[:anchor], live.loc[after]])
    else:
        changes = live.diff()
        changes.iloc[0] = 0.0
        extra = hist_adj.iloc[-1] + changes.cumsum()
        adj = pd.concat([hist_adj, extra])
        und = pd.concat([hist_und, live])
    adj = adj[~adj.index.duplicated(keep="last")].sort_index()
    und = und[~und.index.duplicated(keep="last")].sort_index()
    common = adj.index.intersection(und.index)
    return adj.loc[common].astype(float), und.loc[common].astype(float)


def latest_fx(currency, index):
    if str(currency).lower() == "usd":
        return 1.0
    for folder in (JUMBO_FX, ROOT):
        path = os.path.join(folder, "%s_fx.csv" % str(currency).lower())
        if not os.path.exists(path):
            continue
        frame = pd.read_csv(path)
        series = pd.Series(
            pd.to_numeric(frame["price"], errors="coerce").values,
            index=pd.to_datetime(frame["index"], format="mixed"),
        )
        series = series.sort_index()
        series = series[~series.index.duplicated(keep="last")]
        series.index = series.index.normalize()
        series = series.groupby(level=0).last()
        aligned = series.reindex(index.normalize()).ffill().bfill().dropna()
        if aligned.empty:
            return None
        return float(aligned.iloc[-1])
    return None


def minimum_capital_for_spec(spec):
    adjusted, underlying = load_pst(spec["pst"])
    risk = pd.Series(
        standardDeviation(
            adjusted_price=adjusted,
            current_price=underlying,
            use_perc_returns=True,
            annualise_stdev=True,
        )
    ).dropna()
    if risk.empty:
        return None
    price = float(underlying.dropna().iloc[-1])
    fx = latest_fx(spec["currency"], underlying.index)
    ann_std = float(risk.iloc[-1])
    if fx is None or price <= 0 or ann_std <= 0:
        return None
    return minimum_capital_for_sub_strategy(
        multiplier=spec["multiplier"],
        price=price,
        fx=fx,
        instrument_risk_ann_perc=ann_std,
        risk_target=RISK_TARGET,
        idm=APPROX_IDM,
        weight=1.0 / APPROX_INSTRUMENTS,
    )


def load_jumbo_book():
    # Jumbo markets with a price file and a handcraft group, then the opening capital test.
    appendix = pd.read_csv(APPENDIX).set_index("market_code")
    mapping_path = base.MAPPING
    if not os.path.exists(mapping_path):
        mapping_path = os.path.join(ROOT, "private/jumbo_data/meta/mapping_appendix_c_to_pst.csv")
    mapping = pd.read_csv(mapping_path)
    book = {}
    skipped = []
    for _, row in mapping.iterrows():
        stub = row.afts_stub
        if not isinstance(stub, str) or not stub:
            continue
        group, subgroup = grouped.subgroup_of(stub)
        if group is None:
            skipped.append((stub, "no handcraft group"))
            continue
        code = str(row.market_code)
        if code not in appendix.index:
            skipped.append((stub, "no exchange"))
            continue
        exchange = IB_EXCHANGE.get(str(appendix.loc[code, "exchange"]))
        if exchange is None:
            skipped.append((stub, "no IB exchange"))
            continue
        pst = str(row.pst_instrument)
        price_path = os.path.join(PST, "adjusted_prices_csv", "%s.csv" % pst)
        if not os.path.exists(price_path):
            skipped.append((stub, "no price file"))
            continue
        spec = dict(
            symbol=SYMBOL_OVERRIDE.get(code, code),
            exchange=exchange,
            currency=str(row.currency).upper(),
            multiplier=float(row.multiplier),
            pst=pst,
            group=group,
            subgroup=subgroup,
        )
        minimum_capital = minimum_capital_for_spec(spec)
        if minimum_capital is None or minimum_capital > CAPITAL:
            skipped.append(
                (
                    stub,
                    "minimum capital %s"
                    % ("missing" if minimum_capital is None else "%.0f" % minimum_capital),
                )
            )
            continue
        spec["min_capital"] = float(minimum_capital)
        book[stub] = spec
    for stub, reason in skipped:
        print("%s  skip %s: %s" % (stamp(), stub, reason))
    print("%s  initial possible pool %d" % (stamp(), len(book)))
    for name in sorted(book, key=lambda key: book[key]["min_capital"]):
        spec = book[name]
        print(
            "%s  %s %s %s min_capital=%.0f"
            % (stamp(), name, spec["symbol"], spec["exchange"], spec["min_capital"])
        )
    return book


def handcraft_weights(specs):
    by_group = {}
    for name, spec in specs.items():
        by_group.setdefault(spec["group"], []).append(name)
    shares = base.group_risk_shares(list(by_group))
    weights = {}
    for group, names in by_group.items():
        subgroups = {}
        for name in names:
            subgroups.setdefault(specs[name]["subgroup"], []).append(name)
        subgroup_risk = shares[group] / len(subgroups)
        for members in subgroups.values():
            each = subgroup_risk / len(members)
            for name in members:
                weights[name] = each
    return weights, shares.get(base.VOLATILITY_GROUP)


def idm_for(specs, adjusted, underlying, fx_aligned, std_dev):
    unit = {}
    for name, spec in specs.items():
        position = calculate_position_series_given_variable_risk(
            capital=CAPITAL,
            risk_target_tau=RISK_TARGET,
            fx=fx_aligned[name],
            multiplier=spec["multiplier"],
            instrument_risk=std_dev[name],
        )
        unit[name] = calculate_perc_returns(
            position_contracts_held=position,
            adjusted_price=adjusted[name],
            multiplier=spec["multiplier"],
            fx_series=fx_aligned[name],
            capital_required=CAPITAL,
        )
    panel = pd.DataFrame(unit).sort_index()
    names = [name for name in panel.columns if panel[name].dropna().shape[0] >= MIN_ROWS]
    values = np.array(panel[names].corr().fillna(0.0).values, dtype=float, copy=True)
    np.fill_diagonal(values, 1.0)
    weights, vol_weight = handcraft_weights({name: specs[name] for name in names})
    vector = np.array([weights[name] for name in names], dtype=float)
    raw = float(div_multiplier_from_np(vector, values))
    return names, weights, min(raw, base.IDM_CAP), raw, vol_weight


def targets_from_prices(adjusted, underlying, fx_by_currency):
    global INSTRUMENTS
    fx_aligned = {}
    for name, spec in INSTRUMENTS.items():
        currency = spec["currency"].lower()
        if currency == "usd":
            fx_aligned[name] = pd.Series(1.0, index=adjusted[name].index)
        else:
            fx_aligned[name] = fx_by_currency[currency].reindex(adjusted[name].index).ffill().bfill()
    std_dev = calculate_variable_standard_deviation_for_risk_targeting_from_dict(
        adjusted_prices=adjusted, current_prices=underlying
    )
    names, weights, idm, raw_idm, vol_weight = idm_for(
        INSTRUMENTS, adjusted, underlying, fx_aligned, std_dev
    )
    INSTRUMENTS = {name: INSTRUMENTS[name] for name in names}
    print(
        "%s  instruments %d, vol weight %s, IDM %.3f (raw %.3f)"
        % (stamp(), len(names), "none" if vol_weight is None else "%.4f" % vol_weight, idm, raw_idm)
    )
    average_position = {}
    for name in names:
        spec = INSTRUMENTS[name]
        average_position[name] = calculate_position_series_given_variable_risk(
            capital=CAPITAL * idm * weights[name],
            risk_target_tau=RISK_TARGET,
            fx=fx_aligned[name],
            multiplier=spec["multiplier"],
            instrument_risk=std_dev[name],
        )
    kept_prices = {name: adjusted[name] for name in names}
    kept_risk = {name: std_dev[name] for name in names}
    normalised = calculate_normalised_price_dict(kept_prices, kept_risk)
    groupings = {}
    for name in names:
        groupings.setdefault(INSTRUMENTS[name]["group"], []).append(name)
    asset_prices = calculate_asset_class_price_dict(normalised, groupings)
    optimal = {}
    for name in names:
        asset_px = asset_prices[name].reindex(average_position[name].index).ffill()
        daily_vol = std_dev[name].daily_risk_price_terms().reindex(asset_px.index).ffill()
        parts = []
        for fast in FAST_SPANS:
            raw = ewmac(asset_px, fast_span=fast, slow_span=fast * 4) / daily_vol.replace(0, pd.NA)
            parts.append((raw * FORECAST_SCALAR[fast]).clip(-20, 20))
        forecast = (pd.concat(parts, axis=1).mean(axis=1) * FORECAST_DIVERSIFICATION_MULTIPLIER).clip(-20, 20)
        optimal[name] = forecast * average_position[name] / 10
    buffered = apply_buffering_to_position_dict(optimal, average_position)
    out = {}
    for name in names:
        out[name] = int(round(float(buffered[name].dropna().iloc[-1])))
    return out


def future_for_order(detail):
    # IB rejects the qualified last-trade date on these bonds. Use the real expiry.
    return Future(
        symbol=detail.contract.symbol,
        lastTradeDateOrContractMonth=detail.realExpirationDate,
        exchange=detail.contract.exchange,
        currency=detail.contract.currency,
        localSymbol=detail.contract.localSymbol,
    )


def front_detail(ib, spec):
    details = ib.reqContractDetails(
        ContFuture(spec["symbol"], spec["exchange"], currency=spec["currency"])
    )
    if not details:
        raise RuntimeError("no front contract for %s" % spec["symbol"])
    return details[0]


def detail_for_local(ib, local_symbol, exchange, currency):
    details = ib.reqContractDetails(
        Contract(secType="FUT", localSymbol=local_symbol, exchange=exchange, currency=currency)
    )
    if not details:
        raise RuntimeError("no contract details for %s" % local_symbol)
    return details[0]


def send_market(ib, contract, signed_qty):
    if signed_qty == 0:
        return
    action = "BUY" if signed_qty > 0 else "SELL"
    order = MarketOrder(action, abs(int(signed_qty)))
    order.account = ACCOUNT
    order.tif = "DAY"
    trade = ib.placeOrder(contract, order)
    for _ in range(30):
        ib.sleep(1)
        status = trade.orderStatus.status
        if status in ("Filled", "Cancelled", "Inactive", "ApiCancelled"):
            break
    print(
        "%s  order %s %s %s status=%s filled=%s avg=%s"
        % (
            stamp(),
            action,
            abs(int(signed_qty)),
            contract.localSymbol,
            trade.orderStatus.status,
            trade.orderStatus.filled,
            trade.orderStatus.avgFillPrice,
        )
    )
    if trade.orderStatus.status != "Filled":
        raise RuntimeError("%s order %s" % (contract.localSymbol, trade.orderStatus.status))


def align_positions(ib, targets):
    held = {}
    for name, spec in INSTRUMENTS.items():
        held[name] = [
            pos
            for pos in ib.positions()
            if pos.account == ACCOUNT
            and pos.contract.secType == "FUT"
            and pos.contract.symbol == spec["symbol"]
            and pos.position != 0
        ]
    for name, spec in INSTRUMENTS.items():
        detail = front_detail(ib, spec)
        front = future_for_order(detail)
        print(
            "%s  %s target=%s front=%s held=%s"
            % (
                stamp(),
                name,
                targets[name],
                front.localSymbol,
                [(pos.contract.localSymbol, pos.position) for pos in held[name]],
            )
        )
        for pos in held[name]:
            if pos.contract.localSymbol == front.localSymbol:
                continue
            old = future_for_order(
                detail_for_local(ib, pos.contract.localSymbol, spec["exchange"], spec["currency"])
            )
            send_market(ib, old, -int(pos.position))
        front_qty = sum(
            int(pos.position)
            for pos in held[name]
            if pos.contract.localSymbol == front.localSymbol
        )
        send_market(ib, front, targets[name] - front_qty)


def historical_closes(ib, contract):
    bars = ib.reqHistoricalData(
        contract,
        endDateTime="",
        durationStr="4 Y",
        barSizeSetting="1 day",
        whatToShow="TRADES",
        useRTH=False,
        formatDate=1,
    )
    if not bars:
        raise RuntimeError("no history for %s" % contract.localSymbol)
    frame = pd.DataFrame([{"date": bar.date, "close": bar.close} for bar in bars])
    frame["date"] = pd.to_datetime(frame["date"])
    return daily_last(frame.set_index("date")["close"])


def fx_history(ib, pair, invert):
    bars = ib.reqHistoricalData(
        Forex(pair),
        endDateTime="",
        durationStr="4 Y",
        barSizeSetting="1 day",
        whatToShow="MIDPOINT",
        useRTH=False,
        formatDate=1,
    )
    if not bars:
        raise RuntimeError("no FX history for %s" % pair)
    frame = pd.DataFrame([{"date": bar.date, "close": bar.close} for bar in bars])
    frame["date"] = pd.to_datetime(frame["date"])
    series = daily_last(frame.set_index("date")["close"])
    if invert:
        series = 1.0 / series
    return series


def trade_once():
    global INSTRUMENTS
    ib = IB()
    ib.connect(HOST, PORT, clientId=CLIENT_ID, timeout=20)
    try:
        live = {}
        ready = {}
        last_dates = []
        for name, spec in BOOK.items():
            try:
                contract = ContFuture(spec["symbol"], spec["exchange"], currency=spec["currency"])
                ib.qualifyContracts(contract)
                live[name] = historical_closes(ib, contract)
            except Exception as exc:
                print("%s  skip %s: %s" % (stamp(), name, exc))
                continue
            ready[name] = spec
            last_dates.append(live[name].index.max())
            print(
                "%s  %s %s -> %s last=%s"
                % (stamp(), name, live[name].index.min().date(), live[name].index.max().date(), live[name].iloc[-1])
            )
        if not ready:
            print("%s  no instruments, no orders" % stamp())
            return
        INSTRUMENTS = ready
        currencies = {spec["currency"].lower() for spec in ready.values()} - {"usd"}
        fx_by_currency = {}
        for currency in sorted(currencies):
            if currency in FX_DIRECT:
                fx_by_currency[currency] = fx_history(ib, FX_DIRECT[currency], invert=False)
            elif currency in FX_INVERT:
                fx_by_currency[currency] = fx_history(ib, FX_INVERT[currency], invert=True)
            else:
                print("%s  skip currency %s" % (stamp(), currency))
                INSTRUMENTS = {
                    name: spec
                    for name, spec in INSTRUMENTS.items()
                    if spec["currency"].lower() != currency
                }
        newest = max(last_dates)
        if newest < pd.Timestamp(datetime.now().date()) - pd.Timedelta(days=4):
            print("%s  prices end %s, no orders" % (stamp(), newest.date()))
            return
        adjusted = {}
        underlying = {}
        for name, spec in INSTRUMENTS.items():
            hist_adj, hist_und = load_pst(spec["pst"])
            adjusted[name], underlying[name] = extend_history(hist_adj, hist_und, live[name])
        targets = targets_from_prices(adjusted, underlying, fx_by_currency)
        held_names = [name for name, qty in targets.items() if qty != 0]
        print("%s  non-zero targets %d of %d" % (stamp(), len(held_names), len(targets)))
        print("%s  targets %s" % (stamp(), targets))
        align_positions(ib, targets)
    finally:
        ib.disconnect()


def main():
    global BOOK
    BOOK = load_jumbo_book()
    if not BOOK:
        print("%s  empty pool, stopped" % stamp())
        return
    print(
        "%s  strategy 18 live jumbo, port %s, account %s, capital %s, risk %.0f%%, every %s minutes"
        % (stamp(), PORT, ACCOUNT, f"{CAPITAL:,.0f}", RISK_TARGET * 100, INTERVAL_MINUTES)
    )
    while True:
        try:
            trade_once()
        except KeyboardInterrupt:
            print("%s  stopped" % stamp())
            return
        except Exception:
            print("%s  cycle failed" % stamp())
            traceback.print_exc()
        wake = datetime.now() + timedelta(minutes=INTERVAL_MINUTES)
        print("%s  next check %s" % (stamp(), wake.strftime("%Y-%m-%d %H:%M:%S")))
        try:
            time.sleep(INTERVAL_MINUTES * 60)
        except KeyboardInterrupt:
            print("%s  stopped" % stamp())
            return


if __name__ == "__main__":
    main()
