"""
Keep the live strategy 18 futures position aligned with Interactive Brokers.

This is the four-market chapter 18 book, not the $50m jumbo backtest:
MES, ESTX50, ZN, and ZT. Capital is $81,871, risk target 20%, IDM 2,
equal weights. Forecasts are EWMAC 16, 32, and 64 on the asset-class
normalised price. The forecast is divided by the volatility of that
asset-class series (daily vol near 100), then scaled and capped. The
chapter function divides by the instrument price volatility instead, which
pins the bond forecasts at the cap.

Port 4001. Orders go to account U3205788 only. Leave this process running.
"""

import os
import sys
import time
import traceback
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")

import pandas as pd
from ib_insync import IB, ContFuture, Contract, Forex, Future, MarketOrder

from chapter1 import BUSINESS_DAYS_IN_YEAR
from chapter4 import (
    calculate_position_series_given_variable_risk_for_dict,
    calculate_variable_standard_deviation_for_risk_targeting_from_dict,
)
from chapter5 import ewmac
from chapter8 import apply_buffering_to_position_dict
from chapter11 import get_fdm
from chapter17 import calculate_normalised_price_dict
from chapter18 import calculate_asset_class_price_dict

PORT = 4001
ACCOUNT = "U3205788"
CAPITAL = 81871.0
CLIENT_ID = 18
INTERVAL_MINUTES = 60
HOST = "127.0.0.1"

PST = r"C:\Users\Anson\Documents\python workspace\pysystemtrade_ori\data\futures"
INSTRUMENTS = {
    "sp500": dict(symbol="MES", exchange="CME", currency="USD", multiplier=5, pst="SP500"),
    "eurostx": dict(symbol="ESTX50", exchange="EUREX", currency="EUR", multiplier=10, pst="EUROSTX"),
    "us10": dict(symbol="ZN", exchange="CBOT", currency="USD", multiplier=1000, pst="US10"),
    "us2": dict(symbol="ZT", exchange="CBOT", currency="USD", multiplier=2000, pst="US2"),
}
GROUPS = dict(bonds=["us2", "us10"], stocks=["sp500", "eurostx"])
SCALARS = {16: 4.1, 32: 2.79, 64: 1.91}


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


def targets_from_prices(adjusted, underlying, fx):
    fx_aligned = {}
    for name in INSTRUMENTS:
        if name == "eurostx":
            fx_aligned[name] = fx.reindex(adjusted[name].index).ffill().bfill()
        else:
            fx_aligned[name] = pd.Series(1.0, index=adjusted[name].index)
    std_dev = calculate_variable_standard_deviation_for_risk_targeting_from_dict(
        adjusted_prices=adjusted, current_prices=underlying
    )
    average_position = calculate_position_series_given_variable_risk_for_dict(
        capital=CAPITAL,
        risk_target_tau=0.2,
        idm=2.0,
        weights={name: 0.25 for name in INSTRUMENTS},
        std_dev_dict=std_dev,
        fx_series_dict=fx_aligned,
        multipliers={name: spec["multiplier"] for name, spec in INSTRUMENTS.items()},
    )
    normalised = calculate_normalised_price_dict(adjusted, std_dev)
    asset_prices = calculate_asset_class_price_dict(normalised, GROUPS)
    fdm = get_fdm(3)
    optimal = {}
    for name in INSTRUMENTS:
        asset_px = asset_prices[name].reindex(average_position[name].index).ffill()
        changes = asset_px.diff()
        daily_vol = changes.ewm(span=32).std()
        ten_year = daily_vol.rolling(BUSINESS_DAYS_IN_YEAR * 10, min_periods=1).mean()
        use_vol = (0.3 * ten_year + 0.7 * daily_vol).replace(0, pd.NA)
        parts = []
        for fast in (16, 32, 64):
            raw = ewmac(asset_px, fast_span=fast, slow_span=fast * 4) / use_vol
            parts.append((raw * SCALARS[fast]).clip(-20, 20))
        forecast = (pd.concat(parts, axis=1).mean(axis=1) * fdm).clip(-20, 20)
        optimal[name] = forecast * average_position[name] / 10
    buffered = apply_buffering_to_position_dict(optimal, average_position)
    out = {}
    for name in INSTRUMENTS:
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


def trade_once():
    ib = IB()
    ib.connect(HOST, PORT, clientId=CLIENT_ID, timeout=20)
    try:
        live = {}
        last_dates = []
        for name, spec in INSTRUMENTS.items():
            contract = ContFuture(spec["symbol"], spec["exchange"], currency=spec["currency"])
            ib.qualifyContracts(contract)
            live[name] = historical_closes(ib, contract)
            last_dates.append(live[name].index.max())
            print(
                "%s  %s %s -> %s last=%s"
                % (stamp(), name, live[name].index.min().date(), live[name].index.max().date(), live[name].iloc[-1])
            )
        fx_bars = ib.reqHistoricalData(
            Forex("EURUSD"),
            endDateTime="",
            durationStr="4 Y",
            barSizeSetting="1 day",
            whatToShow="MIDPOINT",
            useRTH=False,
            formatDate=1,
        )
        fx_frame = pd.DataFrame([{"date": bar.date, "close": bar.close} for bar in fx_bars])
        fx_frame["date"] = pd.to_datetime(fx_frame["date"])
        fx = daily_last(fx_frame.set_index("date")["close"])
        newest = max(last_dates)
        if newest < pd.Timestamp(datetime.now().date()) - pd.Timedelta(days=4):
            print("%s  prices end %s, no orders" % (stamp(), newest.date()))
            return
        adjusted = {}
        underlying = {}
        for name, spec in INSTRUMENTS.items():
            hist_adj, hist_und = load_pst(spec["pst"])
            adjusted[name], underlying[name] = extend_history(hist_adj, hist_und, live[name])
        targets = targets_from_prices(adjusted, underlying, fx)
        print("%s  targets %s" % (stamp(), targets))
        align_positions(ib, targets)
    finally:
        ib.disconnect()


def main():
    print(
        "%s  strategy 18 live, port %s, account %s, capital %s, every %s minutes"
        % (stamp(), PORT, ACCOUNT, f"{CAPITAL:,.0f}", INTERVAL_MINUTES)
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
