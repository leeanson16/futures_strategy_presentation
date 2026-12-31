"""
Keep the live Strat: Combined futures position aligned with Interactive Brokers.

The book is the 114-market portfolio: the 102 jumbo markets plus Euribor,
SONIA, Gilt, Canadian and Australian 10-year bonds, FTSE 100, Hang Seng,
SPI 200, Sugar No. 11, Cotton No. 2, MSCI EM, and Dutch TTF gas. A market
stays only when four contracts fit this account at a one-fifth weight, an
instrument diversification multiplier of 2.5, and a 20% risk target, and when
a carry file exists. Markets that pass keep the handcraft groups, the 5.4%
volatility class weight, and the Strat: Combined equal mix of carry smoothed
over 5, 20, 60, and 120 days and EWMAC 16, 32, and 64, times 1.29, capped at
+/-20, then a 10% buffer. The multiplier is 1/sqrt(w'Cw), capped at 2.5.

Capital is the live account, $81,871, and the risk target is 20%. Port 4001.
Orders go to account U3205788 only. Leave this process running.
A daily bar is used only after that contract's trading session has ended.
Positions are updated after that bar ends.
"""

import os
import re
import sys
import time
import traceback
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "private/portfolio_risk"))
os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from ib_insync import IB, ContFuture, Contract, Forex, Future

from variable_risk import (
    calculate_perc_returns,
    calculate_position_series_given_variable_risk,
    standardDeviation,
)
from portfolio_risk import (
    calculate_variable_standard_deviation_for_risk_targeting_from_dict,
    minimum_capital_for_sub_strategy,
)
from static_instrument_selection import div_multiplier_from_np
from buffering import apply_buffering_to_position_dict
from combined import calculate_combined_forecast, get_fdm
import run_jumbo_grouped_handcraft as grouped
import run_jumbo_handcraft as base
from sysbrokers.IB.ib_connection import connectionIB
from sysdata.data_blob import dataBlob
from sysexecution.algos.algo_original_best import algoOriginalBest
from sysexecution.orders.contract_orders import best_order_type, contractOrder
from sysexecution.orders.named_order_objects import missing_order

PORT = 4001
ACCOUNT = "U3205788"
CAPITAL = 81871.0
RISK_TARGET = 0.2
CLIENT_ID = 11
INTERVAL_MINUTES = 60
BAR_SETTLE_SECONDS = 60
HOST = "127.0.0.1"
MIN_ROWS = 60
# Chapter 4 opening test: four contracts in a one-fifth slot.
APPROX_INSTRUMENTS = 5
APPROX_IDM = 2.5
JUMBO_FX = os.path.join(ROOT, "private", "jumbo_data", "fx")
JUMBO_PRICES = os.path.join(ROOT, "private", "jumbo_data", "prices")
MARKET_PRICES = os.path.join(ROOT, "private", "market_data", "prices")
PORTFOLIO_COSTS = os.path.join(ROOT, "private", "my_portfolio", "costs.csv")

PST = r"C:\Users\Anson\Documents\python workspace\pysystemtrade_ori\data\futures"
APPENDIX = os.path.join(ROOT, "private/portfolio_risk/jumbo_instruments.csv")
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
FX_DIRECT = {"eur": "EURUSD", "gbp": "GBPUSD", "aud": "AUDUSD"}
FX_INVERT = {
    "jpy": "USDJPY",
    "krw": "USDKRW",
    "chf": "USDCHF",
    "sgd": "USDSGD",
    "cnh": "USDCNH",
    "cad": "USDCAD",
    "hkd": "USDHKD",
}
# The 12 markets added to the jumbo book. Symbols and exchanges are the IB contracts.
ADDED_MARKETS = {
    "euribor": dict(symbol="I", exchange="ICEEU", group="Bonds and interest rates", subgroup="Short-term interest rates"),
    "sonia3": dict(symbol="SONIA.N", exchange="ICEEU", trading_class="SO3", group="Bonds and interest rates", subgroup="Short-term interest rates"),
    "gilt": dict(symbol="R", exchange="ICEEU", group="Bonds and interest rates", subgroup="Europe government"),
    "cad10": dict(symbol="CGB", exchange="CDE", group="Bonds and interest rates", subgroup="North America government"),
    "aus10": dict(symbol="XT", exchange="SNFE", group="Bonds and interest rates", subgroup="Asia government"),
    "ftse100": dict(symbol="Z", exchange="ICEEU", group="Equity", subgroup="Europe indexes"),
    "hang": dict(symbol="HSI", exchange="HKFE", group="Equity", subgroup="Asia indexes"),
    "spi200": dict(symbol="SPI", exchange="SNFE", group="Equity", subgroup="Asia indexes"),
    "sugar11": dict(symbol="SB", exchange="NYBOT", group="Agricultural", subgroup="Softs"),
    "cotton2": dict(symbol="CT", exchange="NYBOT", group="Agricultural", subgroup="Softs"),
    "msciem": dict(symbol="M1EF", exchange="EUREX", group="Equity", subgroup="Asia indexes"),
    "gas_nl": dict(symbol="TFM", exchange="ENDEX", group="Energies", subgroup="Natural gas"),
}
RULE_SPEC = [
    dict(function="carry", span=5),
    dict(function="carry", span=20),
    dict(function="carry", span=60),
    dict(function="carry", span=120),
    dict(function="ewmac", fast_span=16),
    dict(function="ewmac", fast_span=32),
    dict(function="ewmac", fast_span=64),
]
FORECAST_DIVERSIFICATION_MULTIPLIER = get_fdm(len(RULE_SPEC))

INSTRUMENTS = {}
BOOK = {}
NEXT_ORDER_ID = 1
UPDATED_BARS = {}
BAR_STATE = {}
DETAILS = {}
FX_DETAILS = {}


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


HONG_KONG = ZoneInfo("Asia/Hong_Kong")
IB_ZONES = {
    "MET": "Europe/Berlin",
    "US/Central": "America/Chicago",
    "US/Eastern": "America/New_York",
    "Japan": "Asia/Tokyo",
    "Hongkong": "Asia/Hong_Kong",
    "GB-Eire": "Europe/London",
    "Australia/NSW": "Australia/Sydney",
}
SESSION_PIECE = re.compile(r"^(?:(\d{8}):)?(\d{4})-(?:(\d{8}):)?(\d{4})$")


def exchange_zone(time_zone_id):
    name = IB_ZONES.get(time_zone_id, time_zone_id or "UTC")
    return ZoneInfo(name)


def parse_ib_sessions(trading_hours, time_zone_id):
    # IB hours look like 20261223:1700-20261224:1600 or 20261223:0830-1320.
    tz = exchange_zone(time_zone_id)
    sessions = []
    if not trading_hours:
        return sessions
    for chunk in str(trading_hours).split(";"):
        chunk = chunk.strip()
        if len(chunk) < 9 or chunk[8] != ":" or chunk.endswith("CLOSED"):
            continue
        day = chunk[:8]
        for piece in chunk[9:].split(","):
            match = SESSION_PIECE.match(piece)
            if match is None:
                continue
            start_day, start_hm, end_day, end_hm = match.groups()
            start_day = start_day or day
            end_day = end_day or start_day
            start = datetime.strptime(start_day + start_hm, "%Y%m%d%H%M").replace(tzinfo=tz)
            end = datetime.strptime(end_day + end_hm, "%Y%m%d%H%M").replace(tzinfo=tz)
            if end <= start:
                end = end + timedelta(days=1)
            sessions.append((start, end))
    return sessions


def bar_session_end(sessions, bar_date, time_zone_id):
    # A futures daily bar is dated on the day its session ends.
    tz = exchange_zone(time_zone_id)
    day = pd.Timestamp(bar_date).date()
    ends = [end for _start, end in sessions if end.astimezone(tz).date() == day]
    if not ends:
        return None
    return max(ends)


def completed_daily_closes(series, detail, label):
    # Drop the latest daily bar until IB's session end for that bar has passed.
    time_zone_id = getattr(detail, "timeZoneId", "") or ""
    sessions = parse_ib_sessions(getattr(detail, "tradingHours", ""), time_zone_id)
    if not sessions:
        raise RuntimeError("no trading hours for %s" % label)
    tz = exchange_zone(time_zone_id)
    now = datetime.now(tz)
    kept = []
    dropped = None
    for bar_date, value in series.items():
        end = bar_session_end(sessions, bar_date, time_zone_id)
        if end is None:
            if pd.Timestamp(bar_date).date() < now.date():
                kept.append((bar_date, value))
            else:
                dropped = (bar_date, None)
            continue
        if now >= end:
            kept.append((bar_date, value))
        else:
            dropped = (bar_date, end)
    if not kept:
        raise RuntimeError("no completed daily bar for %s" % label)
    completed = pd.Series(
        [value for _bar_date, value in kept],
        index=pd.DatetimeIndex([bar_date for bar_date, _value in kept]),
    )
    last_date = completed.index.max()
    last_end = bar_session_end(sessions, last_date, time_zone_id)
    BAR_STATE[label] = {
        "detail": detail,
        "dropped": None if dropped is None else pd.Timestamp(dropped[0]),
        "last_date": last_date,
        "time_zone_id": time_zone_id,
    }
    if dropped is None:
        print(
            "%s  %s daily bar %s ended %s"
            % (stamp(), label, last_date.date(), format_bar_end(last_end, time_zone_id))
        )
    else:
        print(
            "%s  %s daily bar %s still open until %s, using %s"
            % (
                stamp(),
                label,
                pd.Timestamp(dropped[0]).date(),
                format_bar_end(dropped[1], time_zone_id),
                last_date.date(),
            )
        )
    return completed


def format_bar_end(end, time_zone_id):
    if end is None:
        return "unknown"
    local = end.astimezone(exchange_zone(time_zone_id))
    hong_kong = end.astimezone(HONG_KONG)
    return "%s %s (%s Hong Kong)" % (
        local.strftime("%Y-%m-%d %H:%M"),
        time_zone_id or "UTC",
        hong_kong.strftime("%Y-%m-%d %H:%M"),
    )


def sessions_of(detail):
    time_zone_id = getattr(detail, "timeZoneId", "") or ""
    return parse_ib_sessions(getattr(detail, "tradingHours", ""), time_zone_id), time_zone_id


def market_open(detail):
    sessions, time_zone_id = sessions_of(detail)
    now = datetime.now(exchange_zone(time_zone_id))
    return any(start <= now < end for start, end in sessions)


def next_session_start(detail):
    sessions, time_zone_id = sessions_of(detail)
    now = datetime.now(exchange_zone(time_zone_id))
    starts = [start for start, _end in sessions if start > now]
    if not starts:
        return None
    return min(starts)


def next_session_end(detail):
    sessions, time_zone_id = sessions_of(detail)
    now = datetime.now(exchange_zone(time_zone_id))
    ends = [end for _start, end in sessions if end > now]
    if not ends:
        return None
    return min(ends)


def session_end_on(detail, bar_date):
    sessions, time_zone_id = sessions_of(detail)
    return bar_session_end(sessions, bar_date, time_zone_id)


def fx_pair_for(currency):
    if currency in FX_DIRECT:
        return FX_DIRECT[currency]
    if currency in FX_INVERT:
        return FX_INVERT[currency]
    return None


def fx_bar_complete(currency):
    pair = fx_pair_for(currency)
    if pair is None or pair not in BAR_STATE:
        return False
    return BAR_STATE[pair]["dropped"] is None


def contract_details(ib, contract):
    details = ib.reqContractDetails(contract)
    if not details:
        raise RuntimeError("no contract details for %s" % contract)
    return details[0]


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


def load_history(spec):
    if spec.get("price_file"):
        frame = pd.read_csv(spec["price_file"])
        frame.index = pd.to_datetime(frame["index"], format="mixed")
        frame = frame.sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
        return daily_last(frame["adjusted"]), daily_last(frame["underlying"])
    return load_pst(spec["pst"])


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
    adjusted, underlying = load_history(spec)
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
    # The 114-market portfolio, then the opening capital test.
    appendix = pd.read_csv(APPENDIX).set_index("market_code")
    mapping_path = base.MAPPING
    if not os.path.exists(mapping_path):
        mapping_path = os.path.join(ROOT, "private/jumbo_data/meta/mapping_jumbo_to_pst.csv")
    mapping = pd.read_csv(mapping_path)
    book = {}
    skipped = []
    for _, row in mapping.iterrows():
        stub = row.stub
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
        if carry_path(stub) is None:
            skipped.append((stub, "no carry file"))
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
    costs = pd.read_csv(PORTFOLIO_COSTS).set_index("instrument")
    for stub, added in ADDED_MARKETS.items():
        price_file = os.path.join(MARKET_PRICES, "%s.csv" % stub)
        if not os.path.exists(price_file):
            skipped.append((stub, "no price file"))
            continue
        if carry_path(stub) is None:
            skipped.append((stub, "no carry file"))
            continue
        row = costs.loc[stub]
        spec = dict(
            symbol=added["symbol"],
            exchange=added["exchange"],
            currency=str(row.currency).upper(),
            multiplier=float(row.multiplier),
            price_file=price_file,
            group=added["group"],
            subgroup=added["subgroup"],
        )
        if added.get("trading_class"):
            spec["trading_class"] = added["trading_class"]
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


def carry_path(stub):
    if stub in base.SHIPPED_SUBSTITUTES:
        stem = base.SHIPPED_SUBSTITUTES[stub][0].replace(".csv", "")
        shipped = os.path.join(ROOT, "%s_carry.csv" % stem)
        if os.path.exists(shipped):
            return shipped
    jumbo = os.path.join(JUMBO_PRICES, "%s_carry.csv" % stub)
    if os.path.exists(jumbo):
        return jumbo
    added = os.path.join(MARKET_PRICES, "%s_carry.csv" % stub)
    if os.path.exists(added):
        return added
    return None


def read_carry(stub):
    path = carry_path(stub)
    if path is None:
        return None
    frame = pd.read_csv(path)
    frame.index = pd.to_datetime(frame["index"], format="mixed")
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame.index = frame.index.normalize()
    needed = ["PRICE", "CARRY", "PRICE_CONTRACT", "CARRY_CONTRACT"]
    if any(column not in frame.columns for column in needed):
        return None
    return frame[needed]


def month_index(contract_id):
    contract_id = int(contract_id)
    return (contract_id // 10000) * 12 + ((contract_id // 100) % 100)


def add_months(contract_id, months):
    total = month_index(contract_id) - 1 + int(months)
    year, month0 = divmod(total, 12)
    return year * 10000 + (month0 + 1) * 100


def roll_step(series):
    values = pd.to_numeric(series, errors="coerce").dropna().astype(int)
    changed = values[values.ne(values.shift())]
    if len(changed) < 2:
        return 1
    step = month_index(changed.iloc[-1]) - month_index(changed.iloc[-2])
    return step if step != 0 else 1


def typical_roll_gap(carry):
    contracts = pd.to_numeric(carry["PRICE_CONTRACT"], errors="coerce")
    dates = carry.index[contracts.notna() & contracts.ne(contracts.shift())]
    if len(dates) < 3:
        return 30
    gaps = pd.Series(dates).diff().dt.days.dropna()
    return max(1, int(gaps.tail(6).median()))


def contract_month(contract_id):
    return "%06d" % (int(contract_id) // 100)


def continuous_future(spec):
    contract = ContFuture(spec["symbol"], spec["exchange"], currency=spec["currency"])
    if spec.get("trading_class"):
        contract.tradingClass = spec["trading_class"]
    return contract


def month_future(spec, contract_id):
    contract = Future(
        symbol=spec["symbol"],
        lastTradeDateOrContractMonth=contract_month(contract_id),
        exchange=spec["exchange"],
        currency=spec["currency"],
    )
    if spec.get("trading_class"):
        contract.tradingClass = spec["trading_class"]
    return contract


def contract_expiry(ib, spec, contract_id):
    detail = contract_details(ib, month_future(spec, contract_id))
    raw = detail.realExpirationDate or detail.contract.lastTradeDateOrContractMonth
    return pd.Timestamp(str(raw)[:8])


def contract_closes(ib, spec, contract_id, detail):
    contract = month_future(spec, contract_id)
    ib.qualifyContracts(contract)
    bars = ib.reqHistoricalData(
        contract,
        endDateTime="",
        durationStr="1 Y",
        barSizeSetting="1 day",
        whatToShow="TRADES",
        useRTH=False,
        formatDate=1,
    )
    if not bars:
        raise RuntimeError("no history for %s %s" % (spec["symbol"], contract_month(contract_id)))
    frame = pd.DataFrame([{"date": bar.date, "close": bar.close} for bar in bars])
    frame["date"] = pd.to_datetime(frame["date"])
    return completed_daily_closes(daily_last(frame.set_index("date")["close"]), detail, "%s %s" % (spec["symbol"], contract_month(contract_id)))


def live_carry(ib, name, spec, detail):
    # Keep the jumbo carry history, then fill later completed days from the two contracts.
    carry = read_carry(name)
    if carry is None or carry.dropna(how="all").empty:
        raise RuntimeError("no carry file")
    usable = carry.dropna(subset=["PRICE_CONTRACT", "CARRY_CONTRACT"])
    if usable.empty:
        raise RuntimeError("no carry contracts")
    price_id = int(usable["PRICE_CONTRACT"].iloc[-1])
    carry_id = int(usable["CARRY_CONTRACT"].iloc[-1])
    price_step = roll_step(carry["PRICE_CONTRACT"])
    carry_step = roll_step(carry["CARRY_CONTRACT"])
    gap = typical_roll_gap(carry)
    contracts = pd.to_numeric(carry["PRICE_CONTRACT"], errors="coerce")
    roll_dates = carry.index[contracts.notna() & contracts.ne(contracts.shift())]
    last_roll = roll_dates[-1] if len(roll_dates) else usable.index[-1]
    start = usable.index[-1]
    rows = []
    price_closes = contract_closes(ib, spec, price_id, detail)
    carry_closes = contract_closes(ib, spec, carry_id, detail)
    try:
        price_expiry = contract_expiry(ib, spec, price_id)
        carry_expiry = contract_expiry(ib, spec, carry_id)
    except Exception:
        price_expiry = None
        carry_expiry = None
    # Fill completed days after the carry file. Roll when the usual gap has passed or a contract has expired.
    probe = start
    end = pd.Timestamp(datetime.now().date())
    while probe < end:
        probe = probe + pd.Timedelta(days=1)
        rolled = False
        while probe >= last_roll + pd.Timedelta(days=gap):
            price_id = add_months(price_id, price_step)
            carry_id = add_months(carry_id, carry_step)
            last_roll = last_roll + pd.Timedelta(days=gap)
            rolled = True
        if rolled:
            price_closes = contract_closes(ib, spec, price_id, detail)
            carry_closes = contract_closes(ib, spec, carry_id, detail)
            try:
                price_expiry = contract_expiry(ib, spec, price_id)
                carry_expiry = contract_expiry(ib, spec, carry_id)
            except Exception:
                price_expiry = None
                carry_expiry = None
        elif (price_expiry is not None and probe >= price_expiry) or (
            carry_expiry is not None and probe >= carry_expiry
        ):
            price_id = add_months(price_id, price_step)
            carry_id = add_months(carry_id, carry_step)
            last_roll = probe
            price_closes = contract_closes(ib, spec, price_id, detail)
            carry_closes = contract_closes(ib, spec, carry_id, detail)
            try:
                price_expiry = contract_expiry(ib, spec, price_id)
                carry_expiry = contract_expiry(ib, spec, carry_id)
            except Exception:
                price_expiry = None
                carry_expiry = None
        if probe not in price_closes.index:
            continue
        price = float(price_closes.loc[probe])
        carry_px = float(carry_closes.loc[probe]) if probe in carry_closes.index else pd.NA
        rows.append(
            {
                "date": probe,
                "PRICE": price,
                "CARRY": carry_px,
                "PRICE_CONTRACT": price_id,
                "CARRY_CONTRACT": carry_id,
            }
        )
    if rows:
        extra = pd.DataFrame(rows).set_index("date")
        carry = pd.concat([carry, extra])
        carry = carry[~carry.index.duplicated(keep="last")].sort_index()
    print(
        "%s  %s carry %s -> %s price=%s carry=%s"
        % (
            stamp(),
            name,
            carry.index.min().date(),
            carry.index.max().date(),
            int(carry["PRICE_CONTRACT"].dropna().iloc[-1]),
            int(carry["CARRY_CONTRACT"].dropna().iloc[-1]),
        )
    )
    return carry


def targets_from_prices(adjusted, underlying, fx_by_currency, carry):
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
    optimal = {}
    for name in names:
        carry_price = carry[name].reindex(adjusted[name].index)
        forecast = calculate_combined_forecast(
            stdev_ann_perc=std_dev[name],
            carry_price=carry_price,
            adjusted_price=adjusted[name],
            rule_spec=RULE_SPEC,
        )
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
        continuous_future(spec)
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


# Live book names that are not the pysystemtrade instrument codes.
EXECUTION_CODES = {
    "euribor": "EURIBOR-ICE",
    "sonia3": "SONIA3",
    "gilt": "GILT",
    "cad10": "CAD10",
    "aus10": "AUS10",
    "ftse100": "FTSE100",
    "hang": "HANG",
    "spi200": "SPI200",
    "sugar11": "SUGAR11",
    "cotton2": "COTTON2",
    "msciem": "MSCIEM",
    "gas_nl": "GAS_NL",
}


def execution_instrument(name):
    spec = INSTRUMENTS[name]
    if "pst" in spec:
        return spec["pst"]
    return EXECUTION_CODES[name]


def open_execution():
    # A separate client id keeps this connection apart from the price connection.
    connection = connectionIB(
        CLIENT_ID + 100,
        ib_ipaddress=HOST,
        ib_port=PORT,
        account=ACCOUNT,
    )
    return dataBlob(ib_conn=connection), connection


def send_market(data, name, contract, signed_qty):
    global NEXT_ORDER_ID
    if signed_qty == 0:
        return
    instrument = execution_instrument(name)
    contract_date = str(contract.lastTradeDateOrContractMonth)
    remaining = int(signed_qty)
    # Original best trades one contract at a time, so keep going until the remainder is filled.
    for _ in range(abs(remaining) + 2):
        if remaining == 0:
            return
        # The execution algo prints the broker order, and that print needs integer ids.
        order_id = NEXT_ORDER_ID
        NEXT_ORDER_ID += 1
        order = contractOrder(
            "combined",
            instrument,
            contract_date,
            remaining,
            order_type=best_order_type,
            order_id=order_id,
            parent=order_id,
        )
        algo = algoOriginalBest(data, order)
        placed = algo.submit_trade()
        if placed is missing_order:
            raise RuntimeError("%s order was not submitted" % contract.localSymbol)
        placed = algo.manage_trade(placed)
        filled = int(placed.order.fill[0])
        print(
            "%s  order %s %s %s filled=%s remaining=%s"
            % (
                stamp(),
                instrument,
                contract.localSymbol,
                remaining,
                filled,
                remaining - filled,
            )
        )
        if filled == 0 or abs(remaining - filled) >= abs(remaining):
            raise RuntimeError("%s order filled %s" % (contract.localSymbol, filled))
        remaining -= filled
    if remaining != 0:
        raise RuntimeError("%s order still has %s left" % (contract.localSymbol, remaining))


def align_positions(ib, targets, names=None):
    if names is None:
        names = list(INSTRUMENTS)
    held = {}
    for name in names:
        spec = INSTRUMENTS[name]
        held[name] = [
            pos
            for pos in ib.positions()
            if pos.account == ACCOUNT
            and pos.contract.secType == "FUT"
            and pos.contract.symbol == spec["symbol"]
            and pos.position != 0
        ]
    data, connection = open_execution()
    try:
        for name in names:
            spec = INSTRUMENTS[name]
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
                send_market(data, name, old, -int(pos.position))
            front_qty = sum(
                int(pos.position)
                for pos in held[name]
                if pos.contract.localSymbol == front.localSymbol
            )
            send_market(data, name, front, targets[name] - front_qty)
    finally:
        connection.close_connection()


def historical_closes(ib, contract, detail, label):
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
    return completed_daily_closes(daily_last(frame.set_index("date")["close"]), detail, label)


def fx_history(ib, pair, invert):
    contract = Forex(pair)
    detail = contract_details(ib, contract)
    FX_DETAILS[pair] = detail
    bars = ib.reqHistoricalData(
        contract,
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
    series = completed_daily_closes(daily_last(frame.set_index("date")["close"]), detail, pair)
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
        DETAILS.clear()
        FX_DETAILS.clear()
        for name, spec in BOOK.items():
            try:
                contract = continuous_future(spec)
                ib.qualifyContracts(contract)
                detail = contract_details(ib, contract)
                DETAILS[name] = detail
                live[name] = historical_closes(ib, contract, detail, name)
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
            return next_position_wake([])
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
            return next_position_wake([])
        update_names = []
        deferred = []
        for name, spec in INSTRUMENTS.items():
            bar_date = live[name].index.max()
            previous = UPDATED_BARS.get(name)
            if previous is not None and bar_date <= previous:
                continue
            currency = spec["currency"].lower()
            if currency != "usd" and not fx_bar_complete(currency):
                print("%s  %s waits for the %s daily bar" % (stamp(), name, currency))
                continue
            if not market_open(DETAILS[name]):
                reopen = next_session_start(DETAILS[name])
                if reopen is not None:
                    deferred.append(reopen)
                print(
                    "%s  %s daily bar %s has ended, market closed, position update at the next open"
                    % (stamp(), name, bar_date.date())
                )
                continue
            update_names.append(name)
        if not update_names:
            print("%s  no position update" % stamp())
            return next_position_wake(deferred)
        adjusted = {}
        underlying = {}
        carry = {}
        for name, spec in INSTRUMENTS.items():
            hist_adj, hist_und = load_history(spec)
            adjusted[name], underlying[name] = extend_history(hist_adj, hist_und, live[name])
            try:
                carry[name] = live_carry(ib, name, spec, DETAILS[name])
            except Exception as exc:
                print("%s  skip %s carry: %s" % (stamp(), name, exc))
        missing = [name for name in INSTRUMENTS if name not in carry]
        for name in missing:
            INSTRUMENTS.pop(name)
            adjusted.pop(name, None)
            underlying.pop(name, None)
        update_names = [name for name in update_names if name in INSTRUMENTS]
        if not update_names:
            print("%s  no position update" % stamp())
            return next_position_wake(deferred)
        targets = targets_from_prices(adjusted, underlying, fx_by_currency, carry)
        update_names = [name for name in update_names if name in targets]
        held_names = [name for name, qty in targets.items() if qty != 0]
        print("%s  non-zero targets %d of %d" % (stamp(), len(held_names), len(targets)))
        print("%s  targets %s" % (stamp(), targets))
        print("%s  position update %s" % (stamp(), update_names))
        align_positions(ib, targets, update_names)
        for name in update_names:
            UPDATED_BARS[name] = live[name].index.max()
        return next_position_wake(deferred)
    finally:
        ib.disconnect()


def next_position_wake(deferred):
    # Wake just after the next daily bar ends, or at the next open if an order is waiting.
    wakes = []
    for detail in list(DETAILS.values()) + list(FX_DETAILS.values()):
        end = next_session_end(detail)
        if end is not None:
            wakes.append(end + timedelta(seconds=BAR_SETTLE_SECONDS))
    wakes.extend(deferred)
    if not wakes:
        return None
    return min(wakes)


def main():
    global BOOK
    BOOK = load_jumbo_book()
    if not BOOK:
        print("%s  empty pool, stopped" % stamp())
        return
    print(
        "%s  Strat: Combined live 114 book, port %s, account %s, capital %s, risk %.0f%%, positions update when daily bars end"
        % (stamp(), PORT, ACCOUNT, f"{CAPITAL:,.0f}", RISK_TARGET * 100)
    )
    while True:
        wake = None
        try:
            wake = trade_once()
        except KeyboardInterrupt:
            print("%s  stopped" % stamp())
            return
        except Exception:
            print("%s  cycle failed" % stamp())
            traceback.print_exc()
        if wake is None:
            wake = datetime.now() + timedelta(minutes=INTERVAL_MINUTES)
            print("%s  next retry %s" % (stamp(), wake.strftime("%Y-%m-%d %H:%M:%S")))
            pause = INTERVAL_MINUTES * 60
        else:
            local = wake.astimezone(HONG_KONG)
            print(
                "%s  next position update %s Hong Kong"
                % (stamp(), local.strftime("%Y-%m-%d %H:%M:%S"))
            )
            pause = (wake - datetime.now(wake.tzinfo)).total_seconds()
        try:
            if pause > 0:
                time.sleep(pause)
        except KeyboardInterrupt:
            print("%s  stopped" % stamp())
            return


if __name__ == "__main__":
    main()
