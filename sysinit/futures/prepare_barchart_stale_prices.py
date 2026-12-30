"""
Turn downloaded Barchart contract files into multiple and adjusted prices.

The stale jumbo markets already have hourly prices through March 2024.
Barchart files cover the contracts held then, so this script appends daily
rows after that date and rebuilds the adjusted series and roll calendar.
"""

import argparse
import datetime
import io
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

from syscore.dateutils import FUTURES_MONTH_LIST
from sysdata.csv.csv_adjusted_prices import csvFuturesAdjustedPricesData
from sysdata.csv.csv_multiple_prices import csvFuturesMultiplePricesData
from sysdata.csv.csv_roll_calendars import csvRollCalendarData
from sysdata.csv.csv_roll_parameters import csvRollParametersData
from sysinit.futures.download_barchart_stale import BARCHART_ROOT, INSTRUMENT_NAME
from sysobjects.adjusted_prices import futuresAdjustedPrices
from sysobjects.contract_dates_and_expiries import contractDate
from sysobjects.dict_of_futures_per_contract_prices import (
    dictFuturesContractFinalPrices,
)
from sysobjects.futures_per_contract_prices import futuresContractFinalPrices
from sysobjects.multiple_prices import futuresMultiplePrices
from sysobjects.roll_calendars import rollCalendar
from sysobjects.rolls import contractDateWithRollParameters

MONTH_NUMBER = dict(
    (letter, month) for month, letter in enumerate(FUTURES_MONTH_LIST, start=1)
)
MULTIPLE_COLUMNS = [
    "CARRY",
    "CARRY_CONTRACT",
    "PRICE",
    "PRICE_CONTRACT",
    "FORWARD",
    "FORWARD_CONTRACT",
]
CONTRACT_COLUMNS = ["CARRY_CONTRACT", "PRICE_CONTRACT", "FORWARD_CONTRACT"]
# Daily bars are stamped at 23:00 so they sort after the old hourly close.
DAILY_STAMP = pd.Timedelta(23, unit="h")
# A hole longer than a holiday run is the end of usable prices.
MAX_GAP_DAYS = 10


def datecode_from_barchart_symbol(symbol, root):
    """
    >>> datecode_from_barchart_symbol("AEJ24", "AE")
    '20240400'
    >>> datecode_from_barchart_symbol("I$K24", "I$")
    '20240500'
    """
    rest = symbol[len(root) :]
    month = MONTH_NUMBER[rest[0]]
    year = 2000 + int(rest[1:])
    return "%d%02d00" % (year, month)


def read_barchart_contract(path, datecode):
    frame = pd.read_csv(path)
    frame = frame[frame["Time"].astype(str).str.match(r"\d{4}-\d{2}-\d{2}")]
    if frame.empty:
        return None
    prices = pd.Series(
        pd.to_numeric(frame["Latest"], errors="coerce").values,
        index=pd.to_datetime(frame["Time"]),
        name=datecode,
    )
    prices = prices[~prices.index.duplicated(keep="last")].sort_index().dropna()
    if prices.empty:
        return None
    return futuresContractFinalPrices(prices)


def load_barchart_prices(instrument, barchart_dir, reference_price):
    root = BARCHART_ROOT[INSTRUMENT_NAME[instrument]]
    folder = Path(barchart_dir) / instrument
    prices = {}
    skipped = []
    for path in sorted(folder.glob("*.csv")):
        datecode = datecode_from_barchart_symbol(path.stem, root)
        series = read_barchart_contract(path, datecode)
        if series is None:
            continue
        median = float(series.median())
        if median < reference_price * 0.2 or median > reference_price * 5:
            skipped.append(path.stem)
            continue
        prices[datecode] = series
    if not prices:
        raise Exception("No Barchart prices for %s" % instrument)
    return dictFuturesContractFinalPrices(prices), skipped


def collapse_same_day_rolls(calendar):
    """Two rolls on one day cannot be stitched, so keep the later next contract."""
    if not calendar.index.has_duplicates:
        return calendar
    kept_rows = []
    kept_index = []
    row_number = 0
    while row_number < len(calendar):
        end = row_number
        while (
            end + 1 < len(calendar)
            and calendar.index[end + 1] == calendar.index[row_number]
        ):
            end += 1
        kept = calendar.iloc[row_number].copy()
        kept["next_contract"] = calendar.iloc[end]["next_contract"]
        kept_rows.append(kept)
        kept_index.append(calendar.index[row_number])
        row_number = end + 1
    collapsed = pd.DataFrame(kept_rows, index=pd.DatetimeIndex(kept_index))
    return rollCalendar(collapsed)


def calendar_from_prices(price_dict, roll_parameters):
    """Build rolls, then restart after a gap so one missing contract does not stop the series."""
    pieces = []
    remaining = price_dict
    last_date = None
    while len(remaining) > 1:
        try:
            calendar = rollCalendar.create_from_prices(remaining, roll_parameters)
        except Exception:
            break
        calendar = collapse_same_day_rolls(calendar)
        if len(calendar) == 0:
            break
        if last_date is not None:
            calendar = calendar[calendar.index > last_date]
            if len(calendar) == 0:
                break
        pieces.append(calendar)
        last_date = calendar.index[-1]
        last_next = str(int(calendar.iloc[-1].next_contract))
        later_keys = [key for key in remaining.keys() if key > last_next]
        price_end = max(series.index.max() for series in remaining.values())
        if last_date >= price_end - pd.Timedelta(40, unit="D"):
            break
        if len(later_keys) < 2:
            break
        remaining = dictFuturesContractFinalPrices(
            dict((key, remaining[key]) for key in later_keys)
        )
    if not pieces:
        raise Exception("Can't build a roll calendar")
    combined = pd.concat(pieces, axis=0)
    combined = combined[~combined.index.duplicated(keep="first")]
    return rollCalendar(combined.sort_index())


def contract_codes(roll_parameters, contract_code):
    held = contractDateWithRollParameters(contractDate(contract_code), roll_parameters)
    return held.next_held_contract().date_str, held.carry_contract().date_str


def first_contract_with_price_after(price_dict, after, not_before_code):
    found = []
    for code, series in price_dict.items():
        if code < not_before_code:
            continue
        later = series[series.index > after]
        if len(later):
            found.append(code)
    if not found:
        return None
    return sorted(found)[0]


def first_shared_date(price_dict, left_code, right_code, after):
    if left_code not in price_dict or right_code not in price_dict:
        return None
    left = price_dict[left_code]
    right = price_dict[right_code]
    shared = left.index.intersection(right.index)
    shared = shared[shared > after]
    if len(shared) == 0:
        return None
    return shared[0]


def calendar_row(current_contract, next_contract, carry_contract, when):
    return pd.DataFrame(
        dict(
            current_contract=str(current_contract),
            next_contract=str(next_contract),
            carry_contract=str(carry_contract),
        ),
        index=[when],
    )


def add_phantom_row(roll_calendar, price_dict, roll_parameters):
    final_row = roll_calendar.iloc[-1]
    final_dt = pd.Timestamp(final_row.name).to_pydatetime()
    if datetime.datetime.now() < final_dt:
        return roll_calendar
    current_code = str(int(final_row.next_contract))
    if current_code not in price_dict:
        return roll_calendar
    next_code, carry_code = contract_codes(roll_parameters, current_code)
    when = datetime.datetime.now() + datetime.timedelta(days=5)
    new_row = calendar_row(current_code, next_code, carry_code, when)
    return rollCalendar(pd.concat([roll_calendar, new_row], axis=0))


def calendar_for_splice(price_dict, roll_parameters, held_contract, last_old):
    """Keep the contract held at the old end, then follow rolls built from Barchart."""
    splice_start = last_old.normalize() - pd.Timedelta(1, unit="s")
    calendar = calendar_from_prices(price_dict, roll_parameters)
    start_contract = str(held_contract)
    note = ""
    held_prices = price_dict.get(start_contract)
    held_continues = held_prices is not None and held_prices.index.max() > splice_start
    if not held_continues:
        replacement = first_contract_with_price_after(
            price_dict, splice_start, start_contract
        )
        if replacement is None:
            raise Exception("No contract prices after %s" % last_old)
        note = "starts on %s because %s has no later Barchart price" % (
            replacement,
            start_contract,
        )
        start_contract = replacement

    next_contract, carry_contract = contract_codes(roll_parameters, start_contract)
    start = calendar_row(start_contract, next_contract, carry_contract, splice_start)
    leaving = calendar[calendar.current_contract.astype(str) == start_contract]
    pieces = [start]
    if len(leaving) and leaving.index.max() > splice_start:
        pieces.append(calendar[calendar.index > splice_start])
    else:
        roll_date = first_shared_date(
            price_dict, start_contract, next_contract, splice_start
        )
        if roll_date is None:
            note = (
                note + "; " if note else ""
            ) + "could not roll off %s" % start_contract
        else:
            pieces.append(
                calendar_row(start_contract, next_contract, carry_contract, roll_date)
            )
            pieces.append(calendar[calendar.index > roll_date])
    combined = pd.concat(pieces, axis=0)
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    combined = rollCalendar(combined)
    combined = add_phantom_row(combined, price_dict, roll_parameters)
    return combined, start_contract, note


def build_extension(instrument, barchart_dir, multiple_dir, roll_parameters):
    old = pd.read_csv(Path(multiple_dir) / ("%s.csv" % instrument))
    last_old = pd.to_datetime(old.DATETIME.iloc[-1])
    held = str(int(old.PRICE_CONTRACT.iloc[-1]))
    old_forward = old.FORWARD_CONTRACT.iloc[-1]
    reference_price = float(old.PRICE.iloc[-1])
    prices, skipped = load_barchart_prices(instrument, barchart_dir, reference_price)
    calendar, start_contract, note = calendar_for_splice(
        prices, roll_parameters, held, last_old
    )
    if skipped:
        skip_note = "skipped off-scale files %s" % ",".join(skipped)
        note = (note + "; " if note else "") + skip_note
    built = futuresMultiplePrices.create_from_raw_data(calendar, prices)
    stamps = built.index + DAILY_STAMP
    keep = stamps > last_old
    extension = built.loc[keep].copy()
    extension = extension[extension.PRICE.notna()]
    extension = _drop_after_long_gap(extension)
    if extension.empty:
        raise Exception("No new rows after %s" % last_old)
    extension.index = extension.index + DAILY_STAMP
    extension = extension.loc[:, MULTIPLE_COLUMNS]
    first_contract = str(int(extension.PRICE_CONTRACT.iloc[0]))
    continuous = first_contract == held or (
        pd.notna(old_forward) and first_contract == str(int(old_forward))
    )
    if first_contract != start_contract and not continuous:
        note = (note + "; " if note else "") + "first new contract %s" % first_contract
    return old, extension, continuous, note


def _drop_after_long_gap(extension):
    if len(extension) < 2:
        return extension
    gaps = extension.index.to_series().diff().dt.days
    long_gaps = gaps[gaps > MAX_GAP_DAYS]
    if long_gaps.empty:
        return extension
    return extension[extension.index < long_gaps.index[0]]


def append_multiple_prices(path, extension):
    lines = []
    for when, row in extension.iterrows():
        values = [when.strftime("%Y-%m-%d %H:%M:%S")]
        for column in MULTIPLE_COLUMNS:
            value = row[column]
            if column in CONTRACT_COLUMNS:
                values.append("" if pd.isna(value) else str(int(value)))
            elif pd.isna(value):
                values.append("")
            else:
                values.append(_format_price(value))
        lines.append(",".join(values))
    with open(path, "a") as handle:
        if path.stat().st_size and not _file_ends_with_newline(path):
            handle.write("\n")
        handle.write("\n".join(lines) + "\n")


def _format_price(value):
    return "%.10g" % float(value)


def _file_ends_with_newline(path):
    with open(path, "rb") as handle:
        handle.seek(-1, 2)
        return handle.read(1) == b"\n"


def rewrite_adjusted_prices(instrument, multiple, continuous, adjusted_data):
    if continuous:
        stitched = futuresAdjustedPrices.stitch_multiple_prices(
            futuresMultiplePrices(multiple), forward_fill=True
        )
        adjusted_data.add_adjusted_prices(instrument, stitched, ignore_duplication=True)
        return
    # A missing contract would make the Panama roll use the wrong forward price.
    old_adjusted = adjusted_data.get_adjusted_prices(instrument)
    last_old = old_adjusted.index[-1]
    new_multiple = multiple[multiple.index > last_old]
    new_adjusted = futuresAdjustedPrices.stitch_multiple_prices(
        futuresMultiplePrices(new_multiple), forward_fill=True
    )
    combined = pd.concat([old_adjusted, new_adjusted])
    adjusted_data.add_adjusted_prices(
        instrument, futuresAdjustedPrices(combined), ignore_duplication=True
    )


def prepare_one(
    instrument,
    barchart_dir,
    multiple_dir,
    roll_parameters,
    write,
):
    old, extension, continuous, note = build_extension(
        instrument, barchart_dir, multiple_dir, roll_parameters
    )
    result = dict(
        instrument=instrument,
        rows=len(extension),
        first=str(extension.index[0]),
        last=str(extension.index[-1]),
        contract=str(int(extension.PRICE_CONTRACT.iloc[-1])),
        continuous=continuous,
        note=note,
    )
    if not write:
        return result

    multiple_path = Path(multiple_dir) / ("%s.csv" % instrument)
    append_multiple_prices(multiple_path, extension)

    multiple_data = csvFuturesMultiplePricesData()
    combined = multiple_data.get_multiple_prices(instrument)
    rewrite_adjusted_prices(
        instrument, combined, continuous, csvFuturesAdjustedPricesData()
    )
    calendar = rollCalendar.back_out_from_multiple_prices(combined)
    csvRollCalendarData().add_roll_calendar(
        instrument, calendar, ignore_duplication=True
    )
    return result


def prepare_all(barchart_dir, multiple_dir, write, instruments=None):
    roll_parameters_data = csvRollParametersData()
    folders = sorted(
        path.name for path in Path(barchart_dir).iterdir() if path.is_dir()
    )
    if instruments:
        folders = [name for name in folders if name in instruments]
    built = []
    failed = []
    for instrument in folders:
        sink = io.StringIO()
        try:
            with redirect_stdout(sink):
                result = prepare_one(
                    instrument,
                    barchart_dir,
                    multiple_dir,
                    roll_parameters_data.get_roll_parameters(instrument),
                    write,
                )
            built.append(result)
            flag = "" if result["continuous"] else " GAP"
            extra = (" " + result["note"]) if result["note"] else ""
            print(
                "%s rows=%d last=%s%s%s"
                % (instrument, result["rows"], result["last"], flag, extra),
                flush=True,
            )
        except Exception as exc:
            failed.append((instrument, str(exc)))
            print("%s FAILED %s" % (instrument, exc), flush=True)
    print("built %d failed %d" % (len(built), len(failed)))
    return built, failed


def main():
    parser = argparse.ArgumentParser(
        description="Append Barchart prices to the stale jumbo markets"
    )
    parser.add_argument("--barchart", default="data/barchart")
    parser.add_argument("--multiple", default="data/futures/multiple_prices_csv")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("instruments", nargs="*")
    args = parser.parse_args()
    prepare_all(args.barchart, args.multiple, args.write, args.instruments or None)


if __name__ == "__main__":
    main()
