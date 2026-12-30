"""
Download the contract files that bring the stale jumbo markets forward.

Multiple prices for these markets stop in March 2024. Each contract month
from the last held contract through June 2027 is one Barchart file. Premier
accounts cap historical downloads, so --limit stops the session before that
cap. Markets with no confirmed Barchart root are listed and skipped.
"""

import argparse
import datetime
from pathlib import Path

import pandas as pd

from syscore.dateutils import FUTURES_MONTH_LIST
from sysinit.futures.download_barchart_vstoxx import (
    _credentials,
    _login,
    update_symbol,
)

# Last contract month to pull. June 2027 covers the forward leg after Dec 2026.
LAST_DATECODE = 20270600
DAILY_FILE_LIMIT = 250

# Confirmed on the Barchart quote page. The root is the symbol with the
# month letter and year removed.
BARCHART_ROOT = dict(
    AEX="AE",
    ALUMINIUM="AL",
    BBCOMM="AH",
    BONO="IZ",
    BRENT_LAST="QA",
    BTP3="IA",
    CHEESE="BJ",
    CRUDE_W_mini="QM",
    DJSTX_SMALL="PT",
    EU_BASIC="UJ",
    EU_DIV30="AQ",
    EU_HEALTH="YS",
    EU_OIL="UH",
    EU_TECH="UO",
    EU_UTILS="IE",
    EURO600="FY",
    GAS_US_mini="QG",
    GAS_LAST="HH",
    GBPEUR="RP",
    GOLD_micro="GR",
    JGB="TJ",
    NIKKEI="NP",
    NIKKEI400="OC",
    NOK="NR",
    R1000="TX",
    SEK="SK",
    TOPIX="TS",
    US3="ZE",
    V2X="DV",
    BRE="L6",
    CNH="I$",
    EU_AUTO="S5",
    EU_INSURE="DML",
    EU_TRAVEL="J3",
    FTSECHINAH="T3",
    FTSETAIWAN="T1",
    INR="U-",
    IRON="C0",
    MSCIASIA="L5",
    RUR="R6",
    SGD="R$",
)

# Jumbo names use hyphens. The root dict uses underscores so it can be a
# Python identifier.
INSTRUMENT_NAME = {key.replace("_", "-"): key for key in BARCHART_ROOT}
INSTRUMENT_NAME["BRENT-LAST"] = "BRENT_LAST"
INSTRUMENT_NAME["GAS-LAST"] = "GAS_LAST"
INSTRUMENT_NAME["CRUDE_W_mini"] = "CRUDE_W_mini"
INSTRUMENT_NAME["GAS_US_mini"] = "GAS_US_mini"
INSTRUMENT_NAME["GOLD_micro"] = "GOLD_micro"
INSTRUMENT_NAME["DJSTX-SMALL"] = "DJSTX_SMALL"
INSTRUMENT_NAME["EU-AUTO"] = "EU_AUTO"
INSTRUMENT_NAME["EU-INSURE"] = "EU_INSURE"
INSTRUMENT_NAME["EU-TRAVEL"] = "EU_TRAVEL"

# KOSDAQ is not on Barchart. KR10, KR3, and MUMMY codes did not open a
# contract page, so those four stay out of the download.
UNMAPPED = (
    "KOSDAQ",
    "KR10",
    "KR3",
    "MUMMY",
)


def barchart_contract_symbol(root, datecode):
    """
    >>> barchart_contract_symbol("DV", 20261200)
    'DVZ26'
    >>> barchart_contract_symbol("NP", 20260300)
    'NPH26'
    """
    year = int(datecode) // 10000
    month = (int(datecode) // 100) % 100
    if month < 1 or month > 12:
        raise ValueError("Bad contract month in %s" % datecode)
    return "%s%s%02d" % (root, FUTURES_MONTH_LIST[month - 1], year % 100)


def contract_datecodes(months, first_datecode, last_datecode):
    """
    >>> contract_datecodes([3, 6], 20240600, 20250300)
    [20240600, 20250300]
    """
    codes = []
    first_year = int(first_datecode) // 10000
    last_year = int(last_datecode) // 10000
    for year in range(first_year, last_year + 1):
        for month in months:
            datecode = year * 10000 + int(month) * 100
            if int(first_datecode) <= datecode <= int(last_datecode):
                codes.append(datecode)
    return codes


def _root_for(instrument):
    key = INSTRUMENT_NAME.get(instrument)
    if key is None:
        return None
    return BARCHART_ROOT[key]


def months_and_first_contract(multiple_prices_path):
    frame = pd.read_csv(
        multiple_prices_path,
        usecols=["DATETIME", "CARRY_CONTRACT", "PRICE_CONTRACT", "FORWARD_CONTRACT"],
    )
    frame["DATETIME"] = pd.to_datetime(frame["DATETIME"])
    recent = frame[frame["DATETIME"] >= "2022-01-01"]
    months = set()
    for column in ("CARRY_CONTRACT", "PRICE_CONTRACT", "FORWARD_CONTRACT"):
        values = recent[column].dropna().astype(int)
        months |= set((values // 100) % 100)
    months = sorted(month for month in months if 1 <= month <= 12)
    last = frame.iloc[-1]
    held = [
        int(last[column])
        for column in ("CARRY_CONTRACT", "PRICE_CONTRACT", "FORWARD_CONTRACT")
        if pd.notna(last[column])
    ]
    return months, min(held)


def planned_files(multiple_prices_dir, output_dir, last_datecode=LAST_DATECODE):
    """
    Return (symbol, instrument, destination) for files that are not on disk yet.
    """
    multiple_prices_dir = Path(multiple_prices_dir)
    output_dir = Path(output_dir)
    planned = []
    for path in sorted(multiple_prices_dir.glob("*.csv")):
        instrument = path.stem
        root = _root_for(instrument)
        if root is None:
            continue
        months, first = months_and_first_contract(path)
        for datecode in contract_datecodes(months, first, last_datecode):
            symbol = barchart_contract_symbol(root, datecode)
            destination = output_dir / instrument / ("%s.csv" % symbol)
            if destination.exists():
                continue
            planned.append((symbol, instrument, destination))
    return planned


def download_stale(
    multiple_prices_dir,
    output_dir,
    limit=DAILY_FILE_LIMIT,
    headless=True,
    storage_state="private/barchart_browser_state.json",
):
    from playwright.sync_api import sync_playwright

    planned = planned_files(multiple_prices_dir, output_dir)
    print("Planned %d files, daily cap %d" % (len(planned), int(limit)))
    if not planned:
        return []
    username, password = _credentials()
    end_date = datetime.date.today()
    storage_path = Path(storage_state) if storage_state else None
    saved = []
    with sync_playwright() as playwright:
        # Firefox gets through CloudFront. Chromium is answered with 403.
        browser = playwright.firefox.launch(headless=headless)
        context_args = {"accept_downloads": True}
        if storage_path is not None and storage_path.exists():
            context_args["storage_state"] = str(storage_path)
        context = browser.new_context(**context_args)
        page = context.new_page()
        _login(page, username, password)
        if storage_path is not None:
            storage_path.parent.mkdir(parents=True, exist_ok=True)
            context.storage_state(path=str(storage_path))
        attempts = 0
        for symbol, instrument, destination in planned:
            if len(saved) >= int(limit) or attempts >= int(limit):
                break
            attempts += 1
            instrument_dir = Path(output_dir) / instrument
            try:
                update_symbol(page, symbol, instrument_dir, end_date)
            except Exception as error:
                print("Failed %s: %s" % (symbol, error))
                body = page.inner_text("body").lower()
                if (
                    "exceed" in body
                    or "reached your" in body
                    or "no more download" in body
                ):
                    print("Stopping: Barchart daily download limit reached")
                    break
                continue
            if destination.exists():
                saved.append(destination)
        browser.close()
    print("Saved %d files this run" % len(saved))
    return saved


def main():
    parser = argparse.ArgumentParser(
        description="Download Barchart files for the stale jumbo markets"
    )
    parser.add_argument(
        "--prices",
        default="data/futures/multiple_prices_csv",
    )
    parser.add_argument("--output", default="data/barchart")
    parser.add_argument("--limit", type=int, default=DAILY_FILE_LIMIT)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    download_stale(
        args.prices,
        args.output,
        limit=args.limit,
        headless=not args.show,
    )


if __name__ == "__main__":
    main()
