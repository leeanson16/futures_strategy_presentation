"""
Download daily VSTOXX futures from the Barchart historical-download page.

The contract symbol is the only part of the URL that changes:

    https://www.barchart.com/futures/quotes/DVZ26/historical-download

Barchart serves that page to a logged-in Premier browser session, so this
opens the page, selects Daily, ticks Total Volume and Open Interest, and
saves the CSV. Credentials come from the environment, or from
private/barchart_config.md when those variables are unset:

    export BARCHART_USERNAME=you@example.com
    export BARCHART_PASSWORD=...
    python -m playwright install chromium
    python sysinit/futures/download_barchart_vstoxx.py DVZ26 DVH27

With no symbols, it builds every VSTOXX month from --from-year through
--to-year. An existing file is updated from the day after its last row.
Premier accounts have a daily download cap, so keep the year range narrow.
"""

import argparse
import datetime
import os
import re
from pathlib import Path

import pandas as pd

from syscore.dateutils import FUTURES_MONTH_LIST

BARCHART_HOME = "https://www.barchart.com/"
VSTOXX_ROOT = "DV"
DATE_COLUMN = "Time"


def historical_download_url(symbol):
    """
    >>> historical_download_url("DVZ26")
    'https://www.barchart.com/futures/quotes/DVZ26/historical-download'
    """
    return "%sfutures/quotes/%s/historical-download" % (BARCHART_HOME, symbol)


def vstoxx_symbol(year, month_letter):
    """
    >>> vstoxx_symbol(2026, "Z")
    'DVZ26'
    >>> vstoxx_symbol(2026, "z")
    'DVZ26'
    """
    letter = month_letter.upper()
    if letter not in FUTURES_MONTH_LIST:
        raise ValueError("Not a futures month letter: %s" % month_letter)
    return "%s%s%02d" % (VSTOXX_ROOT, letter, year % 100)


def vstoxx_symbols(from_year, to_year):
    """
    >>> vstoxx_symbols(2026, 2026)[:2]
    ['DVF26', 'DVG26']
    >>> vstoxx_symbols(2026, 2026)[-1]
    'DVZ26'
    """
    symbols = []
    for year in range(from_year, to_year + 1):
        for letter in FUTURES_MONTH_LIST:
            symbols.append(vstoxx_symbol(year, letter))
    return symbols


def read_barchart_csv(path):
    # The download ends with a one-line Barchart disclaimer.
    frame = pd.read_csv(path, skipfooter=1, engine="python")
    if DATE_COLUMN not in frame.columns or len(frame) == 0:
        raise ValueError("No price rows in %s" % path)
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN])
    return frame


def last_saved_date(path):
    if not Path(path).exists():
        return None
    frame = read_barchart_csv(path)
    return frame[DATE_COLUMN].max().date()


def merge_barchart_frames(existing, downloaded):
    combined = pd.concat([existing, downloaded], ignore_index=True)
    combined[DATE_COLUMN] = pd.to_datetime(combined[DATE_COLUMN])
    combined = combined.drop_duplicates(DATE_COLUMN, keep="last")
    return combined.sort_values(DATE_COLUMN)


def write_barchart_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    outgoing = frame.copy()
    outgoing[DATE_COLUMN] = pd.to_datetime(outgoing[DATE_COLUMN]).dt.strftime(
        "%Y-%m-%d"
    )
    # Keep the disclaimer line the existing Barchart importer skips.
    path.write_text(outgoing.to_csv(index=False) + "Downloaded from Barchart.com\n")


def _credentials():
    username = os.environ.get("BARCHART_USERNAME", "")
    password = os.environ.get("BARCHART_PASSWORD", "")
    if username and password:
        return username, password
    # private/barchart_config.md is the local login file. It is never a default
    # checked into a fresh clone, and environment variables still win.
    config_path = Path("private/barchart_config.md")
    if config_path.exists():
        text = config_path.read_text()
        found_user = re.search(r"BARCHART_USERNAME:\s*(\S+)", text)
        found_password = re.search(r"BARCHART_PASSWORD:\s*(\S+)", text)
        username = username or (found_user.group(1) if found_user else "")
        password = password or (found_password.group(1) if found_password else "")
    if not username or not password:
        raise RuntimeError(
            "Set BARCHART_USERNAME and BARCHART_PASSWORD before downloading"
        )
    return username, password


def _pause(page):
    page.wait_for_timeout(750)


def _login_with_google(page, wait_seconds):
    # Accounts that use "Log in with Google" have no Barchart password.
    # Google then asks for its own password and often a phone check, which
    # has to be completed in a visible browser.
    page.goto(BARCHART_HOME + "login", wait_until="domcontentloaded")
    _pause(page)
    page.locator('a[title="Log in with Google"]').click()
    page.wait_for_url("**/accounts.google.com/**", timeout=30000)
    print("Finish the Google sign-in in the browser window.")
    page.wait_for_url("https://www.barchart.com/**", timeout=wait_seconds * 1000)
    if page.get_by_role("textbox", name="Login with Email").count() > 0:
        raise RuntimeError("Google sign-in did not return to Barchart")


def _login(page, username, password):
    # Go straight to the login form. The homepage LOGIN link sits under a
    # Google sign-in frame, and Chromium is blocked by CloudFront.
    page.goto(BARCHART_HOME + "login", wait_until="domcontentloaded")
    _pause(page)
    email_box = page.get_by_role("textbox", name="Login with Email")
    # A saved session sends /login back to the homepage, already signed in.
    if email_box.count() == 0:
        if "barchart.com/login" not in page.url:
            return
        raise RuntimeError("Barchart login form did not appear")
    email_box.first.fill(username)
    page.get_by_role("textbox", name="Password").first.fill(password)
    page.get_by_role("button", name="Log In").first.click()
    page.wait_for_load_state("domcontentloaded")
    _pause(page)
    if "incorrect" in page.inner_text("body").lower():
        raise RuntimeError("Barchart rejected the username or password")
    if page.get_by_role("textbox", name="Login with Email").count() > 0:
        raise RuntimeError("Barchart login did not complete")


def _select_daily(page):
    frequency = page.get_by_label("Select frequency")
    frequency.select_option("string:daily")
    _pause(page)
    if frequency.input_value() != "string:daily":
        frequency.select_option(label="Daily")
        _pause(page)


def _fill_date(page, field_name, day):
    box = page.get_by_role("textbox", name=field_name)
    box.click()
    _pause(page)
    clear = page.get_by_role("button", name="Clear")
    if clear.count() > 0:
        clear.first.click()
        _pause(page)
    box.fill(day.strftime("%m/%d/%Y"))
    page.keyboard.press("Escape")
    _pause(page)


def _tick_total_volume_and_open_interest(page):
    # Unchecked, the CSV is contract volume. Checked, it is total volume
    # plus open interest. The box is #bc-total-volume on the download page.
    box = page.locator("#bc-total-volume")
    if box.count() == 0:
        box = page.get_by_label(re.compile(r"Total Volume.*Open Interest", re.I))
    if box.count() == 0:
        raise RuntimeError(
            "Total Volume and Open Interest checkbox was not on the page"
        )
    if not box.first.is_checked():
        box.first.check(force=True)
    _pause(page)


def download_symbol(page, symbol, destination, start_date, end_date):
    page.goto(historical_download_url(symbol), wait_until="domcontentloaded")
    _pause(page)
    if page.get_by_label("Select frequency").count() == 0:
        raise RuntimeError("No historical download form for %s" % symbol)
    _select_daily(page)
    page.get_by_label("Select Ordering").select_option("asc")
    _pause(page)
    if start_date is not None:
        _fill_date(page, "Start Date", start_date)
    _fill_date(page, "End Date", end_date)
    _tick_total_volume_and_open_interest(page)
    with page.expect_download(timeout=30000) as download_info:
        page.get_by_text("Download", exact=True).first.click()
    download = download_info.value
    temporary = str(Path(destination).with_suffix(".part.csv"))
    download.save_as(temporary)
    return temporary


def update_symbol(page, symbol, output_dir, end_date):
    destination = Path(output_dir) / ("%s.csv" % symbol)
    previous_date = last_saved_date(destination) if destination.exists() else None
    start_date = None
    if previous_date is not None:
        start_date = previous_date + datetime.timedelta(days=1)
        if start_date > end_date:
            print("%s already current through %s" % (symbol, previous_date))
            return destination
    print("Downloading %s %s" % (symbol, historical_download_url(symbol)))
    temporary = download_symbol(page, symbol, destination, start_date, end_date)
    downloaded = read_barchart_csv(temporary)
    if destination.exists():
        combined = merge_barchart_frames(read_barchart_csv(destination), downloaded)
    else:
        combined = downloaded.sort_values(DATE_COLUMN)
    write_barchart_csv(combined, destination)
    Path(temporary).unlink(missing_ok=True)
    print("Wrote %s (%d rows)" % (destination, len(combined)))
    return destination


def download_vstoxx(
    symbols,
    output_dir,
    end_date=None,
    headless=True,
    storage_state=None,
    google=False,
    google_wait_seconds=300,
):
    from playwright.sync_api import sync_playwright

    if google and headless:
        raise RuntimeError("Google sign-in needs a visible browser. Pass --show.")
    username, password = (None, None) if google else _credentials()
    if end_date is None:
        end_date = datetime.date.today()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    storage_path = Path(storage_state) if storage_state else None

    with sync_playwright() as playwright:
        # Firefox gets through CloudFront. Chromium is answered with 403.
        browser = playwright.firefox.launch(headless=headless)
        context_args = {"accept_downloads": True}
        if storage_path is not None and storage_path.exists():
            context_args["storage_state"] = str(storage_path)
        context = browser.new_context(**context_args)
        page = context.new_page()
        if google:
            _login_with_google(page, google_wait_seconds)
        else:
            _login(page, username, password)
        if storage_path is not None:
            storage_path.parent.mkdir(parents=True, exist_ok=True)
            context.storage_state(path=str(storage_path))
        saved = []
        for symbol in symbols:
            saved.append(update_symbol(page, symbol, output_dir, end_date))
        browser.close()
    return saved


def main():
    parser = argparse.ArgumentParser(description="Download daily VSTOXX from Barchart")
    parser.add_argument("symbols", nargs="*", help="Barchart symbols, such as DVZ26")
    parser.add_argument("--from-year", type=int, default=datetime.date.today().year)
    parser.add_argument("--to-year", type=int, default=datetime.date.today().year + 1)
    parser.add_argument("--output", default="data/barchart/V2X")
    parser.add_argument("--show", action="store_true", help="Show the browser window")
    parser.add_argument(
        "--google",
        action="store_true",
        help="Sign in with Google in the visible browser, then download",
    )
    parser.add_argument(
        "--storage",
        default="private/barchart_browser_state.json",
        help="Where to keep the logged-in browser session",
    )
    args = parser.parse_args()
    symbols = args.symbols or vstoxx_symbols(args.from_year, args.to_year)
    download_vstoxx(
        symbols,
        args.output,
        headless=not args.show,
        storage_state=args.storage,
        google=args.google,
    )


if __name__ == "__main__":
    main()
