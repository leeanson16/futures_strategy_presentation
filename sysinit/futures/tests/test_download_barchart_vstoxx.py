import datetime
from pathlib import Path

import pandas as pd

from sysinit.futures.download_barchart_vstoxx import (
    historical_download_url,
    last_saved_date,
    merge_barchart_frames,
    vstoxx_symbol,
    vstoxx_symbols,
    write_barchart_csv,
)


def test_symbol_and_url():
    assert vstoxx_symbol(2026, "Z") == "DVZ26"
    assert (
        historical_download_url("DVZ26")
        == "https://www.barchart.com/futures/quotes/DVZ26/historical-download"
    )
    symbols = vstoxx_symbols(2026, 2027)
    assert symbols[0] == "DVF26"
    assert symbols[-1] == "DVZ27"
    assert len(symbols) == 24


def test_update_keeps_open_interest_and_new_rows(tmp_path):
    existing_path = Path(tmp_path) / "DVZ26.csv"
    existing = pd.DataFrame(
        {
            "Time": ["2026-12-16", "2026-12-17"],
            "Open": [16.0, 16.2],
            "High": [16.5, 16.6],
            "Low": [15.8, 16.0],
            "Latest": [16.2, 16.4],
            "Volume": [100, 110],
            "Open Interest": [1000, 1010],
        }
    )
    write_barchart_csv(existing, existing_path)
    assert last_saved_date(existing_path) == datetime.date(2026, 12, 17)

    downloaded = pd.DataFrame(
        {
            "Time": ["2026-12-17", "2026-12-18"],
            "Open": [16.2, 16.5],
            "High": [16.7, 16.9],
            "Low": [16.0, 16.3],
            "Latest": [16.45, 16.8],
            "Volume": [115, 120],
            "Open Interest": [1012, 1020],
        }
    )
    combined = merge_barchart_frames(existing, downloaded)
    assert list(combined["Time"].dt.date) == [
        datetime.date(2026, 12, 16),
        datetime.date(2026, 12, 17),
        datetime.date(2026, 12, 18),
    ]
    # The newer download replaces the overlapping day.
    assert combined.iloc[1]["Volume"] == 115
    assert "Open Interest" in combined.columns
