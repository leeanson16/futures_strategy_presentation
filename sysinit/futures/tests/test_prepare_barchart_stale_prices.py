import pandas as pd

from sysinit.futures.prepare_barchart_stale_prices import (
    _drop_after_long_gap,
    datecode_from_barchart_symbol,
)


def test_datecode_from_barchart_symbol():
    assert datecode_from_barchart_symbol("AEJ24", "AE") == "20240400"
    assert datecode_from_barchart_symbol("I$K24", "I$") == "20240500"
    assert datecode_from_barchart_symbol("DMLM24", "DML") == "20240600"


def test_drop_after_long_gap():
    index = pd.to_datetime(["2024-06-11", "2024-06-12", "2024-06-13", "2024-10-28"])
    extension = pd.DataFrame({"PRICE": [1.0, 1.1, 1.2, 1.3]}, index=index)
    kept = _drop_after_long_gap(extension)
    assert list(kept.index) == list(index[:3])
