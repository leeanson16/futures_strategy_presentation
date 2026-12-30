from sysinit.futures.download_barchart_stale import (
    BARCHART_ROOT,
    UNMAPPED,
    barchart_contract_symbol,
    contract_datecodes,
)


def test_contract_symbol_and_span():
    assert barchart_contract_symbol("DV", 20261200) == "DVZ26"
    assert barchart_contract_symbol("GR", 20260400) == "GRJ26"
    assert contract_datecodes([6, 12], 20240600, 20251200) == [
        20240600,
        20241200,
        20250600,
        20251200,
    ]


def test_mapped_and_unmapped_cover_the_stale_45():
    assert len(BARCHART_ROOT) == 41
    assert len(UNMAPPED) == 4
    assert len(BARCHART_ROOT) + len(UNMAPPED) == 45
    assert BARCHART_ROOT["CNH"] == "I$"
    assert BARCHART_ROOT["IRON"] == "C0"
    assert barchart_contract_symbol("I$", 20240500) == "I$K24"
