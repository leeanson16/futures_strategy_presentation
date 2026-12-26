"""
Write my portfolio as the jumbo markets plus the markets copied from the full-code repo.

SOFR is already in the jumbo set. The other twelve copied markets are added.
"""

import os

import pandas as pd

ROOT = "/workspace"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MAPPING = os.path.join(ROOT, "private/jumbo_data/meta/mapping_appendix_c_to_pst.csv")
MANIFEST = os.path.join(ROOT, "private/market_data/manifest.csv")

ADDED = [
    ("euribor", "EURIBOR", "FEI", "Euribor"),
    ("sonia3", "SONIA3", "SON", "SONIA"),
    ("gilt", "GILT", "R", "Gilt"),
    ("cad10", "CAD10", "CGB", "10Y Canadian Bond"),
    ("aus10", "AUS10", "XT", "10Y Australian Bond"),
    ("ftse100", "FTSE100", "Z", "FTSE 100"),
    ("hang", "HANG", "HSI", "Hang Seng Index"),
    ("spi200", "SPI200", "AP", "SPI 200"),
    ("sugar11", "SUGAR11", "SB", "Sugar No. 11"),
    ("cotton2", "COTTON2", "CT", "Cotton No. 2"),
    ("msciem", "MSCIEM", "MFS", "MSCI EM"),
    ("gas_nl", "GAS_NL", "TFM", "Dutch TTF Gas"),
]


def main():
    jumbo = pd.read_csv(MAPPING)
    rows = []
    for row in jumbo.itertuples(index=False):
        rows.append(
            dict(
                instrument=row.afts_stub,
                pst_instrument=row.pst_instrument,
                symbol=row.market_code,
                name=row.appendix_name,
                source="jumbo",
                price_dir="private/jumbo_data/prices",
            )
        )
    manifest = pd.read_csv(MANIFEST).set_index("stub")
    for stub, pst, symbol, name in ADDED:
        if stub not in manifest.index:
            raise SystemExit("missing copied prices for %s" % stub)
        rows.append(
            dict(
                instrument=stub,
                pst_instrument=pst,
                symbol=symbol,
                name=name,
                source="market_data",
                price_dir="private/market_data/prices",
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(os.path.join(OUT_DIR, "instruments.csv"), index=False)
    print("my portfolio instruments: %d" % len(frame))


if __name__ == "__main__":
    main()
