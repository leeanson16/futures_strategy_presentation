"""
Merge the original shipped price files with the updated data-folder series.

The original shipped rows are copied unchanged and marked source=shipped.
Updated rows are appended only after the shipped end date and marked
source=updated. The updated adjusted price is shifted so it continues from
the last shipped adjusted price. The original shipped files are also saved
separately, byte for byte.

The updated micro S&P series is kept as its own file. It is not joined to
the original shipped S&P series.
"""

import io
import os
import subprocess

import pandas as pd

ROOT = "/workspace"
SOURCE_REPO = "/agent/repos/futures_systemTrade_fullCode"
SOURCE_REV = "origin/develop"
SHIPPED_REV = "5770ae4^"
OUT_DIR = os.path.join(ROOT, "private", "merged_prices")
SHIPPED_DIR = os.path.join(OUT_DIR, "shipped_original")
MERGED_DIR = os.path.join(OUT_DIR, "merged")

# Updated series used only after the original shipped end date.
PRICE_UPDATES = (
    ("sp500.csv", "SP500", "price"),
    ("us10.csv", "US10", "price"),
    ("us5.csv", "US5", "price"),
    ("us2.csv", "US2", "price"),
    ("gas.csv", "GAS-LAST", "price"),
    ("eurostx.csv", "EUROSTX", "price"),
    ("vix1.csv", "VIX", "price"),
    ("eur_fx.csv", "EURUSD", "fx"),
)
CARRY_UPDATES = (
    ("sp500_carry.csv", "SP500"),
    ("us10_carry.csv", "US10"),
    ("us5_carry.csv", "US5"),
    ("us2_carry.csv", "US2"),
    ("gas_carry.csv", "GAS-LAST"),
    ("eurostx_carry.csv", "EUROSTX"),
    ("vix1_carry.csv", "VIX"),
)
UNCHANGED = (
    "sp500_hourly.csv",
    "us10_hourly.csv",
    "us2_hourly.csv",
    "vix2.csv",
    "vix2_carry.csv",
    "vix3.csv",
    "vix3_carry.csv",
)


def git_show(repo, rev, path):
    return subprocess.check_output(["git", "-C", repo, "show", "%s:%s" % (rev, path)])


def read_csv_bytes(raw):
    return pd.read_csv(io.BytesIO(raw))


def date_key(series):
    return pd.to_datetime(series).dt.normalize()


def source_adjusted(instrument):
    raw = git_show(SOURCE_REPO, SOURCE_REV, "data/futures/adjusted_prices_csv/%s.csv" % instrument)
    frame = read_csv_bytes(raw)
    frame["date"] = date_key(frame["DATETIME"])
    return frame.groupby("date", as_index=True).price.last()


def source_multiple(instrument):
    raw = git_show(SOURCE_REPO, SOURCE_REV, "data/futures/multiple_prices_csv/%s.csv" % instrument)
    frame = read_csv_bytes(raw)
    frame["date"] = date_key(frame["DATETIME"])
    return frame.groupby("date", as_index=False).last()


def source_fx():
    raw = git_show(SOURCE_REPO, SOURCE_REV, "data/futures/fx_prices_csv/EURUSD.csv")
    frame = read_csv_bytes(raw)
    frame["stamp"] = pd.to_datetime(frame["DATETIME"])
    return frame


def write_shipped_copy(filename):
    raw = git_show(ROOT, SHIPPED_REV, filename)
    path = os.path.join(SHIPPED_DIR, filename)
    with open(path, "wb") as handle:
        handle.write(raw)
    return raw


def merge_price(filename, instrument, kind):
    shipped = read_csv_bytes(write_shipped_copy(filename))
    shipped = shipped.copy()
    shipped["source"] = "shipped"
    shipped_dates = pd.to_datetime(shipped[shipped.columns[0]])
    shipped_end = shipped_dates.max()

    if kind == "fx":
        updated = source_fx()
        extra = updated.loc[updated["stamp"] > shipped_end].copy()
        extra_rows = pd.DataFrame(
            {
                shipped.columns[0]: extra["DATETIME"],
                "price": extra["PRICE"],
                "source": "updated",
            }
        )
        merged = pd.concat([shipped, extra_rows], ignore_index=True)
        return merged, shipped_end, extra_rows.shape[0]

    adjusted = source_adjusted(instrument)
    multiple = source_multiple(instrument).set_index("date")
    shipped_end_day = pd.Timestamp(shipped_end).normalize()
    if shipped_end_day not in adjusted.index:
        common = adjusted.index[adjusted.index <= shipped_end_day]
        if len(common) == 0:
            raise ValueError("No updated price on or before the shipped end for %s" % filename)
        anchor_day = common.max()
    else:
        anchor_day = shipped_end_day
    shipped_anchor = float(shipped.loc[shipped_dates.dt.normalize() == anchor_day, "adjusted"].iloc[-1])
    offset = shipped_anchor - float(adjusted.loc[anchor_day])

    extra_days = adjusted.index[adjusted.index > shipped_end_day]
    rows = []
    for day in extra_days:
        if day not in multiple.index:
            continue
        rows.append(
            {
                shipped.columns[0]: day.strftime("%Y-%m-%d"),
                "adjusted": float(adjusted.loc[day]) + offset,
                "underlying": float(multiple.loc[day, "PRICE"]),
                "source": "updated",
            }
        )
    extra_rows = pd.DataFrame(rows)
    # Keep the original column order, then the source flag.
    merged = pd.concat([shipped, extra_rows], ignore_index=True)
    columns = [col for col in shipped.columns if col != "source"] + ["source"]
    return merged[columns], shipped_end, extra_rows.shape[0]


def merge_carry(filename, instrument):
    shipped = read_csv_bytes(write_shipped_copy(filename))
    shipped = shipped.copy()
    shipped["source"] = "shipped"
    shipped_dates = pd.to_datetime(shipped[shipped.columns[0]])
    shipped_end = shipped_dates.max()
    shipped_end_day = pd.Timestamp(shipped_end).normalize()
    multiple = source_multiple(instrument)
    extra = multiple.loc[multiple["date"] > shipped_end_day].copy()
    rows = []
    value_columns = [col for col in shipped.columns if col not in (shipped.columns[0], "source")]
    for _, item in extra.iterrows():
        row = {shipped.columns[0]: pd.Timestamp(item["date"]).strftime("%Y-%m-%d")}
        for col in value_columns:
            row[col] = item[col] if col in item.index else ""
        row["source"] = "updated"
        rows.append(row)
    extra_rows = pd.DataFrame(rows)
    merged = pd.concat([shipped, extra_rows], ignore_index=True)
    columns = [col for col in shipped.columns if col != "source"] + ["source"]
    return merged[columns], shipped_end, extra_rows.shape[0]


def copy_unchanged(filename):
    raw = write_shipped_copy(filename)
    shipped = read_csv_bytes(raw)
    shipped = shipped.copy()
    shipped["source"] = "shipped"
    return shipped


def write_micro():
    adjusted = source_adjusted("SP500_micro")
    multiple = source_multiple("SP500_micro").set_index("date")
    rows = []
    for day, price in adjusted.items():
        if day not in multiple.index:
            continue
        rows.append(
            {
                "index": pd.Timestamp(day).strftime("%Y-%m-%d"),
                "adjusted": float(price),
                "underlying": float(multiple.loc[day, "PRICE"]),
                "source": "updated",
            }
        )
    return pd.DataFrame(rows)


def main():
    os.makedirs(SHIPPED_DIR, exist_ok=True)
    os.makedirs(MERGED_DIR, exist_ok=True)
    manifest = []

    for filename, instrument, kind in PRICE_UPDATES:
        merged, shipped_end, updated_rows = merge_price(filename, instrument, kind)
        merged.to_csv(os.path.join(MERGED_DIR, filename), index=False)
        manifest.append(
            dict(
                file=filename,
                updated_instrument=instrument,
                shipped_end=str(pd.Timestamp(shipped_end)),
                shipped_rows=int((merged.source == "shipped").sum()),
                updated_rows=int(updated_rows),
                merged_rows=int(merged.shape[0]),
            )
        )

    for filename, instrument in CARRY_UPDATES:
        merged, shipped_end, updated_rows = merge_carry(filename, instrument)
        merged.to_csv(os.path.join(MERGED_DIR, filename), index=False)
        manifest.append(
            dict(
                file=filename,
                updated_instrument=instrument,
                shipped_end=str(pd.Timestamp(shipped_end)),
                shipped_rows=int((merged.source == "shipped").sum()),
                updated_rows=int(updated_rows),
                merged_rows=int(merged.shape[0]),
            )
        )

    for filename in UNCHANGED:
        merged = copy_unchanged(filename)
        merged.to_csv(os.path.join(MERGED_DIR, filename), index=False)
        manifest.append(
            dict(
                file=filename,
                updated_instrument="",
                shipped_end=str(pd.to_datetime(merged[merged.columns[0]]).max()),
                shipped_rows=int(merged.shape[0]),
                updated_rows=0,
                merged_rows=int(merged.shape[0]),
            )
        )

    micro = write_micro()
    micro.to_csv(os.path.join(MERGED_DIR, "sp500_micro.csv"), index=False)
    manifest.append(
        dict(
            file="sp500_micro.csv",
            updated_instrument="SP500_micro",
            shipped_end="",
            shipped_rows=0,
            updated_rows=int(micro.shape[0]),
            merged_rows=int(micro.shape[0]),
        )
    )

    manifest_frame = pd.DataFrame(manifest)
    manifest_frame.to_csv(os.path.join(OUT_DIR, "manifest.csv"), index=False)

    lines = [
        "Merged shipped and updated prices",
        "================================",
        "shipped_original/ holds the original shipped CSV files unchanged.",
        "merged/ holds the same shipped rows, marked source=shipped, followed by",
        "updated rows after the shipped end date, marked source=updated.",
        "Updated adjusted prices are shifted to continue from the last shipped adjusted price.",
        "sp500_micro.csv is the updated micro series only. It is not joined to shipped sp500.csv.",
        "vix2, vix3, and the hourly files have no later update, so every row is source=shipped.",
        "",
    ]
    for row in manifest:
        lines.append(
            "%s: shipped rows %d, updated rows %d, merged rows %d, shipped end %s, update %s"
            % (
                row["file"],
                row["shipped_rows"],
                row["updated_rows"],
                row["merged_rows"],
                row["shipped_end"],
                row["updated_instrument"] or "none",
            )
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "README.txt"), "w") as handle:
        handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
