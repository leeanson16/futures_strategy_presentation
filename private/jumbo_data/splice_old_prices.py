"""
Keep each old daily price file through its last date and join the current
file after that date.

Old adjusted prices are shifted by a constant so the old file matches the
current adjusted price on the last date both files share. Current rows after
the old last date stay on the current back-adjusted anchor.

Where the current file starts earlier than the old file, those earlier
current rows are kept. Their adjusted prices are shifted so the change on
the old file's first date matches the current file's change on that date.

Carry files use the same dates. Carry prices are the traded prices, so they
are not shifted.
"""

import io
import os
import subprocess

import pandas as pd

ROOT = "/workspace"
OLD_REV = "5770ae4^"
PRICE_DIR = os.path.join(ROOT, "private", "jumbo_data", "prices")
MERGED_DIR = os.path.join(ROOT, "private", "merged_prices", "merged")
SHIPPED_DIR = os.path.join(ROOT, "private", "merged_prices", "shipped_original")
MANIFEST = os.path.join(ROOT, "private", "jumbo_data", "meta", "splice_manifest.csv")

# Jumbo copies that were added later. The old history is the root shipped file.
OLD_ROOT_FOR_JUMBO = {
    "us2": "us2.csv",
    "us5": "us5.csv",
    "us10": "us10.csv",
    "eurostx": "eurostx.csv",
    "sp500_micro": "sp500.csv",
    "vix": "vix1.csv",
    "gas_us_mini": "gas.csv",
}
ROOT_FILES = (
    "us2.csv",
    "us5.csv",
    "us10.csv",
    "eurostx.csv",
    "sp500.csv",
    "vix1.csv",
    "gas.csv",
    "us2_carry.csv",
    "us5_carry.csv",
    "us10_carry.csv",
    "eurostx_carry.csv",
    "sp500_carry.csv",
    "vix1_carry.csv",
    "gas_carry.csv",
)
# Merged files whose updated tail is the current root series, shifted onto the shipped anchor.
MERGED_FROM_ROOT = {
    "sp500.csv": "sp500.csv",
    "us10.csv": "us10.csv",
    "us5.csv": "us5.csv",
    "us2.csv": "us2.csv",
    "eurostx.csv": "eurostx.csv",
    "vix1.csv": "vix1.csv",
}


def git_show(rev, path):
    return subprocess.check_output(
        ["git", "-C", ROOT, "show", "%s:%s" % (rev, path)],
        stderr=subprocess.DEVNULL,
    )


def read_frame(raw_or_path, dated=True):
    if isinstance(raw_or_path, bytes):
        frame = pd.read_csv(io.BytesIO(raw_or_path))
    else:
        frame = pd.read_csv(raw_or_path)
    frame = frame.copy()
    frame["_date"] = pd.to_datetime(frame[frame.columns[0]], format="mixed").dt.normalize()
    frame = frame.sort_values("_date")
    # LIW repeats some dates, and the later copy has no traded price. Keep the priced row.
    price_col = "underlying" if "underlying" in frame.columns else "PRICE"
    if price_col in frame.columns:
        priced = frame[frame[price_col].notna()]
        missing = frame[frame[price_col].isna() & ~frame["_date"].isin(priced["_date"])]
        frame = pd.concat([priced, missing], ignore_index=True).sort_values("_date")
    frame = frame[~frame["_date"].duplicated(keep="last")]
    return frame.reset_index(drop=True)


def old_bytes(path):
    try:
        return git_show(OLD_REV, path)
    except subprocess.CalledProcessError:
        return None


def shift_adjusted(frame, shift):
    out = frame.copy()
    out["adjusted"] = out["adjusted"].astype(float) + shift
    return out


def splice_price(old, new):
    old_start = old["_date"].min()
    old_end = old["_date"].max()
    common = old["_date"].isin(new["_date"])
    anchor_dates = old.loc[common & (old["_date"] <= old_end), "_date"]
    if anchor_dates.empty:
        raise RuntimeError("No shared date on or before the old last date")
    anchor = anchor_dates.max()
    old_anchor = float(old.loc[old["_date"] == anchor, "adjusted"].iloc[-1])
    new_anchor = float(new.loc[new["_date"] == anchor, "adjusted"].iloc[-1])
    shift = new_anchor - old_anchor

    middle = shift_adjusted(old, shift)
    tail = new.loc[new["_date"] > old_end].copy()
    prefix = new.loc[new["_date"] < old_start].copy()
    prefix_shift = 0.0
    if not prefix.empty:
        if old_start not in set(new["_date"]):
            raise RuntimeError("Current file has no row on the old first date %s" % old_start.date())
        shifted_old_start = float(old.loc[old["_date"] == old_start, "adjusted"].iloc[-1]) + shift
        new_on_start = float(new.loc[new["_date"] == old_start, "adjusted"].iloc[-1])
        prefix_shift = shifted_old_start - new_on_start
        prefix = shift_adjusted(prefix, prefix_shift)

    pieces = [part for part in (prefix, middle, tail) if not part.empty]
    spliced = pd.concat(pieces, ignore_index=True)
    spliced = spliced.sort_values("_date")
    return spliced, dict(
        old_start=str(old_start.date()),
        old_end=str(old_end.date()),
        new_start=str(new["_date"].min().date()),
        new_end=str(new["_date"].max().date()),
        anchor=str(anchor.date()),
        adjusted_shift=shift,
        prefix_rows=int(prefix.shape[0]),
        prefix_shift=prefix_shift,
        old_rows=int(middle.shape[0]),
        new_rows=int(tail.shape[0]),
        spliced_rows=int(spliced.shape[0]),
        spliced_start=str(spliced["_date"].min().date()),
        spliced_end=str(spliced["_date"].max().date()),
    )


def splice_carry(old, new):
    old_start = old["_date"].min()
    old_end = old["_date"].max()
    prefix = new.loc[new["_date"] < old_start].copy()
    middle = old.copy()
    tail = new.loc[new["_date"] > old_end].copy()
    pieces = [part for part in (prefix, middle, tail) if not part.empty]
    spliced = pd.concat(pieces, ignore_index=True)
    spliced = spliced.sort_values("_date")
    return spliced, dict(
        old_start=str(old_start.date()),
        old_end=str(old_end.date()),
        new_start=str(new["_date"].min().date()),
        new_end=str(new["_date"].max().date()),
        prefix_rows=int(prefix.shape[0]),
        old_rows=int(middle.shape[0]),
        new_rows=int(tail.shape[0]),
        spliced_rows=int(spliced.shape[0]),
        spliced_start=str(spliced["_date"].min().date()),
        spliced_end=str(spliced["_date"].max().date()),
    )


def write_frame(frame, path, columns):
    out = frame.copy()
    out[columns[0]] = out["_date"].dt.strftime("%Y-%m-%d")
    out[columns].to_csv(path, index=False)


def splice_one(old_raw, new_path, carry):
    old = read_frame(old_raw)
    new = read_frame(new_path)
    columns = [col for col in new.columns if col != "_date"]
    if carry:
        spliced, info = splice_carry(old, new)
    else:
        spliced, info = splice_price(old, new)
    write_frame(spliced, new_path, columns)
    return info


def jumbo_jobs():
    jobs = []
    for name in sorted(os.listdir(PRICE_DIR)):
        if not name.endswith(".csv"):
            continue
        carry = name.endswith("_carry.csv")
        stub = name[: -len("_carry.csv")] if carry else name[: -len(".csv")]
        jumbo_path = "private/jumbo_data/prices/%s" % name
        raw = old_bytes(jumbo_path)
        old_label = jumbo_path
        if raw is None:
            root_name = OLD_ROOT_FOR_JUMBO.get(stub)
            if root_name is None:
                continue
            root_file = root_name.replace(".csv", "_carry.csv") if carry else root_name
            raw = old_bytes(root_file)
            old_label = root_file
        if raw is None:
            continue
        jobs.append((old_label, raw, os.path.join(PRICE_DIR, name), carry))
    return jobs


def update_mapping():
    path = os.path.join(ROOT, "private", "jumbo_data", "meta", "mapping_appendix_c_to_pst.csv")
    mapping = pd.read_csv(path)
    for idx, row in mapping.iterrows():
        stub = row.afts_stub
        price_path = os.path.join(PRICE_DIR, "%s.csv" % stub)
        if not os.path.exists(price_path):
            continue
        frame = read_frame(price_path)
        mapping.at[idx, "rows"] = int(frame.shape[0])
        mapping.at[idx, "start"] = str(frame["_date"].min().date())
        mapping.at[idx, "end"] = str(frame["_date"].max().date())
    mapping.to_csv(path, index=False)


def merged_new_price(merged_name, root_name):
    # The merged updated tail kept the root traded prices and shifted adjusted
    # prices onto the shipped anchor. The root file is the current anchor.
    root = read_frame(os.path.join(ROOT, root_name))
    return root


def splice_merged():
    rows = []
    for merged_name, root_name in MERGED_FROM_ROOT.items():
        old_path = os.path.join(SHIPPED_DIR, merged_name)
        if not os.path.exists(old_path):
            raw = old_bytes(merged_name)
            if raw is None:
                raise RuntimeError("No shipped original for %s" % merged_name)
            old = read_frame(raw)
        else:
            old = read_frame(old_path)
        new = merged_new_price(merged_name, root_name)
        spliced, info = splice_price(old, new)
        spliced["source"] = [
            "updated" if day > old["_date"].max() or day < old["_date"].min() else "shipped"
            for day in spliced["_date"]
        ]
        out = spliced.copy()
        out["index"] = out["_date"].dt.strftime("%Y-%m-%d")
        out[["index", "adjusted", "underlying", "source"]].to_csv(
            os.path.join(MERGED_DIR, merged_name), index=False
        )
        info["file"] = "private/merged_prices/merged/%s" % merged_name
        info["old_file"] = "private/merged_prices/shipped_original/%s" % merged_name
        info["kind"] = "merged_price"
        rows.append(info)
    return rows


def main():
    manifest = []
    # Merged files read the current root series, so splice them before the root files change.
    manifest.extend(splice_merged())
    for old_label, raw, new_path, carry in jumbo_jobs():
        info = splice_one(raw, new_path, carry)
        info["file"] = os.path.relpath(new_path, ROOT)
        info["old_file"] = old_label
        info["kind"] = "carry" if carry else "price"
        manifest.append(info)
        print(info["file"], info["spliced_start"], info["spliced_end"], info["spliced_rows"])

    for name in ROOT_FILES:
        raw = old_bytes(name)
        if raw is None:
            continue
        carry = name.endswith("_carry.csv")
        info = splice_one(raw, os.path.join(ROOT, name), carry)
        info["file"] = name
        info["old_file"] = name
        info["kind"] = "carry" if carry else "price"
        manifest.append(info)
        print(name, info["spliced_start"], info["spliced_end"], info["spliced_rows"])

    update_mapping()
    pd.DataFrame(manifest).to_csv(MANIFEST, index=False)
    print("wrote", MANIFEST, "files", len(manifest))


if __name__ == "__main__":
    main()
