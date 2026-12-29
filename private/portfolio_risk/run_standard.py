"""
Standard position-by-risk book on the whole 114-instrument portfolio.

Each instrument holds the variable-risk position, with no forecast and no costs.
Risk and FX used on a date come from the previous date. Instrument weights come
from the in-sample correlation of those unit returns, clustered by the portfolio
handcraft. The volatility-class weight is not fixed at 5.4%. The out-of-sample
years are stitched, and the saved files use the standard_position_by_risk name.
"""

import os
import shutil

import run_my_portfolio_expanding_stitched_corr_weight as book

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_STEM = "my_portfolio_expanding_stitched_1970_latest_corr"
STANDARD_STEM = "standard_position_by_risk"
SUFFIXES = (
    "_summary.txt",
    "_summary.json",
    "_returns.csv",
    "_windows.csv",
    "_weights.csv",
)


def main():
    book.main()
    for suffix in SUFFIXES:
        shutil.copy2(
            os.path.join(OUT_DIR, SOURCE_STEM + suffix),
            os.path.join(OUT_DIR, STANDARD_STEM + suffix),
        )
    summary_path = os.path.join(OUT_DIR, STANDARD_STEM + "_summary.txt")
    text = open(summary_path, encoding="utf-8").read()
    text = text.replace(
        "Portfolio risk my portfolio, stitched expanding calendar years, correlation weights",
        "Standard position by risk in a portfolio, whole 114-instrument portfolio",
        1,
    )
    open(summary_path, "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
