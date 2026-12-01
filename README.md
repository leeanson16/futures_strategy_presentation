# futures_strategy_code

Private working copy of the **Advanced Futures Trading Strategies (AFTS)** companion materials from [systematicmoney.org](https://www.systematicmoney.org/afts-asdrqoi234as) (password-gated student resources page).

Source materials are copyright Robert Carver and shared under the GNU GPL v3 (see `LICENSE`). Keep the copyright header when you modify the Python examples.

## Layout

| Path | Contents |
| --- | --- |
| `chapter*.py`, `tactic4.py`, `correlation_estimate.py` | Book example code (chapters 1–30) |
| `*.csv` | Sample market / carry / config data used by the scripts |
| `spreadsheets/` | Exported Excel copies of the strategy Google Sheets |
| `reports/` | Snapshots of Rob Carver’s public instrument / cost / liquidity reports |
| `resources_links.csv` | Labeled links from the original resources page (sheets, reports, blog posts) |

CSV files sit next to the `.py` files on purpose: the examples load them by bare filename (for example `pd_readcsv("sp500.csv")`).

## Requirements

- Python 3.9+ recommended
- Typical scientific stack used by the book examples: `pandas`, `numpy`, `matplotlib`

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib
```

## Running an example

From the repository root (so CSV paths resolve):

```bash
python chapter3.py
```

Some scripts assume an interactive matplotlib backend (`TkAgg`). In headless environments, change the backend or comment those lines out.

## Provenance

- Code + CSV data mirrored from [AFTS-CODE on GitFront](https://gitfront.io/r/user-4000052/iTvUZwEUN2Ta/AFTS-CODE/)
- Spreadsheets exported from the Google Sheets linked on the AFTS hidden resources page
- Live report pages remain available at [github.com/robcarver17/reports](https://github.com/robcarver17/reports)

This repository is intended as a private personal archive of those companion files for study and strategy work.
