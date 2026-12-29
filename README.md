# futures_strategy_presentation

Presentation copy of the futures strategies kept from the systematic trading system notes.

Source book examples remain copyright Robert Carver and shared under the GNU GPL v3 (see `LICENSE`). Keep the copyright header when you modify the Python examples.

## Kept strategies

| Presentation name | Folder | Result kept for the quoted Sharpe |
| --- | --- | --- |
| Risk target | `private/strategy2` | 1970-latest stitched expanding window, daily Sharpe 0.56 |
| Position by risk in a portfolio | `private/strategy4` | My portfolio, stitched expanding window, correlation weights, daily Sharpe 0.60 |
| Forecast strength | `private/strategy7` | My portfolio, stitched expanding window, daily Sharpe 0.90 |
| Buffering | `private/strategy8` | My portfolio, stitched expanding window, 10% buffer, daily Sharpe 0.89 |
| Multiple moving averages | `private/strategy9` | My portfolio, stitched expanding window, daily Sharpe 0.94 |
| Carry | `private/strategy10` | My portfolio, stitched expanding window, daily Sharpe 0.94 |
| Combined | `private/strategy11` | My portfolio, volatility class not fixed, correlation weights, daily Sharpe 1.15 |
| Risk regime | `private/strategy13` | My portfolio, stitched expanding window, daily Sharpe 1.15 |
| Dynamic weight of strategies | `private/strategy16` | My portfolio, stitched expanding window, daily Sharpe 1.15 |
| Normalised price | `private/strategy17` | My portfolio, stitched expanding window, daily Sharpe 1.18 |
| Normalised price by asset class | `private/strategy18` | My portfolio, stitched expanding window, daily Sharpe 0.86 |
| Carry compared with asset class | `private/strategy20` | My portfolio, stitched expanding window, daily Sharpe 0.53 |
| Breakout | `private/strategy21` | My portfolio, stitched expanding window, daily Sharpe 1.08 |
| Value | `private/strategy22` | My portfolio value book is kept. The saved expanding Sharpe is -0.03. The quoted 1.15 matches the separate 60/35/5 trend, carry, and value book in the same folder. |
| Acceleration | `private/strategy23` | My portfolio, stitched expanding window, daily Sharpe 0.63 |
| Skew | `private/strategy24` | My portfolio, stitched expanding window, daily Sharpe 0.55 |
| Dynamic optimisation | `private/strategy25` | My portfolio, stitched expanding window, daily Sharpe 0.81 |
| Mean reversion | `private/strategy26`, `private/strategy27` | Fast mean reversion, plus the safer version that cuts the position when volatility is high |
| Carry on a spread | `private/strategy28` | US 5-year versus US 10-year, stitched expanding window, daily Sharpe -0.32 |
| Calendar spread and triplets | `private/strategy30` | VIX spread EWMAC 0.67 and carry 0.25; VIX triplet EWMAC 0.51 and carry 0.20 |

## Layout

| Path | Contents |
| --- | --- |
| `private/strategy*` | Code and saved results for the kept strategies |
| `private/my_portfolio`, `private/jumbo_data`, `private/market_data`, `private/merged_prices` | Prices, costs, and portfolio inputs used by those runs |
| `chapter*.py`, `correlation_estimate.py` | Book example code still required by the kept strategies |
| `*.csv` | Sample market and carry files loaded by the book examples |
| `spreadsheets/` | Book spreadsheets for the kept strategies |
| `reports/` | Instrument, cost, and liquidity report snapshots |

## Requirements

- Python 3.9+ recommended
- `pandas`, `numpy`, `matplotlib`, and `scipy`

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib scipy
```

## Provenance

- Code + CSV data mirrored from the AFTS companion files
- Spreadsheets exported from the strategy Google Sheets
- Live report pages remain available at [github.com/robcarver17/reports](https://github.com/robcarver17/reports)
