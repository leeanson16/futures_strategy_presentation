# futures_strategy_presentation

Presentation copy of the futures strategies kept from the systematic trading system notes.

Source book examples remain copyright Robert Carver and shared under the GNU GPL v3 (see `LICENSE`). Keep the copyright notice when you modify the Python examples.

## Kept strategies

| Presentation name | Folder | Result kept for the quoted Sharpe |
| --- | --- | --- |
| Risk target | `private/risk_target` | 1970-latest stitched expanding window, daily Sharpe 0.56 |
| Position by risk in a portfolio | `private/portfolio_risk` | My portfolio, stitched expanding window, correlation weights, daily Sharpe 0.60 |
| Forecast strength | `private/forecast_strength` | My portfolio, stitched expanding window, daily Sharpe 0.90 |
| Buffering | `private/buffering` | My portfolio, stitched expanding window, 10% buffer, daily Sharpe 0.89 |
| Multiple moving averages | `private/multiple_moving_averages` | My portfolio, stitched expanding window, daily Sharpe 0.94 |
| Carry | `private/carry` | My portfolio, stitched expanding window, daily Sharpe 0.94 |
| Combined | `private/combined` | My portfolio, volatility class not fixed, correlation weights, daily Sharpe 1.15 |
| Risk regime | `private/risk_regime` | My portfolio, stitched expanding window, daily Sharpe 1.15 |
| Dynamic weight of strategies | `private/dynamic_strategy_weights` | My portfolio, stitched expanding window, daily Sharpe 1.15 |
| Normalised price | `private/normalised_price` | My portfolio, stitched expanding window, daily Sharpe 1.18 |
| Normalised price by asset class | `private/asset_class_normalised_price` | My portfolio, stitched expanding window, daily Sharpe 0.86 |
| Carry compared with asset class | `private/asset_class_carry` | My portfolio, stitched expanding window, daily Sharpe 0.53 |
| Breakout | `private/breakout` | My portfolio, stitched expanding window, daily Sharpe 1.08 |
| Value | `private/value` | My portfolio value book is kept. The saved expanding Sharpe is -0.03. The quoted 1.15 matches the separate 60/35/5 trend, carry, and value book in the same folder. |
| Acceleration | `private/acceleration` | My portfolio, stitched expanding window, daily Sharpe 0.63 |
| Skew | `private/skew` | My portfolio, stitched expanding window, daily Sharpe 0.55 |
| Dynamic optimisation | `private/dynamic_optimisation` | My portfolio, stitched expanding window, daily Sharpe 0.81 |
| Mean reversion | `private/mean_reversion`, `private/safer_mean_reversion` | Fast mean reversion, plus the safer version that cuts the position when volatility is high |
| Carry on a spread | `private/spread_carry` | US 5-year versus US 10-year, stitched expanding window, daily Sharpe -0.32 |
| Calendar spread and triplets | `private/calendar_spreads` | VIX spread EWMAC 0.67 and carry 0.25; VIX triplet EWMAC 0.51 and carry 0.20 |

## Layout

| Path | Contents |
| --- | --- |
| `private/<strategy name>/` | Code and saved results for the kept strategies |
| `private/my_portfolio`, `private/jumbo_data`, `private/market_data`, `private/merged_prices` | Prices, costs, and portfolio inputs used by those runs |
| Book example modules named for each kept strategy, plus `correlation_estimate.py` | Code still required by the kept strategies |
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
