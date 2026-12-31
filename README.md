# futures_strategy_presentation

Self-developed futures strategies.

## Strategies

| Strategy | Folder | Result |
| --- | --- | --- |
| Risk target | `private/risk_target` | 1970-latest stitched expanding window, daily Sharpe 0.56 |
| Position by risk in a portfolio | `private/portfolio_risk` | My portfolio, 1970 to latest, correlation weights, after-cost daily Sharpe 0.586456 |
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
| Value | `private/value` | The saved expanding Sharpe is -0.03. The quoted 1.15 is the separate 60/35/5 trend, carry, and value book. |
| Acceleration | `private/acceleration` | My portfolio, stitched expanding window, daily Sharpe 0.63 |
| Skew | `private/skew` | My portfolio, stitched expanding window, daily Sharpe 0.55 |
| Dynamic optimisation | `private/dynamic_optimisation` | My portfolio, stitched expanding window, daily Sharpe 0.81 |
| Mean reversion | `private/mean_reversion`, `private/safer_mean_reversion` | The fast version, plus the safer version that cuts the position when volatility is high |
| Carry on a spread | `private/spread_carry` | US 5-year versus US 10-year, stitched expanding window, daily Sharpe -0.32 |
| Calendar spread and triplets | `private/calendar_spreads` | VIX spread EWMAC 0.67 and carry 0.25; VIX triplet EWMAC 0.51 and carry 0.20 |

## Layout

| Path | Contents |
| --- | --- |
| `private/<strategy name>/` | Run files and saved results |
| `private/combined/strat_combined.py` | Live Strat: Combined trading script, including original best execution |
| `private/my_portfolio`, `private/jumbo_data`, `private/market_data`, `private/merged_prices` | Prices, costs, and portfolio inputs used by those runs |
| Example modules named for each strategy, plus `correlation_estimate.py` | Code still required by the runs |
| `*.csv` | Sample market and carry files loaded by the example modules |
| `spreadsheets/` | Strategy spreadsheets |
| `reports/` | Instrument, cost, and liquidity report snapshots |
| `sysexecution/`, `sysbrokers/`, `sysproduction/`, `sysinit/`, and the other `sys*` packages | pysystemtrade execution code copied from the live trading repository. The default algorithm is original best execution. |

## Requirements

- Python 3.9+ recommended
- `pandas`, `numpy`, `matplotlib`, and `scipy`
- The copied execution packages also import `ib_async`, `PyYAML`, `psutil`, `statsmodels`, `PyPDF2`, `pymongo`, and `pyarrow`

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib scipy
```

## Provenance

- Code and CSV data are included with the example modules
- Spreadsheets exported from the strategy workbooks
