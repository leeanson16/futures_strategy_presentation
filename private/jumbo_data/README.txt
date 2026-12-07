Jumbo Appendix C data copy
==========================

Source: leeanson16/futures_trading_strategies  data/futures/
Dest:   private/jumbo_data/
Required: 102
Copied:   98
Missing:  4

Missing instruments:
  - LIW      5-year US ERIS Swap: live CBOT symbol YIW (USIRS5ERIS, 5-year Eris SOFR). LIW is the delisted Eris LIBOR code. Roll calendar only; no adjusted or multiple price CSV.
  - N1U      10-year US Swap: live CBOT symbol YIY (USIRS10). N1U is the delisted 10-year MAC swap. Roll calendar only; no adjusted or multiple price CSV.
  - NIFTY    Indian NIFTY: Indian NIFTY — listed in instrumentconfig but no price CSV in this dataset.
  - RY       EUR/JPY: EUR/JPY FX futures — no matching series in adjusted/multiple prices.

Substitutes:
  - GE       -> SOFR (sofr): Mapped to SOFR (Eurodollar not in source dataset; SOFR is the post-LIBOR replacement series).
  - MYM      -> DOW_mini (dow_mini): Mapped to DOW_mini (DOW_micro not available).
  - M2K      -> RUSSELL_mini (russell_mini): Mapped to RUSSELL_mini (RUSSELL_micro not available).
  - RP       -> GBPEUR (gbpeur): Mapped to GBPEUR futures (EURGBP not available; quote is GBP per EUR).

FX copied: aud_fx.csv, cad_fx.csv, chf_fx.csv, cnh_fx.csv, eur_fx.csv, gbp_fx.csv, hkd_fx.csv, jpy_fx.csv, krw_fx.csv, mxp_fx.csv, sek_fx.csv, sgd_fx.csv
