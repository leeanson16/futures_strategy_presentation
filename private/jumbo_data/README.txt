Jumbo Appendix C data copy
==========================

Source: leeanson16/futures_trading_strategies  data/futures/
Dest:   private/jumbo_data/
Required: 102
Copied:   102
Missing:  0

Substitutes:
  - GE       -> SOFR (sofr): Mapped to SOFR (Eurodollar not in source dataset; SOFR is the post-LIBOR replacement series).
  - MYM      -> DOW_mini (dow_mini): Mapped to DOW_mini (DOW_micro not available).
  - M2K      -> RUSSELL_mini (russell_mini): Mapped to RUSSELL_mini (RUSSELL_micro not available).
  - RP       -> GBPEUR (gbpeur): Mapped to GBPEUR futures (EURGBP not available; quote is GBP per EUR).

FX copied: aud_fx.csv, cad_fx.csv, chf_fx.csv, cnh_fx.csv, eur_fx.csv, gbp_fx.csv, hkd_fx.csv, jpy_fx.csv, krw_fx.csv, mxp_fx.csv, sek_fx.csv, sgd_fx.csv

Updated from leeanson16/futures_systemTrade_fullCode develop 5e01e87.
Markets whose source files already have one price per date keep that daily price.
Where the source still has several bars on a date, the daily price is the last bar at or before 23:00.
A bar after 23:00 belongs to the next date. Adjusted prices, traded prices, and carry use that same bar.
EUR FX now runs through 2024-03-29.
RY was left unchanged because the source YENEUR series ends earlier, on 2024-03-28.
LIW, N1U, and NIFTY have no adjusted-price file in that repo, so those jumbo files were left as they were.

Each old daily file is kept through its last date. Current prices are joined after that date.
Old adjusted prices are shifted so they match the current adjusted price on the last shared date.
Where the current file starts earlier, those earlier rows are kept, with adjusted prices shifted so the first old date follows the current file's change.
Carry files use the same dates. Carry prices are not shifted.
LIW repeated some dates with a blank traded price on the later copy. The spliced file keeps the row that has the traded price.

FX files keep the old rows through 2024-03-29. Later rows come from leeanson16/futures_systemTrade_fullCode develop afc749fc.
CNH and HKD run through 2026-12-24. The other FX files run through 2026-12-25.
