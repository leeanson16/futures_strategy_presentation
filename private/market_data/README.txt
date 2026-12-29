Market data copied from leeanson16/futures_systemTrade_fullCode develop cf9184c1.

Exchange symbols and the full-code names:
  SR3 -> SOFR
  FEI -> EURIBOR
  SON -> SONIA3
  R   -> GILT
  CGB -> CAD10
  XT  -> AUS10
  Z   -> FTSE100
  HSI -> HANG
  AP  -> SPI200
  SB  -> SUGAR11
  CT  -> COTTON2
  MFS -> MSCIEM
  TFM -> GAS_NL

Each price file has one row per date: index, adjusted, underlying.
The carry file has index, PRICE, CARRY, PRICE_CONTRACT, CARRY_CONTRACT.
Where the source has several bars on a date, the daily price is the last bar at or before 23:00.
A bar after 23:00 belongs to the next date.

The jumbo SOFR file already ends on 2026-12-16, the same last date as the full-code SOFR file.
No later SOFR rows were appended, and private/jumbo_data/prices/sofr.csv was left unchanged.
The other twelve markets had no old file in this repo, so they were copied as new files.

AUS10 has no traded price on 1985-03-27. That date is omitted.
AUS10 has a roll calendar and price files, and no row in the full-code instrument config.
