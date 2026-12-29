My portfolio
============

Jumbo markets plus the markets copied from leeanson16/futures_systemTrade_fullCode.

instruments.csv lists 102 jumbo markets and 12 added markets.
SOFR is already in the jumbo set, so SR3 is not added a second time.

costs.csv holds the full-code cost inputs for the 13 named markets,
from develop 0cee496e. MSCIEM spread 0.18 and PerBlock 2.07 are from
develop f387a18e:
  spread_cost is the stored spread in price points
  per_block_cost, percentage_cost, and per_trade_cost are the commission fields

Cash cost per contract = spread_cost * multiplier + commission.
MSCIEM spread is 0.18 and PerBlock commission is 2.07.

cost_screen.csv is the variable risk and combined cost screen for those 13 markets.
