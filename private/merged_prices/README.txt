Merged shipped and updated prices
================================
shipped_original/ holds the original shipped CSV files unchanged.
merged/ holds the same shipped rows, marked source=shipped, followed by
updated rows after the shipped end date, marked source=updated.
For sp500, us10, us5, us2, eurostx, and vix1, shipped adjusted prices are shifted
onto the current adjusted anchor, and the updated adjusted prices stay on that anchor.
Where the current file starts earlier than the shipped file, those earlier updated rows are kept.
gas.csv still shifts the updated adjusted prices onto the last shipped adjusted price.
sp500_micro.csv is the updated micro series only. It is not joined to shipped sp500.csv.
vix2, vix3, and the hourly files have no later update, so every row is source=shipped.

sp500.csv: shipped rows 10188, updated rows 1057, merged rows 11245, shipped end 2022-09-30 00:00:00, update SP500
us10.csv: shipped rows 10096, updated rows 1057, merged rows 11153, shipped end 2022-09-30 00:00:00, update US10
us5.csv: shipped rows 8722, updated rows 1033, merged rows 9755, shipped end 2022-11-03 00:00:00, update US5
us2.csv: shipped rows 5916, updated rows 1033, merged rows 6949, shipped end 2022-11-03 00:00:00, update US2
gas.csv: shipped rows 8071, updated rows 1075, merged rows 9146, shipped end 2022-09-09 00:00:00, update GAS-LAST
eurostx.csv: shipped rows 2256, updated rows 1048, merged rows 3304, shipped end 2022-11-03 00:00:00, update EUROSTX
vix1.csv: shipped rows 4169, updated rows 1033, merged rows 5202, shipped end 2022-11-03 00:00:00, update VIX
eur_fx.csv: shipped rows 6014, updated rows 363, merged rows 6377, shipped end 2022-11-03 23:00:00, update EURUSD
sp500_carry.csv: shipped rows 10434, updated rows 1072, merged rows 11506, shipped end 2022-09-09 00:00:00, update SP500
us10_carry.csv: shipped rows 10484, updated rows 1033, merged rows 11517, shipped end 2022-11-03 00:00:00, update US10
us5_carry.csv: shipped rows 8722, updated rows 1033, merged rows 9755, shipped end 2022-11-03 00:00:00, update US5
us2_carry.csv: shipped rows 5916, updated rows 1033, merged rows 6949, shipped end 2022-11-03 00:00:00, update US2
gas_carry.csv: shipped rows 8382, updated rows 1075, merged rows 9457, shipped end 2022-09-09 00:00:00, update GAS-LAST
eurostx_carry.csv: shipped rows 2256, updated rows 1048, merged rows 3304, shipped end 2022-11-03 00:00:00, update EUROSTX
vix1_carry.csv: shipped rows 4169, updated rows 1033, merged rows 5202, shipped end 2022-11-03 00:00:00, update VIX
sp500_hourly.csv: shipped rows 21094, updated rows 0, merged rows 21094, shipped end 2022-11-03 20:00:00, update none
us10_hourly.csv: shipped rows 18511, updated rows 0, merged rows 18511, shipped end 2022-11-03 20:00:00, update none
us2_hourly.csv: shipped rows 20511, updated rows 0, merged rows 20511, shipped end 2022-11-03 20:00:00, update none
vix2.csv: shipped rows 4169, updated rows 0, merged rows 4169, shipped end 2022-11-03 00:00:00, update none
vix2_carry.csv: shipped rows 4169, updated rows 0, merged rows 4169, shipped end 2022-11-03 00:00:00, update none
vix3.csv: shipped rows 4169, updated rows 0, merged rows 4169, shipped end 2022-11-03 00:00:00, update none
vix3_carry.csv: shipped rows 4169, updated rows 0, merged rows 4169, shipped end 2022-11-03 00:00:00, update none
sp500_micro.csv: shipped rows 0, updated rows 1892, merged rows 1892, shipped end , update SP500_micro
