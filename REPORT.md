# Research report: North Atlantic cyclone track forecasts

Research only, on past storms. Not an official forecast or warning.

## Question
Does following ECMWF forecast winds along a storm's likely path improve machine-learning track forecasts, on storms not used to build the models?

## Status
- **Version 1.8 is the main research model, frozen.**
- Version 1.9 (a different model mix for 48 and 72 h) is experimental.

## Data
- Storm positions: NOAA IBTrACS.
- Past weather (training): ERA5.
- Forecast winds 2016-2022: ECMWF forecasts from WeatherBench 2, 1.5 degree grid.
- Forecast winds 2024-2025: ECMWF ensemble control from dynamical.org, 0.25 degree source (from April 2024).
- Official forecasts for comparison: NHC archive files.

## Method
- Training: 1980-2020 storms. Version 1.8 is a blend of gradient boosting, ridge regression and a small neural network.
- Test: 2024-2025 Atlantic storms. The pass rule for 1.9 was written before the test (CHANGELOG, Step 36). No model was changed.
- Error: distance in km between forecast and real position.
- Uncertainty: 95% range from resampling whole storms.

## Results, 2024-2025

| Ahead | Cases | Storms | Simple guess | 1.6 | 1.7 | 1.8 | 1.9 |
|---|---|---|---|---|---|---|---|
| 12 h | 646 | 31 | 93 | 49 | 45 | 45 | - |
| 24 h | 646 | 31 | 241 | 130 | 107 | 98 | - |
| 48 h | 529 | 27 | 596 | 381 | 278 | 225 | 215 |
| 72 h | 423 | 26 | 1029 | 638 | 496 | 381 | 366 |

**1.8 against 1.7** (negative = 1.8 has less error):

| Ahead | Change, km | 95% range | Storms better / worse |
|---|---|---|---|
| 12 h | 0 | -1 to +1 | 18 / 13 |
| 24 h | -9 | -14 to -4 | 22 / 9 |
| 48 h | -53 | -72 to -34 | 21 / 6 |
| 72 h | -115 | -167 to -63 | 18 / 8 |

**1.9 against 1.8:** 10 km lower at 48 h (range -20 to 0) and 15 km lower at 72 h (-34 to +6). The gain is not clear, and it was absent at 48 h in 2025.

**Against NHC, same cases:**

| Ahead | Cases | NHC | 1.8 |
|---|---|---|---|
| 24 h | 448 | 55 | 79 |
| 48 h | 347 | 90 | 160 |
| 72 h | 255 | 136 | 276 |

## Limitations
- NHC is much more accurate.
- Two seasons and at most 31 storms.
- The forecast source differs between 2016-2022 and 2024-2025.
- The model relies on ECMWF forecast winds.
- It does not run on live storms.
- This test has not yet been repeated on a second computer.

## Repeat the test
Run `train_v1_7.py`, `train_v1_8.py`, `train_v1_9.py`, then `test_new.py`. NHC columns need `get_nhc.py` first.
