# Cyclone Track Forecasting Using Dynamically Guided Atmospheric Steering Winds

Research only, on past storms. Not an official forecast or warning.

## Abstract
Machine-learning models forecast North Atlantic cyclone movement 12 to 72 hours ahead. Version 1.8 reads ECMWF forecast winds along a path that follows those winds. On 2024-2025 storms its 72-hour error was 381 km, against 496 km for Version 1.7 (straight path), 23% lower (95% range of the gain: 63 to 167 km). The official NHC forecasts remain much more accurate (136 km against 276 km on the same cases).

## Research question
Does reading forecast winds along a path that follows them improve track forecasts, on storms not used to build the models?

## Status
- **Version 3.1 (1980-2022, all oceans) is the newest research model, frozen**; see the README. Against 3.0 on 2024-2025 it passed on the other five oceans (72 h: 270 to 249 km). On the Atlantic it was lower (261 to 247 km) but not clearly. NHC is still better.
- **Version 3.0 (trained on all oceans) is frozen**; see "Version 3.0" below. It passed on 2024-2025 against Version 2.0 (72 h: 327 to 261 km) and is still behind NHC. The results in the next sections are for Version 1.8.
- Version 1.9 (a different model mix for 48 and 72 h) is experimental. Its result is inconclusive.

## Data
- Storm positions: NOAA IBTrACS.
- Past weather (training): ERA5.
- Forecast winds 2016-2022: ECMWF forecasts from WeatherBench 2, 1.5 degree grid.
- Forecast winds 2024-2025: ECMWF ensemble control from dynamical.org, 0.25 degree source (from April 2024).
- Official forecasts for comparison: NHC archive files.

## Experimental design
- Models are blends of gradient boosting, ridge regression and a small neural network.
- Version choices used Atlantic 2019-2022: each test year was trained on earlier years only.
- Final test: saved models trained on 1980-2020 (1.6 was refitted on the same years), run on 2024-2025. No model was changed. The pass rule for 1.9 was written first (CHANGELOG, Step 36).
- 1.7 and 1.8 share the training years, fitting method and test cases. They differ in the wind factors: straight path, or follow-the-wind path (including where that path ends).
- Error: distance in km between forecast and real position. Ranges: 95%, from resampling whole storms.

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

**Repeated on a laptop** (models retrained there): 1.8 gave 45, 98, 226 and 384 km at 12, 24, 48 and 72 h, within 3 km of the table. 1.9 gave 216 and 366 km. Its gain over 1.8 was 10 km at 48 h (range -20 to -1) and 18 km at 72 h (-36 to +2), so it is still not clear at 72 h.

**Against NHC, same cases:**

| Ahead | Cases | NHC | 1.8 |
|---|---|---|---|
| 24 h | 448 | 55 | 79 |
| 48 h | 347 | 90 | 160 |
| 72 h | 255 | 136 | 276 |

## Six findings

| # | Finding | Evidence | Tested on | How sure |
|---|---|---|---|---|
| 1 | Forecast winds matter | 72 h: 638 km (1.6, none) to 496 km (1.7) | 2024-2025 | Clear: gain 85 to 202 km |
| 2 | The wind path matters | 72 h: 496 km (1.7) to 381 km (1.8) | 2024-2025 | Clear: gain 63 to 167 km |
| 3 | The path gain grows with time ahead | Gain 0, 9, 53, 115 km at 12, 24, 48, 72 h | 2024-2025 | Clear from 24 h; none at 12 h |
| 4 | Sharp turns are harder | 72 h: 512 km turning, 411 km straight | 2021-2022 | Not tested for chance |
| 5 | More data helps mainly its own ocean | East Pacific history and 2016-2018 forecasts added: East Pacific 72 h 354 to 257 km; Atlantic 422 to 417 km | 2019-2022 | East Pacific clear; Atlantic no clear change |
| 6 | A newer model mix is not clearly better | 1.9: 366 km, 1.8: 381 km at 72 h | 2024-2025 | Inconclusive |

On finding 5: East Pacific storms that cross the date line are not scored, and these test years have been used many times (CHANGELOG, Steps 39 to 41).

These findings do not claim new meteorology. Steering winds are a known cause of cyclone movement. The work measures their effect in this forecasting system.

## Forecast ranges (1.8)
Radius of a circle around the forecast position, set on 2019-2022 errors and checked on 2024-2025.

| Ahead | 50% target: radius, share inside | 80% | 90% |
|---|---|---|---|
| 24 h | 88 km, 57% | 160 km, 87% | 222 km, 94% |
| 48 h | 194 km, 54% | 356 km, 83% | 487 km, 92% |
| 72 h | 321 km, 50% | 612 km, 85% | 861 km, 94% |

The circles are close to their targets or slightly too big. The rule written beforehand (every share within 5 points) was missed at 24 h. One size per lead time: they do not say which forecast is harder.

## Could it run in real time?
Not as it is.

| Inputs | Number | Available at forecast time? |
|---|---|---|
| ECMWF forecasts and values made from them | 154 | Yes; only runs at least 6 h old are used |
| Storm position, movement, wind, pressure, date | 16 | Yes as early estimates; tests used the final, corrected records |
| ERA5 past weather | 81 | No: ERA5 arrives about 5 days late |

To run live, the ERA5 inputs need replacing with operational analysis or forecast values, followed by retraining and a new test. Because the tests used corrected storm records and ERA5, the errors here are probably lower than a live system would reach, and the comparison with NHC (which worked in real time) favours this model.

## Limitations
- NHC is much more accurate.
- Two seasons and at most 31 storms.
- The forecast source differs between 2016-2022 and 2024-2025.
- The model relies on ECMWF forecast winds.
- It does not run on live storms.
- The test was repeated on a second computer (below) by the same people, not by an independent group.

## GFS experiment
Running 1.8 with US (GFS) winds as well and averaging the two positions did not help: 72 h error 381 to 379 km on 2024-2025 (range of the change -17 to +17). See CHANGELOG, Steps 46-47.

## Later track experiments (CHANGELOG, Steps 48-56)
None passed its pre-written rule, so 1.8 is unchanged: correcting NHC's forecast, a deeper steering path, a wide height map, jet-stream winds, and adding 1.8 to the average of other models' paths. That average alone is far better than 1.8 (206 against 402 km at 72 h, 2019-2022).

Description only: before westward-moving storms turned east, the height field about 20 degrees to their north was about 28 m lower (a weaker ridge), comparing storms at similar latitudes.

## Following the storm in the forecast maps (CHANGELOG, Steps 57-67)
Finding the storm's low-pressure centre in ECMWF's forecasts, and correcting that path, is far more accurate than version 1.8. A frozen version with real-time inputs, checked on 2024-2025:

| Ahead | NHC | Frozen model | Found ECMWF path alone |
|---|---|---|---|
| 12 h | 35 km | 41 km | 44 km |
| 24 h | 55 km | 66 km | 67 km |
| 48 h | 90 km | 119 km | 115 km |
| 72 h | 136 km | 185 km | 170 km |

Same cases for all three. NHC is better at every hour. Most of the accuracy is ECMWF's; the learned correction helps a little at 12-24 h and not at 48-72 h. It is not yet a live system: there is no live forecast feed.

## Version 2.0: reading the winds a second time (CHANGELOG, Steps 68-72)
1.8 predicts a path, the forecast winds are read again along it, and a model with both sets of winds predicts again. ECMWF's storm position is not used. Frozen, then checked on 2024-2025 against saved 1.8:

| Ahead | 1.8 | Second reading |
|---|---|---|
| 12 h | 45 km | 43 km |
| 24 h | 98 km | 89 km |
| 48 h | 225 km | 189 km |
| 72 h | 381 km | 327 km |

On the NHC cases at 72 h: NHC 136, ECMWF path alone 170, second reading 226, 1.8 276 km. These years had been used before, and the model is not live.

## Version 3.0: training on all oceans (CHANGELOG, Steps 75-81)
Storm points from six ocean areas, 2016-2022, with southern hemisphere storms mirrored north-south. Inputs are the storm records and ECMWF forecast winds, read twice. On 2019-2022, each year trained on earlier years, training on all oceans clearly beat Atlantic-only training in the five other ocean areas, but not in the Atlantic at 72 h. The frozen model then passed on 2024-2025 Atlantic storms against Version 2.0: 48 h 189 to 169 km, 72 h 327 to 261 km (26 storms at 72 h). NHC (136 km at 72 h on its cases, against 194) and the ECMWF path alone (170 km) are still better. Why it beats 2.0 is not fully tested: an Atlantic-only model on the newer data also did better than 2.0 on 2019-2022.

## Future work
- Test on more independent storms, including 2023.
- Repeat the 2024-2025 test on a second computer.
- Study why turning storms and short forecasts (too little distance) happen.
- Estimate how uncertain each forecast is.

## Repeat the test
Run `train_v1_7.py`, `train_v1_8.py`, `train_v1_9.py`, then `test_new.py`. NHC columns need `get_nhc.py` first.
