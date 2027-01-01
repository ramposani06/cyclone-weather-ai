# Project notes: how this project grew

Read from top to bottom. Each step says **why** we did it, **what** we added and **what happened**.
New updates go at the bottom.

## How to read the scores

- All scores are for a forecast 24 hours ahead. **Track** is the position error in km. **Wind** is the wind speed error in knots. Lower is better.
- **Rapid** means rapid intensification: wind rises 30 knots or more. "92 caught / 205 false" means 92 real cases found and 205 wrong alarms.
- We choose settings on older years, then test on 2019-2025. Those test years have been looked at several times, so the scores are a little optimistic.

## Summary (North Atlantic, 3,120 cases; 140 rapid cases)

| Step | What was added | Track | Wind | Rapid caught / false |
|---|---|---|---|---|
| No weather data | storm position and movement only | 205.6 | 9.35 | 58 / 167 |
| Version 1 | weather around the storm | 175.9 | 8.88 | 85 / 233 |
| Version 1.1 | distance to land | 175.9 | 8.20 | 89 / 210 |
| Version 1.2 | storm history, model blends | 170.4 | 8.15 | 92 / 205 |
| Version 1.3 | three more wind factors | 168.6 | 7.93 | same as 1.2 |
| Version 1.4 | neural network added | 161.6 | 7.73 | same as 1.2 |

## Step 1: Version 1, add weather (Dec 22, 2026)
- **Why:** a storm's own movement does not tell what the air and sea around it will do.
- **Added:** ERA5 values for 1980-2025: steering winds, wind shear, humidity, sea temperature, pressure.
- **Result:** better track and wind than without weather, and more rapid cases caught, but also more false alarms.
- A local language model was tried for answering questions. It stated wrong facts, so plain code replaced it.

## Step 2: Version 1.1, add land (Dec 22)
- **Why:** we looked at the false alarms. About 1 in 4 were for storms within 200 km of land.
- **Added:** distance to land now and along the model's own forecast path (`land.py`).
- **Result:** wind error and false alarms went down.

## Step 3: Version 1.2, add storm history (Dec 22)
- **Why:** the model knew little about how the storm had been changing.
- **Added:** air pressure, earlier wind, speed changes, and a mix of two kinds of model (`extras.py`).
- **Result:** better track. Small gain in wind. The rapid gain over 1.1 is **not proven**.

## Step 4: ideas that did not clearly help (Dec 22)
- Tested on 2001-2018: longer history, shear and dry-air mixes, storm type, 12-hour weather change,
  water ahead of the storm, storm size. None were added.

## Step 5: Version 1.3, add more wind factors (Dec 22-23)
- **Why:** to find which other weather factors matter. We first tried many on a sample (2004-2018).
- **Added:** mid-level wind shear, rising air and low-level spin (`get_wind.py`, `wind_factors.csv.gz`).
- **Result:** track and wind improved, and resampling whole storms shows both gains are real.
- **Correction:** in the sample, mid-level shear seemed to remove many false alarms. On all years it did not.

## Step 6: try another ocean (Dec 23)
- **Why:** does an Atlantic model work on storms it has never seen?
- **Added:** North Indian Ocean data (`get_region.py`), 47 storms from 2019-2025. No retraining.

| | Simple guess | Atlantic model |
|---|---|---|
| Track, km | 155.6 | 183.8 |
| Wind, kt | 15.21 | 11.04 |

- **Result:** wind forecasts carried over well. Track was **worse than guessing** that the storm keeps moving the same way.

## Step 7: learn from Indian Ocean storms (Dec 23)
- **Why:** to fix the track problem from step 6.
- **Added:** North Indian Ocean data for 1980-2018 and a training script (`train_ni.py`).

| | Simple guess | Atlantic only | Indian only | Atlantic + Indian |
|---|---|---|---|---|
| Track, km | 155.6 | 183.8 | 120.9 | 118.1 |
| Wind, kt | 15.21 | 11.04 | 9.25 | 9.09 |
| Rapid caught / false (of 74) | - | 26 / 41 | 31 / 34 | 29 / 26 |

- **Result:** local data fixed the track problem. The extra help from Atlantic data is small and **not proven**.

## What is still weak
- Very fast strengthening is often under-forecast, and many rapid alerts are wrong.
- ERA5 is made after the event, so live forecasts would likely be worse.
- Not yet compared with official forecasts.

## Step 8: Version 1.4, add a neural network (Dec 23)
- **Why:** to see if a different kind of model finds things the trees miss.
- **Tried:** linear, Extra Trees, nearest neighbours, support vector and neural networks.
- **Added:** a small neural network (average of 3), mixed with the earlier models for track and wind. The mix was chosen on 2013-2018.
- **Checked:** track improved clearly in 2001-2006, 2007-2012 and 2013-2018. Wind improved clearly in the last two; in 2001-2006 the gain is **not proven**.
- **Result (2019-2025, on the project laptop):** track 168.6 to 161.6 km, wind 7.93 to 7.73 kt.
- **Not helped:** rapid intensification, so it did not change.
- One storm can still be worse: for Hurricane Lee (7 Sep 2023) the 1.4 track error was 127 km (1.3: 102 km).

## Step 9: East Pacific, and using more than one ocean (Dec 23)
- **Why:** to see how Version 1.4 does on an ocean it never saw, and whether more data helps.
- **East Pacific (2019-2025, 2,472 cases), trained on Atlantic only:** track 133.9 km (simple guess 139.0), wind 10.13 kt (simple guess 12.54). Wind carries over; track is barely better than guessing.
- **Adding North Indian data to training:** helped the Indian Ocean (track 119.0 to 116.9 km, wind 9.05 to 8.76 kt), almost no change for the Atlantic. Not checked for luck, so the Atlantic model stays as it is.
- **Fixed:** some storm records write longitude as 0-360, which left a few East Pacific rows without weather (`get_region.py`).

## Step 10: Version 1.5, longer forecasts, ranges and weakening alerts (Dec 23)
- **Why:** one number hides the risk, and 24 hours is only one step ahead.
- **Added:** 12, 48 and 72 hour forecasts, a range around the 24 hour forecast, and a rapid weakening alert. The 24 hour models did not change.
- **Result (2019-2025):** ranges held about as often as promised overall. The wind range missed most rapid strengthening cases (inside only 29%).
- **Also tried, not added:** other neural net sizes, a neural net for rapid strengthening (not proven), old weather factors and storm size (track got worse).

## Step 11: satellite cloud temperatures (Dec 23), not added
- **Why:** to see if cloud tops around the storm warn of fast strengthening.
- **Tried:** GridSat-B1 infrared numbers (temperature, cold cloud share, lopsidedness, change in 6 and 12 hours) for Atlantic storms 1980-2025 (`get_satellite.py`).
- **Result:** no clear gain. Wind 7.73 to 7.78 kt, track worse (161.3 to 164.0 km), rapid intensification gain **not proven**.
- **Next idea:** train an image model on the storm pictures, which keeps the cloud shape that simple numbers lose.

## Step 12: the model on other oceans (Dec 24)
- **Why:** to see if a model built for the Atlantic works elsewhere.
- **Data:** East Pacific, West Pacific, South Indian and South Pacific, 2019-2025 (`get_region.py`).
- **Two fixes needed first:**
  - South of the equator the factors are mirrored (north and south, spin, seasons).
  - Far-away longitudes are moved into the Atlantic range. With the real longitude, the Atlantic-only model did worse than a simple guess in the West and South Pacific. This fix was found on the West Pacific, then held on the South Pacific and South Indian.
- **Result, trained to 2018 on Atlantic + North Indian** (track km / wind kt / rapid intensification score, simple guess in brackets):

| Ocean | Track | Wind | Rapid score |
|---|---|---|---|
| East Pacific | 133 (139) | 9.8 (12.5) | 0.42 |
| West Pacific | 161 (229) | 10.3 (15.6) | 0.49 |
| South Indian | 162 (193) | 9.9 (14.0) | 0.37 |
| South Pacific | 197 (233) | 9.4 (13.4) | 0.40 |

- East Pacific kept its real longitude, because it is next to the Atlantic.
- **Atlantic-only training:** also beats the simple guess in all four (with the longitude fix). Adding North Indian data helps track in all four.
- **Not checked:** the differences between the two trainings were not tested for luck. The published model still trains on Atlantic only.
- **Known gap:** storm points near Australia (about 127E to 143E) have no weather, because the download boxes stop too early. They are left out of the South Indian and South Pacific results.

## Step 13: comparison with NHC forecasts (Dec 24)
- **Why:** a simple guess is an easy target. The National Hurricane Center (NHC) is the real standard.
- **Data:** NHC's official forecast (OFCL) and its climatology and persistence baseline (OCD5), 2019-2025 (`get_nhc.py`).
- **Same storms and times for all three**, tropical and subtropical cases only. Track km / wind kt:

| Ahead | Cases | This model | NHC official | NHC baseline |
|---|---|---|---|---|
| 12 h | 2155 | 50 / 6.0 | 41 / 5.3 | 82 / 7.1 |
| 24 h | 1971 | 126 / 9.1 | 64 / 7.6 | 177 / 11.1 |
| 48 h | 1532 | 325 / 14.9 | 110 / 10.2 | 378 / 17.1 |
| 72 h | 1154 | 544 / 18.1 | 164 / 11.4 | 549 / 20.3 |

- **Rapid intensification (24 h, 138 cases):** NHC caught 49 with 28 false alarms. At the same 28 false alarms this model caught 34.
- **Result:** beats NHC's baseline on track and wind (track at 72 h is about even). NHC's official forecast is better everywhere, by the most on long-range track.
- **This model had an easier job:** it used corrected storm positions and ERA5 weather made after the event. NHC forecasts live. A live version would likely be further behind.
- Run on a separate copy (newer scikit-learn, local storm file), so values differ slightly from the laptop.

## Step 14: ocean heat (Dec 24), not added
- **Why:** deep warm water gives a storm more energy than the surface temperature shows.
- **Tried:** Copernicus GLORYS12 ocean data for Atlantic storms 1993-2025, the day before each storm time: surface temperature, top 100 m temperature, depth of 26 C water and ocean heat (`get_ocean.py`).
- **Seen in the data (2015-2025):** storms strengthened rapidly in 0.5% of very low heat cases and 12% of high heat cases.
- **Result with all years:** no clear gain. Rapid intensification score 0.287 to 0.277 (2001-2018) and 0.423 to 0.415 (2019-2025). Wind 7.73 to 7.69 kt (**not proven**). Rapid weakening improved a little in 2001-2018 but not in 2019-2025.
- **Likely reason:** the model already uses sea temperature, which carries much of the same information.

## Step 15: where the model fails (Dec 24)
No change to the model. Atlantic 2019-2025, 3,120 cases, 24 hours ahead.
- **Track error grows:** 112 km below 20N, 270 km above 40N. Very fast storms: 277 km.
- **Wind error grows with strength:** depressions 4.7 kt, major hurricanes 13.8 kt. After a fast rise (past 12 h) it is 14.2 kt and the model forecasts too low (by 3.8 kt on average).
- **Big misses:** track over 300 km in 9.9% of cases, wind over 20 kt in 7.0%.
- **Missed rapid intensification (43 of 140)** came with less obvious signs than caught cases: slower past strengthening (5 against 12 kt), further north (23.5 against 17.8), more shear (7.7 against 5.0 m/s), less ocean heat (57 against 81).
- **Probabilities are fairly honest** up to 40%. Above 40% real cases were more common than predicted, but there are only 38 such cases.
- Differences between groups are descriptive; they were not tested for luck.

## Step 16: why northern track errors are large (Dec 24)
No change to the model. Atlantic 2019-2025, north of 40N, 366 cases, 44 storms.
- **Error:** 270 km, against 147 km further south. It is still far better than the simple guess (486 km). Storms there move faster (646 against 492 km in 24 h).
- **Changing steering winds:** northern error was 183 km when the steering wind changed little in the next 24 h, and 375 km when it changed a lot.
- **Sharp turns:** 337 km, against 234 km for storms already heading east.
- **Concentrated:** 10 of the 44 storms hold 55% of the northern error.
- **Likely cause:** the model sees only current weather. This uses later weather to diagnose, so it suggests the cause and does not prove it.
- **Next idea:** add real weather forecasts as inputs, choosing settings on older years.

## Step 17: recent changes in steering winds improve track (Dec 24)
- **Why:** northern and turning storms did badly, and the model saw only the current winds.
- **Tried:** 48 new track factors from past values only: how steering winds and 500 hPa height changed over the last 6, 12 and 24 hours, how the steering direction turned, and differences between wind levels.
- **Result, 2001-2018** (each block trained on earlier years only): 157.9 to 140.5 km (gain 15.0 to 20.0, storm resampling). All three blocks improved (16 to 19 km).
- **North of 40N:** 309 to 265 km. **Steering changes a lot:** 246 to 209 km. **Sharp turns:** 205 to 178 km.
- **2019-2025 (already seen, for information):** 161.3 to 142.2 km.
- **Leak check:** removing all later data left the new factors unchanged. As before, ERA5 is made after the event, so a live version would likely do worse.
- **Status:** tested, not yet in `train.py` or the saved model.

## Step 18: Version 1.6 added (Dec 24)
- **New files:** `steering.py` (the new factors) and `train_v1_6.py` (compares 1.6 with 1.5, then saves `cyclone_track_v1_6.joblib`).
- **Version 1.5 is unchanged:** `train.py` and its model files are the same. `predict.py` uses the 1.6 track and range circle only when the 1.6 file is there.
- **Only track changes** (24 h here; 12, 48 and 72 h in Step 19). Wind, rapid intensification and weakening are as before.
- **Checked on the development copy:** 2001-2018 157.9 to 140.5 km; 2019-2025 161.3 to 142.2 km; range circle held 90%; storms in their first 24 h (blank factors) 141.5 to 129.9 km.
- **To do:** run `train_v1_6.py` on the project laptop and record its numbers here.

## Step 19: 1.6 at longer ranges, and against NHC (Dec 24)
- **12, 48 and 72 h track also improved**, now part of `train_v1_6.py`. 2001-2018: 61 to 56 km, 431 to 398 km, 731 to 703 km (all clear by storm resampling).
- **Same NHC cases as Step 13, track km:**

| Ahead | 1.5 | 1.6 | NHC official | NHC baseline |
|---|---|---|---|---|
| 12 h | 50 | 45 | 41 | 82 |
| 24 h | 126 | 111 | 64 | 177 |
| 48 h | 325 | 302 | 110 | 378 |
| 72 h | 544 | 516 | 164 | 549 |

- NHC is still clearly better, and this model had an easier job (see Step 13).
- **Not helped by the new factors:** wind, rapid intensification and weakening (tested, no clear change).

## Research rules from Version 1.6 on
- **Fairness:** this model uses corrected storm records and weather data made after the event. NHC only had what was known at forecast time, so this is not a live, like-for-like comparison.
- **One result does not carry over:** better track does not mean better wind or rapid intensification.
- **Same benchmark:** compare versions on the same storms, forecast start times and scoring method.
- **Reproducibility:** keep each model file with its code commit, settings and scikit-learn version.
- **Status:** 1.6 is tested on the development copy only. It is still to be run on the laptop before the next experiment.

## Step 20: why errors grow, and what drives them (Dec 24)
Analysis only; version 1.6 is unchanged. Unless marked, tested on 2001-2018, each block trained on earlier years. Uncertainty is from resampling storms. The test scripts are not yet in this repository.

**1. Why does 72 h error grow?** Hypothesis: small direction errors add up.
- Track error at 12, 24, 48, 72 h: 56, 140, 398, 703 km. Direction error (median): 6, 8, 12, 16 degrees.
- The forecast distance also falls short: 98%, 96%, 93%, 91% of the real distance.
- Large steering changes roughly double the error at every range (72 h: 520 km when steering changes little, 854 km when it changes a lot). This uses the later weather, only to explain errors.
- Storms that turned out to speed up a lot: the 72 h forecast covers 64% of the distance (partly expected, since this group is picked afterwards).
- Reading: both direction and speed matter. Missing knowledge of future steering is the likely cause, not yet proven.

**2. Recurvature.** Storms still moving west that later move east.
- 24 h: 1.5 caught 172 of 335 (69 false), 1.6 caught 198 (76 false).
- 72 h: 1.6 caught 393 of 590 (204 false). Error 848 km for these, 518 km for storms that stayed westward.

**3. Which wind level matters?** A reduced model (storm movement and winds only), 24 h track km:
no winds 198, 200 hPa 189, 850 hPa 175, 500 hPa 173, 700 hPa 167, 850+700 165, 700+500 160, 850+700+500 157, all four 154. Each added level helped.

**4. Which factor groups matter?** Extra track error (km) when a group is removed:

| Removed | 24 h | 72 h |
|---|---|---|
| Recent changes (1.6 factors) | 17.5 | 28.8 |
| All winds, now and changes | 10.9 | 11.1 |
| 500 hPa height and its changes | 9.7 | 12.7 |
| Past movement of the storm | 8.4 | 12.2 |
| Spin and rising air | 1.2 | 5.0 (not clear) |
| Humidity, sea temperature, wind shear, storm strength | none | none |

Groups overlap, so the numbers do not add up. No factor was removed from 1.6.

**5. Wind at 24 h.** By what is known at the start, bias is within about 1 kt; error is largest for strengthening storms (12.1 kt) and major hurricanes (12.8 kt). Storms that went on to strengthen by 15 kt or more were forecast +10 against +23 real.

**6. Against NHC, storm by storm (2019-2025, already seen).** Storms with 4 or more cases:
- 24 h, 103 storms: this model better on 6, similar (within 10%) on 7, NHC better on 90.
- 72 h, 71 storms: better on 1, similar on 3, NHC better on 67.
- The gap is largest for sharp turns (24 h: 155 vs 73 km) and north of 35N (143 vs 65 km).

**Decision:** nothing changes in the model. Next: test whether forecast winds available at the time reduce the 48 and 72 h errors (choose on older years; final check on future storms).

## Step 21: forecast winds help the track (Dec 25)
Experiment only; no released model changed. Data: archived ECMWF HRES forecasts from WeatherBench 2, 2016-2022 (`get_forecast.py`), each from a run at least 6 h old, read where the storm was and where it would be if it kept its motion. 12 h height and wind check against ERA5 at the same time: steering winds correlate above 0.99.

- Each test year was trained on earlier years only. "1.6" here is the 1.6 recipe trained the same way, so its numbers differ from Steps 19 and 20.
- Three ways of adding forecasts were tried: a correction on top of 1.6, a model trained only on 2016 onwards, and the 1.6 recipe with forecast columns added (blank before 2016). The third was chosen on 2019-2020 (best or close at all ranges).

| Track km | 2019-2020 (choosing) 1.6 to new | 2021-2022 (check) 1.6 to new | NHC cases 2021-2022: 1.6 / new / NHC |
|---|---|---|---|
| 12 h | 52.9 to 49.0 | 59.2 to 55.3 | 46 / 44 / 42 |
| 24 h | 140.8 to 118.4 | 153.6 to 127.7 | 113 / 91 / 61 |
| 48 h | 393 to 303 | 408 to 327 | 280 / 213 / 96 |
| 72 h | 681 to 540 | 650 to 527 | 458 / 329 / 142 |

- On 2021-2022 the gain is clear by storm resampling at all four ranges.
- **Limits:** 2019-2022 had already been looked at in earlier diagnostics; only 35 storms in the 24 h check (28 at 72 h); only track was tested; a final test needs new storms. Live use would need current forecasts, not yet built. The comparison script is not yet in this repository.

## Step 22: Version 1.7, forecast winds (experimental, Dec 25)
- New files only: `forecast.py`, `data_v1_7.py`, `train_v1_7.py`, `predict_v1_7.py`, `forecast_features.csv.gz`, `results_v1_7.txt`. Version 1.6 files are unchanged.
- Same recipe as 1.6 with forecast columns added. A full run on the development copy reproduced the Step 21 table (see `results_v1_7.txt`).
- The saved model is trained on 1980-2020, so replays of 2021-2022 are out of sample.
- Replay example, IDA 2021-08-27 12:00: error 46, 114, 204, 274 km at 12, 24, 48, 72 h. One storm, shown as an example only.
- Not yet run on the laptop. Next milestone: a test on new storms, which needs a source of current forecasts.

## Step 23: Version 1.6 reproduced on the laptop (Dec 25)
- Python 3.13, scikit-learn 1.6.1. Training took about 6 minutes.
- 2001-2018, 24 h track: 157.9 to 140.4 km (development copy: 140.5). 2019-2025: 161.6 to 142.3 km (142.2). Range circle 90%.
- 2019-2025 at 12, 48, 72 h: 54, 394, 658 km.
- LEE 2023-09-07: 24 h track error 112 km, rapid intensification alert 48% (it did intensify). Wind forecast 87 kt against 135 real, still a weakness.
- 1.7 is not yet run on the laptop.

## Step 24: Version 1.7 reproduced on the laptop (Dec 25)
- Python 3.13, scikit-learn 1.6.1. Training took about 23 minutes.
- Track km, 1.6 to 1.7, 2021-2022: 12 h 59.2 to 55.5, 24 h 153.7 to 127.7, 48 h 407 to 328, 72 h 650 to 527.
- 2019-2020: 52.8 to 49.1, 140.7 to 118.3, 393 to 304, 680 to 539.
- All within about 2 km of the development copy. Still experimental: a test on new storms is needed.

## Step 25: why Wanda (2021) and Nicole (2022) failed at 72 h (Dec 25)
- Forecast winds are read where the storm would be if it kept moving the same way. For turning or looping storms that is often the wrong place (Wanda: 1,322 km off on average).
- All 2021-2022 cases, 72 h: error is 334 km in the quarter where the reading place is closest to the real position, and 810 km in the quarter where it is farthest. This is a link, not proof: hard storms also cause both.
- Idea to test: read the winds along a path that follows the forecast winds, 12 hours at a time. Needs a new download. Choose on 2019-2020.

## Step 26: following the forecast wind helps a lot (Dec 25)
Experiment only; no released model changed. Data: `get_follow.py`, 2016-2022. Each test year was trained on earlier years only.
- Position alone, 2019-2020, 72 h: assuming the same motion misses by 1,040 km; following the forecast wind misses by 634 km.
- Two model versions: follow factors added to 1.7, or replacing its straight-path factors. The second was chosen on 2019-2020 (marginally lower overall).

| Track km | 2019-2020: 1.7 to new | 2021-2022: 1.7 to new | NHC cases 2021-2022: 1.7 / new / NHC |
|---|---|---|---|
| 12 h | 49.0 to 48.4 | 55.3 to 53.1 | 44 / 44 / 42 |
| 24 h | 118.4 to 110.3 | 127.7 to 114.2 | 91 / 86 / 61 |
| 48 h | 303 to 248 | 327 to 251 | 213 / 175 / 96 |
| 72 h | 540 to 412 | 527 to 434 | 329 / 289 / 142 |

- Gains over 1.7 at 24, 48 and 72 h are clear by storm resampling in both periods; at 12 h they are small.
- Wanda, 72 h: 718 to 612 km. Nicole: 902 to 702 km (8 cases).
- **Limits:** the idea came from looking at 2021-2022 storms, so that period is not a clean check. 2019-2020 was not used to find the idea. A real test needs new storms. Track only.

## Step 27: Version 1.8 added (experimental, Dec 25)
- New files only. A full run on the development copy reproduced the Step 26 table (`results_v1_8.txt`). In the NHC-case table of 1.8 the saved model (trained to 2020) gives 302 km at 72 h; Step 26, trained year by year, gave 289.
- Storm by storm (saved model, 2021-2022): 1.8 beats NHC on 4 of 32 storms at 24 h and 3 of 20 at 72 h (1.7: 6 and 1 on the laptop).
- Still failing: Wanda from 2021-11-03 12:00, 72 h error 1,188 km.
- Not yet run on the laptop.

## Step 28: Version 1.8 reproduced on the laptop (Dec 25)
- Python 3.13, scikit-learn 1.6.1. Training took about 33 minutes.
- Track km, 1.7 to 1.8, 2021-2022: 12 h 55.5 to 53.2, 24 h 127.7 to 114.2, 48 h 328 to 251, 72 h 527 to 432.
- 2019-2020: 49.1 to 48.3, 118.3 to 110.2, 304 to 247, 539 to 414.
- `test_v1_8.py`, NHC cases: 44, 87, 177, 303 km (NHC 42, 61, 96, 142).
- All within about 2 km of the development copy. Still experimental.

## Step 29: forecast winds tried for strength, no clear gain (Dec 25)
- Added forecast shear, 500 hPa height, 200 hPa wind and path position (now, +12 h, +24 h) to the 24 h wind, rapid intensification and rapid weakening models. Test years 2019-2022, each trained on earlier years.
- Wind error, kt: 2019-2020 (choosing) 7.98 to 8.20, worse; 2021-2022 7.37 to 7.12, not clear. Training only on 2016 onwards was worse.
- Rapid intensification and weakening: no clear change (only 48 and 28 intensification events).
- Nothing kept. Track versions are unchanged.

## Step 30: Version 1.8 checked on the East Pacific
- Why: the follow-the-wind idea came from looking at Atlantic storms, so another ocean is a fairer check.
- Data: ECMWF forecasts 2019-2022 for the East Pacific (get_ep.py, run on Kaggle).
- Result (trained on Atlantic only): 1.8 beat 1.7 at 48 h (253 to 229 km) and 72 h (395 to 354 km). No clear change at 12 or 24 h.
- Also: adding two East Pacific years (2019-2020) to training cut the 2021-2022 errors further (72 h: 349 to 283 km for 1.8).
- Full table: results_ep_v1_8.txt. Not yet compared with NHC there.

## Step 31: does East Pacific data help the Atlantic? No clear change
- Version 1.8, Atlantic test years 2020-2022, trained on Atlantic only or on Atlantic plus East Pacific (2019 up to the year before the test).
- Track km, Atlantic only to both: 12 h 50.2 to 50.0, 24 h 108.2 to 108.3, 48 h 248.4 to 248.5, 72 h 426.1 to 428.2.
- No difference is clear (resampling whole storms). Only one to three East Pacific years were available.
- Nothing changed in Version 1.8. To check again when the older East Pacific data is ready (older years have no forecast winds).

## Step 32: next experiment, rules set before running (Dec 25)
Version 1.8 is kept and stays frozen until this is evaluated.

Next milestone
- Finish downloading East Pacific historical weather data (1980-2018) through Colab.
- Add it to the training data.
- Keep the test period unchanged: 2019-2022.
- Rerun the evaluation for East Pacific and Atlantic storms, and compare with Version 1.8.

What counts as an improvement
- Lower track error at 48 h and 72 h.
- Uncertainty ranges from resampling whole storms.
- The range of the improvement must exclude zero.
- Each basin is judged on its own.
- The test period and these rules do not change after results are seen.

The 1980-2018 data is more training data, not more test data. It has no forecast winds.

## Step 33: what kind of track error is left in 1.8 (Dec 25)
Analysis only; no model changed. Saved 1.7 and 1.8 models (trained to 2020) on 2021-2022, Atlantic and East Pacific.
- Along-track (too far or too short) and cross-track (sideways) errors are about equal at every range. Atlantic 72 h: 292 and 276 km. Speed and direction both matter.
- Atlantic forecasts tend to be short (72 h: 72 km behind on average). The East Pacific shows no steady bias of this kind.
- Sharp turns are hardest (Atlantic 72 h: 512 km against 411 km for straight storms). Turn groups are known only afterwards.
- Atlantic 72 h: 1.8 beats 1.7 on 21 of 28 storms (24 h: 24 of 35). Removing any one storm keeps the gain (91 to 117 km).
- Limits: these years were already looked at; differences between groups were not tested for luck; some groups have few storms.

## Step 34: other models and a "correct the wind path" target (Dec 25)
Experiment only; no released model changed. 1.8 factors, each test year trained on earlier years.
- Tried 7 model types, and 3 models that learn only the correction to the follow-the-wind position. The mix was chosen on Atlantic 2019-2020.
- Chosen mix: trees 0.18, ridge 0.09, net 0.18, correction trees 0.18, correction net 0.36.
- Atlantic 2021-2022, 1.8 to new: 24 h 114.2 to 108.4, 48 h 250.8 to 233.3, 72 h 434.2 to 394.3 km (all clear by storm resampling).
- East Pacific 2019-2022 (not used for choosing): 48 h 229.3 to 216.9, 72 h 354.0 to 324.2 km (clear). 24 h got worse, 98.3 to 105.5 km (clear).
- East Pacific 72 h: better on 33 of 60 storms, so the gain is not spread as widely as the average suggests.
- Limits: 2021-2022 had been looked at before; 12 h not tested; test scripts not yet in this repository; not compared with NHC.

## Step 35: Version 1.9 added (experimental, Dec 25)
- New files only: `train_v1_9.py`, `test_v1_9.py`, `predict_v1_9.py`, `results_v1_9.txt`. Version 1.8 is not changed.
- Used for 48 and 72 h only; 12 and 24 h stay with 1.8.
- A full run of the new training script on the development copy reproduced the Step 34 numbers.
- Storms better/worse against 1.8, 72 h: Atlantic 2021-2022 22/6, East Pacific 33/27.
- Not a validated improvement. No tuning on the East Pacific results. Next: 2023-2025 with nothing changed.
- Not yet run on the laptop.

## Step 36: rules for the 2024-2025 test, set before seeing results (Dec 25)
- Data: `get_new.py`, Atlantic storms 2024-2025, ECMWF IFS control forecasts from dynamical.org, averaged to the 1.5 degree grid used in training. This is a slightly different forecast source from 2016-2022.
- Models: the saved 1.7, 1.8 and 1.9 models trained on 1980-2020. No setting, weight or factor changes.
- 1.9 passes if its 48 h and 72 h errors are lower than 1.8 and the range from resampling whole storms excludes zero. Each range is reported either way.
- 2023 is also available (ECMWF open data on Amazon, 0.4 degree, from 18 Jan 2023) but needs a separate download script.

## Step 37: 2024-2025 result (Dec 25)
- 1.8 holds up on storms it never saw: better than 1.7 at 24, 48 and 72 h (clear).
- 1.9 does not pass the rule set in Step 36: 48 h 225 to 215 and 72 h 381 to 366, but both ranges include zero. It stays experimental.
- NHC is still much better (72 h, same cases: 136 km against 276 for 1.8).
- Full table: results_new_2024_2025.txt.

## Step 38: East Pacific 2016-2018 forecast download prepared, and a gap found
- get_ep_old.py and storms_EP_2016_2018.csv.gz, chosen by the same rule as the 2019-2022 list.
- Gap: that rule keeps only western longitudes written as negative numbers. In 2019-2022 it left out 565 of 2,543 points, from storms stored with 0-360 longitudes (they cross the date line).
- So the East Pacific results (Steps 30, 31, 33, 34) do not include those storms. Atlantic results are not affected.

## Step 39: East Pacific 1980-2018 added as training data (rules of Step 32)
- East Pacific, 2019-2022: clear improvement. 48 h 229 to 188 km, 72 h 354 to 307 km (ranges exclude zero).
- Atlantic, 2019-2022: no clear change. 48 h 249 to 247 km, 72 h 422 to 419 km.
- Version 1.8 is unchanged. The Atlantic model does not use this data.
- Limits: date-line storms are not scored (Step 38). About 27% of the added rows have no weather values (storm positions west of the date line, outside the download area). These test years had been looked at before.
- Full table: results_ep_1980_2018.txt.

## Step 40: rules for adding East Pacific 2016-2018 forecasts, written before running
- New training set: Atlantic + East Pacific 1980-2018, now with forecast winds for East Pacific 2016-2018 (get_ep_old.py).
- Same factors and fitting as 1.8. Same test years, 2019-2022.
- Compared with the Step 39 model (to see what the forecasts add) and with frozen 1.8.
- An improvement needs lower error at 48 and 72 h, with the 95% storm-resampled range excluding zero. Each ocean is judged on its own.
- These test years have now been used many times, so even a clear result here needs a new test before changing 1.8.

## Step 41: East Pacific 2016-2018 forecasts added (rules of Step 40)
- East Pacific, 2019-2022: clear improvement on top of Step 39. 48 h 188 to 167 km, 72 h 307 to 257 km. Against frozen 1.8: 229 to 167 and 354 to 257 km.
- Atlantic: no clear change. 72 h 419 to 417 km (422 km for 1.8).
- Version 1.8 is unchanged. No new model was released. Full table: results_ep_forecasts_2016_2018.txt.
- Limits: these test years have been used many times; date-line storms are not scored; NHC was not compared for the East Pacific.

## Step 42: 2024-2025 test repeated on the laptop
- Models 1.7, 1.8 and 1.9 retrained there, then test_new.py.
- 1.8: 45, 98, 226, 384 km at 12, 24, 48, 72 h (first run: 45, 98, 225, 381).
- 1.9 against 1.8: 48 h -10 km (range -20.1 to -0.7), 72 h -18 km (-36.1 to +2.1). At 48 h the range now just excludes zero (before: +0.3); at 72 h it still includes zero. 1.9 stays experimental.

## Step 43: rules for forecast ranges on 1.8, written before computing them
- A circle around the forecast position meant to contain the real position 50%, 80% or 90% of the time.
- One radius for each lead time (12, 24, 48, 72 h), taken from 1.8 errors on 2019-2022, each year predicted by a model trained on earlier years.
- Check on 2024-2025 (not used to set the radius). Success: every share is within 5 points of its target at 24, 48 and 72 h. All shares are reported either way.

## Step 44: forecast ranges for 1.8, result
- Did not fully meet the Step 43 rule. At 24 h the 50% and 80% circles held 57% and 87%, 7 points over target. All other shares at 24, 48 and 72 h were within 5 points.
- The miss is on the safe side (circles slightly too big). Radii were not adjusted after seeing 2024-2025.
- Table: results_ranges_v1_8.txt. Script: ranges_v1_8.py.

## Step 45: real-time input audit of 1.8
- 81 of the 251 inputs come from ERA5, which is not available at forecast time. Details in REPORT.md.

## Step 46: GFS experiment, rules written before downloading
- Frozen 1.8 models are run twice: with ECMWF winds (as now) and with GFS winds (get_gfs.py, 2024-2025). Nothing is retrained.
- Combined forecast: the simple average of the two positions, equal weight, not tuned.
- Success: the combined forecast has lower error than ECMWF-only 1.8 at 48 and 72 h, on the same cases, with the storm-resampled 95% range excluding zero.
- Also reported: GFS-only error, and whether cases where the two disagree more have larger errors.
- 2024-2025 has been used before to check 1.8, so this is a second use of those years.

## Step 47: GFS experiment result: not passed
- ECMWF-only against the ECMWF + GFS average: 48 h 225 to 225 km (-4.7 to +6.7), 72 h 381 to 379 km (-17 to +17). No clear gain, so 1.8 stays as it is.
- GFS alone: 238 and 405 km at 48 and 72 h (the model was trained on ECMWF winds, so this is not a test of GFS itself).
- When the two runs disagreed more, errors were a little larger at 72 h (342 km in the closest quarter, 423 km in the farthest). A weak link (correlation 0.18), not tested for luck.
- Files: get_gfs.py, test_gfs.py, results_gfs.txt.

## Step 48: can NHC's errors be predicted? Rules written before any result
- Idea: keep NHC's official forecast and add a small predicted correction.
- Choose the method using 2019-2022 only (leave one year out; for each case the 1.8 forecast comes from a model that did not train on that year). Methods: (A) move part of the way from NHC towards 1.8, (B) linear correction, (C) small boosted trees.
- Then check the chosen method once on 2024-2025 (years already used before, so this is not a fresh test).
- Pass: beats NHC at 48 and 72 h on the same cases, storm-resampled 95% range excluding zero. 1.8 stays frozen.
- So the model cannot fix NHC's starting position with the corrected record, 1.8 is used only as a movement (km east, north), compared with NHC's movement from the position NHC had then.
- Also list where NHC and 1.8 have larger errors, on 2019-2022.

## Step 49: NHC correction result: not passed
- Chosen on 2019-2022: linear correction (B). On 2024-2025: 48 h 89.7 to 89.0 km (-9.7 to +7.9), 72 h 136.3 to 132.8 km (-12.4 to +4.5). No clear gain.
- 1.8's weak spots (72 h, 2019-2022): north of 30N 370 km (NHC 158), moving east 397 km (NHC 180), against 304 km (NHC 161) for all cases.
- Idea to test, not yet shown: deeper steering for northern storms. 1.8 already sees 200 hPa winds along its path, but the path itself follows only 850-500 hPa, and 400-300 hPa winds are not used.
- Files: test_nhc_fix.py, results_nhc_fix.txt.

## Step 50: deeper steering path. Rules written before the data was downloaded
- Add to 1.8's factors: 400, 300 and 250 hPa forecast winds, and a second path that follows the average 850-300 hPa wind. One design only.
- Test on 2019-2022, each year trained on earlier years only, against 1.8 on the same cases.
- Pass: better at 48 and 72 h over all cases, storm-resampled 95% range excluding zero. North of 30N and moving east are reported but do not decide.
- The idea came from errors seen on 2019-2022, so a pass would still need a check on later years.
- Files: get_deep.py, test_deep.py.

## Step 51: plan for further track experiments, one at a time
1. Deeper steering winds (Step 50). 2. Wider height map (ridges, troughs). 3. Upper winds far from the storm (jet stream). 4. Other models' forecast tracks, as a separate combined version.
- Each gets its own written pass rule first. Development uses 2019-2022.
- 2023 is kept aside as a final check: no forecast-based track version has been tested on it. It is used once, at the end.

## Step 52: deeper steering path result: not passed
- All cases, 2019-2022: 48 h 249.2 to 247.9 km (-10.2 to +7.3), 72 h 422.2 to 425.8 km (-14.3 to +22.4). No clear change, also north of 30N and moving east.
- 1.8 is kept. Files: results_deep.txt, deep_follow.csv.gz.

## Step 53: wider height map, then jet stream. Rules written before the data was downloaded
- One download (get_wide.py): forecast 500 hPa height and 200 hPa wind at points 10 degrees apart around the storm's starting position (10 south to 20 north, 30 west to 30 east), at 0, 24, 48 and 72 h.
- Two separate tests, each against 1.8: "height" (height minus the height at the storm), then "jet" (200 hPa winds).
- Same pass rule as Step 50: better at both 48 and 72 h on 2019-2022, storm-resampled 95% range excluding zero. A pass still needs a later check.

## Step 54: wide maps result: neither passed
- Height map, 2019-2022: 48 h 249.2 to 242.4 km (-14.3 to +0.5), 72 h 422.2 to 417.1 km (-18.9 to +8.7). Small gain, could be luck.
- Jet (200 hPa winds): 72 h 422.2 to 443.9 km (+2.1 to +41.3). Worse.
- Description only (turns.py, 2016-2022, matched by starting latitude): before westward storms turned east, height about 20 degrees to their north was about 28 m lower (weaker ridge). Many points were compared, so read single stars with care.
- 1.8 is kept. Files: turns.py, results_turns.txt, results_wide_height.txt, results_wide_jet.txt, wide_maps.csv.gz.

## Step 55: other models' storm paths, a separate combined version. Rules written before the data was downloaded
- get_models.py: forecast tracks of other weather models from NHC's public a-decks, 2019-2022, only the early ("I") versions a forecaster has at the time. No NHC official or consensus forecasts.
- No weights are tuned. "Models" = equal average of the outside models' movements. "Combined" = the same average with 1.8 added as one more member. At least 2 outside models per case.
- 1.8 is used as in Step 48: from a model that did not train on that year, as a movement from the position NHC had then.
- Pass: Combined beats Models at 48 and 72 h on the same cases, storm-resampled 95% range excluding zero. This asks whether our model adds anything to the others.
- Also report 1.8 alone, each outside model and NHC. 2023 stays aside.

## Step 56: other models' storm paths result: not passed
- Adding 1.8 to the average of the other models, 2019-2022: 48 h 129.1 to 128.8 km (-3.1 to +2.6), 72 h 205.6 to 207.9 km (-3.5 to +8.1). No gain at the hours in the pass rule.
- The models' average alone is far better than 1.8 at 72 h (206 against 402 km) and close to NHC (same cases: 166 against 162 km).
- 12 and 24 h (not in the rule): adding 1.8 helped by about 2 km. 1.8 uses the corrected storm record, which is not available live, so this is not evidence of a live gain and not evidence of beating NHC.
- 2023 was not used.
- Files: test_models.py, results_models.txt, results_models_cases.csv, model_tracks.csv.gz.

## Step 57: find the storm inside the forecast maps. Rules written before the data was downloaded
- get_center.py: follow the low-pressure centre every 6 h in ECMWF's 0.25 degree sea-level pressure forecasts, starting at the observed position at T, using a run at least 6 h old. If no clear low is found, the storm is "lost" from then on.
- Two designs only. A: add the found movement to 1.8's factors. B: predict the correction to the found path (trained from 2016); where lost, use 1.8.
- Each year trained on earlier years only. Choose A or B on 2019-2020 (48 and 72 h), then check on 2021-2022.
- Pass: the chosen one beats 1.8 at 48 and 72 h on 2021-2022, storm-resampled 95% range excluding zero. The found path alone is reported too.

## Step 58: storm found in the forecast maps: PASSED on 2021-2022
- Chosen on 2019-2020: B (learn a correction to the found path; 1.8 where the storm is lost).
- 2021-2022 check: 48 h 250.8 to 145.1 km (-136 to -72), 72 h 434.2 to 243.7 km (-258 to -121). First clear track gain since 1.8.
- Most of the gain is ECMWF's own forecast: the found path alone is 124.5 and 194.7 km on the cases where the storm was found (93-96% of cases, so not the same cases as B). At 48 and 72 h the correction is not shown to improve on the found path.
- Next: check on later years before naming a new version. 1.8 files are unchanged.

## Step 59: found path averaged with other models. Rules written before running
- No tuned weights. "Others" = equal average of the other models' movements, without ECMWF (EMXI), at least 2 per case. "Plus found" = the same average with the found ECMWF path (Step 57, no correction) added as one more member.
- 2019-2022, same cases. Pass: Plus found beats Others at 48 and 72 h, storm-resampled 95% range excluding zero. NHC on the same cases is reported.
- Also a description of where the found path misses most (no pass rule).

## Step 60: found path with other models: PASSED
- Adding the found ECMWF path to the other models' average: 48 h 131.4 to 126.6 km (-6.5 to -3.3), 72 h 207.4 to 197.9 km (-13.0 to -6.1).
- Against NHC on the same cases: 72 h 161.0 against 162.1 km (-7.3 to +4.9). No clear difference; this is not beating NHC.
- This is an equal average of weather-model paths; 1.8 is not in it. Needs a check on other years.
- Large misses of the found path (72 h): worst tenth of cases gives 31% of all error; bigger when the forecast started 75 km or more off (263 against 205 km within 25 km).
- Files: test_found_models.py, results_found_models.txt.

## Step 61: can the ERA5 inputs be dropped? Rules written before running
- ERA5 arrives about 5 days late, so it blocks live use. "Live-style" = the Step 57 design B with the 81 ERA5 inputs removed (storm records, ECMWF forecast and found path only). Same years and cases as design B with ERA5.
- Pass: on 2019-2022 pooled, at 24, 48 and 72 h the upper end of the storm-resampled 95% range of (live-style minus B) is below 5% of B's error.
- This does not make the model live: the storm records used are still the corrected ones.

## Step 62: ERA5 inputs dropped: PASSED
- 2019-2022, live-style against B: 24 h 80.4 to 81.6 km (-0.7 to +3.2), 48 h 150.3 to 148.8 (-6.3 to +2.9), 72 h 248.3 to 246.0 (-9.8 to +5.1). All inside the limit set in Step 61.
- The 81 ERA5 inputs are not needed with the found path. Still not live: corrected storm records, and no live forecast feed yet.
- Files: test_live.py, results_live.txt.

## Step 63: test with real-time storm positions. Rules written before running
- The Step 61 model, without the two pressure inputs (real-time pressure is not in our NHC file). Trained on earlier years as before.
- At test time, position, movement and wind come from NHC's real-time values (CARQ) at T and before, not the corrected record. The forecast starts from the real-time position. 2019-2022.
- Report: error with corrected and with real-time inputs; NHC and its CLIPER5-type baseline (OCD5) on the same cases.
- "Holds up" if with real-time inputs it still beats 1.8 (given corrected inputs) at 48 and 72 h, storm-resampled 95% range excluding zero.
- Still not real-time: forecast winds are read, and the storm search starts, at the corrected position.

## Step 64: real-time positions: holds up
- 2019-2022, corrected to real-time inputs: 24 h 79.3 to 84.3 km, 48 h 148.2 to 152.8, 72 h 242.0 to 246.0. At 12 h 44.3 to 52.8.
- Still beats 1.8 with corrected inputs at 48 and 72 h (-80.5 and -157.3 km). At 12 h it is worse than 1.8 with corrected inputs.
- NHC is clearly better at every hour (72 h 161 against 196 km on the same cases). Far better than the CLIPER5-type baseline (548 km).
- Limit: forecast winds and the storm search still use the corrected position.
- Files: test_realtime.py, results_realtime.txt.

## Step 65: 2024-2025 check of the frozen live-style model. Rules written before the download
- Frozen now (freeze_live.py, frozen_live.joblib): the Step 63 model (storm records without pressure, ECMWF forecast, found path), trained on data up to 2022. Forecast-era training years: 2016-2022. No changes after results.
- 2024-2025 inputs are real-time: NHC CARQ position, movement and wind; forecast winds sampled from the CARQ position; storm search started there.
- Report 12, 24, 48, 72 h against NHC on the same cases with storm-resampled ranges; also found path alone, 1.8 (corrected inputs), OCD5 (CLIPER-type baseline) and persistence ("simple guess"). All results are published.
- "Gain holds" if it beats 1.8 at 48 and 72 h, 95% range excluding zero.
- Not a fresh set: 2024-2025 was used before for 1.8 and GFS. This method was not built on it. The forecast source differs (ECMWF ensemble control, not HRES). 2023 stays aside.

## Step 66: which factors the model relies on (description, 2021-2022)
- Groups of inputs shuffled one at a time (importance.py, results_importance.txt).
- 1.8 at 72 h: forecast low and middle winds matter most. New version: the found ECMWF path, by a wide margin.

## Step 67: 2024-2025 result of the frozen live-style model (published as it came out)
- Holds against 1.8: 48 h 217.2 to 136.1 km (-111 to -53), 72 h 373.8 to 220.6 km (-194 to -109). At 12 h no difference.
- NHC is clearly better at every hour (same cases, 72 h: 136.3 against 185.4 km).
- The found ECMWF path alone is better than the model at 48 and 72 h (NHC cases, 72 h: 169.7 against 185.4 km). The correction did not help at long range; not tested for luck.
- 1.8 here used corrected storm records; the frozen model used real-time inputs. 2024-2025 had been used before for 1.8 and GFS. 2023 still unused.

## Step 68: read the winds along 1.8's own path (rules written before any result)
- Idea: 1.8 reads forecast winds along a rough wind-drift path. Read them again along 1.8's predicted path, then predict again. The path for each year comes from a model trained on earlier years only.
- Two variants, same model recipe and storms as 1.8: new winds replace the old, or are added to them. Choose on 2019-2020, check on 2021-2022.
- Passes only if 48 h and 72 h error are lower than 1.8 on 2021-2022 with storm-resampled 95% ranges excluding zero. 1.8 is not changed.

## Step 69: second reading along 1.8's own path: PASSED on 2021-2022
- Chosen on 2019-2020: add the new winds to the old ones (lower at every hour than replacing them).
- 2021-2022 check, 1.8 to new: 12 h 53.1 to 51.3, 24 h 114.2 to 103.5, 48 h 250.8 to 216.6 km (-49.6 to -17.1), 72 h 434.2 to 373.1 km (-88.6 to -28.6).
- The model still predicts the path itself; ECMWF's storm position is not used.
- Limits: 2021-2022 have been used many times before. Not yet tested on 2024-2025 or against NHC. No new version released; 1.8 is unchanged.
- Files: get_pass2.py, forecast_pass2.csv.gz, test_pass2.py, results_pass2.txt.

## Step 70: 2024-2025 check of the second reading. Rules written before the data was downloaded
- Frozen: the Step 69 model (old and new winds added), trained on 1980-2020 like saved 1.8 (freeze_pass2.py). No changes after results.
- 2024-2025 winds are read along saved 1.8's predicted path (make_path_2024.py, get_pass2_2024.py).
- Passes if it beats saved 1.8 at 48 and 72 h on the same cases, storm-resampled 95% range excluding zero.
- Also reported: NHC, ECMWF path alone and the Step 65 correction method on the same cases. All results are published.
- Not a fresh set: 2024-2025 was used before. Like 1.8, it uses corrected storm records and ERA5, so it is not live. 2023 stays aside.

## Step 71: second reading on 2024-2025: PASSED
- Frozen model (Step 70), nothing changed. Against saved 1.8, same cases: 12 h 45.1 to 43.3, 24 h 97.7 to 88.9, 48 h 224.9 to 189.2 km (-58.7 to -15.1), 72 h 380.5 to 326.8 km (-83.8 to -25.5).
- NHC is still much better from 24 h on (same cases, 72 h: 136 against 226 km). ECMWF path alone is better at 48 and 72 h (170 km at 72 h).
- Not fresh years, and like 1.8 it uses corrected storm records and ERA5. No version number given yet (1.9 already names another experiment).
- Files: new_pass2.csv.gz, results_pass2_2024.txt, results_pass2_2024_cases.csv.

## Step 72: the second-reading model is named Version 2.0
- It passed its written rules on 2021-2022 (Step 69) and on 2024-2025 (Step 71). Still experimental: not live, and behind NHC.
- "1.9" already names the model-mix experiment. Version 1.8 is unchanged and makes 2.0's first path. 2023 is still unused.

## Step 73: Version 2.0 on the East Pacific. Rules written before the data was downloaded
- Frozen 2.0 and saved 1.8, both trained on Atlantic only, on East Pacific storms 2019-2022. Nothing is retrained.
- Passes if 2.0 beats 1.8 at 48 and 72 h, storm-resampled 95% range excluding zero.
- Limits known now: date-line storms are left out (Step 38); 12 extra wind factors do not exist for this ocean and are blank for both models; not compared with NHC.

## Step 74: Version 2.0 on the East Pacific: did NOT pass
- 2019-2022, 1.8 to 2.0: 12 h 42.5 to 43.3 (+0.0 to +1.6, slightly worse), 24 h 100.6 to 96.4 (-6.8 to -1.4), 48 h 212.5 to 209.3 km (-11.7 to +5.0, not clear), 72 h 332.1 to 302.4 km (-44.2 to -15.9).
- The rule needed a clear gain at both 48 and 72 h; 48 h is not clear. So 2.0's gain is shown on the Atlantic, not fully on the East Pacific.
- Files: ep_pass2.csv.gz, results_pass2_ep.txt, results_pass2_ep_cases.csv.

## Step 75: train on all oceans. Plan and rules written before any download
- Data: 2016-2022 forecast winds for every ocean (get_global.py), south of the equator mirrored. No ERA5 (not downloaded for most oceans in all years).
- Then as in 2.0: a first model predicts the path, winds are read again along it, and a second model predicts.
- Fair comparison: same recipe and inputs, trained on all oceans against trained on Atlantic only, each test year 2019-2022 trained on earlier years.
- "Global data helps" for an ocean only if 48 and 72 h errors are lower with the 95% storm-resampled range excluding zero. Each ocean is judged alone. 2.0 is not changed.
- Added before any download result: a third variant, all oceans plus basin and hemisphere inputs. Same rules. Atlantic-only is the reference.
- Step 76: the three variants read winds along their own first path (Atlantic-only path for A, all-ocean path for B and C), from one download. Path for year Y comes from earlier years only; 2016 has none and follows the wind. Data check: 20,103 storm points, six basins, no missing wind values.
- Step 76, first reading only (not the result), 2019-2022 at 72 h, Atlantic-only vs all-ocean training: Atlantic 383 -> 377 km; other oceans far lower with all-ocean training. get_global_pass2.py passed a dry run on made-up weather.
- Step 77, written before the results: extra check added after the Step 75 rules: each ocean also trained on its own storms only (B-path winds). It does not replace the Step 75 rule.

## Step 78: all-ocean training, results (2019-2022, each year trained on earlier years)
- Step 75 rule, all-ocean (B) against Atlantic-only (A), track km at 72 h: East Pacific 350 to 215, West Pacific 583 to 344, North Indian 365 to 251, South Indian 450 to 242, South Pacific 744 to 311. All five pass (48 and 72 h both clear).
- Atlantic: does NOT pass. 48 h 201 to 192 is clear; 72 h 338 to 335 is not (-18.0 to +12.2). Ocean inputs (C): 328, also not clear (-24.3 to +3.7).
- Extra check (Step 77), against each ocean's own storms only: WP, NI, SI, SP clearly better with all oceans at 48 and 72 h; East Pacific only at 72 h.
- Seen, not a planned pass/fail rule: on the same Atlantic cases, these forecast-era models beat Version 2.0 (72 h: 2.0 378, A 338, B 335, C 328). A beats it too, so this is not only the global data; training on 2016+ forecast-era data with a few more storm inputs is a likely reason, not tested.
- 2.0 is not changed. 2019-2022 has been used many times, so a new version needs a frozen test on 2024-2025 first.
- Files: global_pass2_A.csv.gz, global_pass2_B.csv.gz, test_global.py, results_global.txt, results_global_cases.csv.gz.

## Step 79: frozen all-ocean model on 2024-2025 Atlantic. Rules written before the run
- Frozen: first reading = all oceans (B), second reading = all oceans + ocean inputs (C, best Atlantic result on 2019-2022). Both trained on 2016-2022, nothing retrained afterwards.
- Passes if it beats Version 2.0 on the same cases at 48 AND 72 h, storm-resampled 95% range excluding zero. NHC is shown beside it.
- 2024-2025 is not fresh (2.0 was tested on it). 2023 stays unused. Like 2.0 it uses corrected storm records.

## Step 80: add 1980-2015 storms (ERA5). Plan and rules written before any download
- Data: all oceans, ERA5 winds in the same columns as the forecast data (get_global_old.py); run_age_h = 0 marks it. Then a second reading along predicted paths, as before.
- Compare: all-ocean model trained on 2016+ only against the same model with 1980-2015 added. Test years 2019-2022 on forecast winds, each trained on earlier years.
- "Older storms help" for an ocean only if 48 and 72 h errors are lower, storm-resampled 95% range excluding zero. 2023 stays unused.

## Step 81: frozen all-ocean model on 2024-2025 Atlantic: PASSED
- Against Version 2.0, same cases: 12 h 43.3 to 43.3, 24 h 88.9 to 87.6, 48 h 189.2 to 169.0 km (-35.9 to -2.9), 72 h 326.8 to 261.3 km (-114.9 to -9.9). 26 storms at 72 h, so the ranges are wide.
- NHC is still better at every lead (72 h, same cases: 136 against 194 km). The ECMWF path alone is also still better on common cases (72 h: 170 against 194 km).
- 2024-2025 was not fresh (2.0 was tested on it). 2023 is still unused. Not live.
- Files: new_global_pass2.csv.gz, results_global_2024.txt, results_global_2024_cases.csv.

## Step 82: the all-ocean model is named Version 3.0
- It passed its written rule on 2024-2025 (Step 81). Experimental: not live, behind NHC. 2.0 and 1.8 are unchanged.
- Step 80 data arrived: 101,567 points, 3,470 storms, 1980-2015, no missing values.
- Step 83, written before the results: a first-reading check (no new download) of old storms. 2019-2022, trained on 2016..Y-1 only against 1980..Y-1. It does not replace the Step 80 rule, which needs the second reading. The same run saves the paths for that second reading (1980-2015: three 12-year blocks, each predicted by a model trained on the other two).

## Step 85: model ideas, first reading only. Rules written before the run
- Train 1980-2015, test 2016-2018 (forecast winds), 48 and 72 h. Base is the present recipe.
- Ideas: other blend weights; predict the correction to the follow-the-wind end point; longer movement history; motion minus wind; absolute-error trees; larger trees.
- An idea goes forward only if both 48 and 72 h errors are lower, storm-resampled 95% range excluding zero. A winner is then checked on 2019-2022 before any use.
- Step 85 result (2016-2018): correcting the follow-the-wind end point passed (48 h 192.4 -> 188.3, 72 h 296.2 -> 287.8 km); larger trees passed by a little. Other ideas did not.
- Check on 2019-2022, both together: all oceans 48 h 196.7 -> 190.6, 72 h 312.8 -> 301.7 km; every ocean's 48 and 72 h range excludes zero. First reading only.

## Step 86: balance the oceans in training. Rules written before the run
- First reading with the Step 85 recipe (correct the wind path, larger trees). Train 1980-2015, test 2016-2018, 48 and 72 h.
- Variants: ordinary; half balance (rows repeated in proportion to 1/sqrt(ocean share)); full balance (1/share).
- Keep a variant only if the all-storm errors or the average of the six oceans' errors drop at both hours with 95% range excluding zero, and no ocean gets clearly worse.
- Step 86 result: not passed. All storms 72 h 286.3 (ordinary), 289.1 (half balance), 290.4 (full): slightly worse. No ocean clearly better. Ordinary training is kept.

## Step 87: second reading along the older-storm paths (forecast winds only). Rules written before the run
- Second-reading data for 2016-2022 arrived (global_pass2_all.csv.gz), read along paths from the first reading trained with 1980+ storms.
- Test 2019-2022, each year trained on 2016..Y-1, all oceans, ocean inputs included. Old-storm second reading is not in this test.
- base = 3.0 recipe (winds along 3.0-era paths). path = same recipe, winds along the new paths. path+fix = new paths, predict the correction to the second-reading wind end point, larger trees.
- A variant is better only if 48 and 72 h errors are both lower than base, storm-resampled 95% range excluding zero.
- Step 87 result: both variants passed on all oceans together. path: 48 h 180.5 -> 176.7, 72 h 291.0 -> 279.0 km. path+fix: 176.4 and 280.1, no clear gain over path alone, so the simpler path variant goes forward. Atlantic 72 h 327.8 -> 315.0; Atlantic 48 h not better (189.6 -> 190.9). 3.0 is unchanged. Files: results_newpath.txt, results_newpath_cases.csv.gz.

## Step 88: the Step 80 test with both readings. Rules written before the run
- 1980-2015 second reading arrived (91,499 rows, complete). Test 2019-2022, all oceans, ocean inputs, each year trained on earlier years.
- path = Step 87 (2016+ only, already run). old = same recipe with 1980-2015 added. old+fix = old, plus the wind end point correction and larger trees.
- "Older storms help" (Step 80) for an ocean only if old beats path at 48 and 72 h, storm-resampled 95% range excluding zero.
- Candidate to freeze: old, if it beats base (3.0 recipe) at 48 and 72 h on all oceans. old+fix replaces it only if it beats old at both hours with range excluding zero. 2023 stays unused.
- Step 88 result: older storms help on all oceans together: 48 h 176.7 -> 171.5, 72 h 279.0 -> 270.2 km. By ocean (48 and 72 h both): WP, NI, SI yes; NA, EP, SP not clear at one or both hours.
- old+fix beat old at 48 and 72 h (all oceans 166.2 and 266.5 km; base 180.5 and 291.0), so old+fix is the candidate to freeze. Not yet tested on 2024-2025. Files: results_oldpass2.txt, results_oldpass2_cases.csv.gz.

## Step 89: frozen old-storm model on 2024-2025 Atlantic. Rules written before the run
- Frozen: path = ordinary first reading; second reading = old+fix (Step 88). Both trained on 1980-2022, all oceans, nothing retrained afterwards.
- Passes if it beats Version 3.0 on the same cases at 48 AND 72 h, storm-resampled 95% range excluding zero. NHC is shown beside it.
- 2024-2025 is not fresh (2.0 and 3.0 were tested on it). 2023 stays unused. It uses corrected storm records.
- Step 89 result: NOT PASSED. Against 3.0: 12 h 43.3 -> 42.9, 24 h 87.6 -> 85.6, 48 h 169.0 -> 164.5 (-12.7 to +4.0), 72 h 261.3 -> 246.5 km (-43.5 to +14.2). Lower at every lead but the ranges include zero (26 storms at 72 h). NHC is still clearly better from 24 h (72 h, same cases: 136.3 against 198.9; 3.0 was 194.3). Version 3.0 stays. 2023 still unused.

## Step 90: both frozen models on 2024-2025 storms in the other five oceans. Rules written before any download
- Storms: EP, WP, NI, SI, SP, 2024-2025 (forecasts exist from April 2024). Neither model was trained or tested on them. Nothing is retrained.
- Forecast source: ECMWF IFS ENS control (dynamical.org) averaged to 1.5 degrees, the same source as the Atlantic 2024-2025 tests. Training used HRES.
- Compare: 1980-2022 model (Step 89) against Version 3.0, same cases, five oceans pooled.
- Passes if errors are lower at 48 AND 72 h, storm-resampled 95% range excluding zero. Each ocean is also shown.
- It becomes a new version only if it passes (its Atlantic 2024-2025 errors were not higher than 3.0). 2023 stays unused; late-2023 records are used only as a storm's past movement.
- Result (results_other.txt): PASSED. 3.0 to 1980-2022 model, five oceans, 2024-2025: 12 h 50.0 to 48.9, 24 h 90.4 to 87.2, 48 h 169.0 to 158.7 (-13.8 to -6.8), 72 h 270.3 to 248.8 (-31.6 to -12.8). NI is about unchanged; SP ranges include zero (few storms). Its Atlantic 2024-2025 errors (Step 89) were also not higher than 3.0, though that difference was not clear.
- The user named it **Version 3.1**. Model files: frozen_next_first.joblib and frozen_next_second.joblib.

## Step 91: three ideas on the old-storm model. Rules written before the run
- Development data only: train 1980-2018, test 2019-2022, 48 and 72 h, all oceans. 2024-2025 and the frozen models are not touched.
- base = old+fix recipe. weight = forecast-wind years (2016-2018) counted 3 times. hint = the first reading's predicted movement added as inputs. gap = difference between the first and second readings' wind end points added as inputs.
- An idea goes forward only if 48 and 72 h errors are both lower, storm-resampled 95% range excluding zero. A winner would be for a later model; Step 90 is unchanged.
- Step 91 result: none passed. 48 h base 167.5, weight 167.1, hint 166.6, gap 166.2; 72 h base 269.5, weight 267.5, hint 271.1, gap 268.5 km. weight was clear only at 72 h; hint and gap only at 48 h. No change.

## Step 92: side winds, small trial. Rules written before any download
- Winds (500/700/850 mean and 200 hPa) and 500 hPa height averaged north, south, east and west of the path (300-900 km), at the start and every 12 h along the same paths as global_pass2_all. Forecast years 2016-2022 only.
- Test 2019-2022, each year trained on 2016..Y-1, all oceans. base = Step 87 "path" recipe. sides = base plus the side values and north-south, east-west differences.
- Passes if 48 AND 72 h errors are lower, storm-resampled 95% range excluding zero. Only then are 1980-2015 side winds downloaded. Step 90 and frozen models are unchanged; 2023 unused.

Result (results_sides.txt): PASSED. base to sides, all oceans: 12 h 50.2 to 47.6, 24 h 92.3 to 84.8, 48 h 176.7 to 159.5 (-19.6 to -14.9), 72 h 279.0 to 257.4 (-26.2 to -17.1). Every ocean better at every lead time. Next: download 1980-2015 side winds.

## Step 93: side winds for 1980-2015 (download: get_sides_old.py, ERA5 along path_old). Rule written before the download
- Test 2019-2022, each year trained on 1980..Y-1, all oceans. base = Step 88 "old+fix" recipe. sides = the same plus side values and north-south, east-west differences.
- Passes if 48 AND 72 h errors are lower, storm-resampled 95% range excluding zero. 2023 unused; frozen models unchanged.

## Step 94: other model mixes with side winds, existing data only. Rules written before the run
- Test 2019-2022, each year trained on 2016..Y-1, all oceans, 48 and 72 h. base = Step 92 "sides" recipe. 2024-2025, 2023 and frozen models are not touched.
- Variants: fix = predict the correction to the wind end point (63 leaves); extra = 75% base + 25% Extra Trees; bignet = base with a larger neural net (128, 64); half = average of base and fix.
- A variant goes forward only if 48 AND 72 h errors are lower than base, storm-resampled 95% range excluding zero. With four variants, a small single win may be luck.

Result (results_mixes.txt): only "half" passed. base to half: 48 h 159.5 to 157.0 (-3.4 to -1.6), 72 h 257.4 to 253.7 (-5.1 to -2.4). Extra Trees was worse; fix and bignet were not clear.
- Added now, before the Step 93 files arrive: Step 93 will also show "half" (average of the plain and old+fix second readings, both with side winds), judged by the same pass rule against the Step 93 base.

## Step 93 result (results_sidesold.txt)
- PASSED, both "sides" and "half". 2019-2022, all oceans: 48 h base 166.2, sides 150.1 (-18.5 to -13.7), half 151.4; 72 h base 266.5, sides 242.0 (-29.0 to -20.2), half 240.5 (-30.4 to -21.9).
- "half" is not clearly different from "sides" here: it is a little better at 72 h and a little worse at 12-48 h.

## Step 95: frozen side-wind model on 2024-2025. Rules written before freezing and before any download
- Model: Version 3.1's first reading (unchanged) and its second reading retrained with side winds ("sides", old+fix), on 1980-2022 only. "sides" is chosen over "half" now, before any 2024-2025 side wind exists (better at 12-48 h, simpler).
- Compare with Version 3.1 on the same 2024-2025 cases, all six oceans pooled. Passes if errors are lower at 48 AND 72 h, storm-resampled 95% range excluding zero. Atlantic and the other five oceans are also shown.
- 2024-2025 has been used before. 2023 stays unused. Source of 2024-2025 forecasts: ECMWF IFS ENS control (dynamical.org), as before.

### Step 95 result: PASSED (run once, 2026-12-31)
All oceans, 3.1 -> sides: 12 h 48.4 -> 45.9, 24 h 87.0 -> 80.1, 48 h 159.6 -> 143.3 (-20.4 to -12.3), 72 h 248.5 -> 228.4 (-27.1 to -13.4). The 48 and 72 h ranges exclude zero. Atlantic: 48 h 164.5 -> 146.0, 72 h 246.5 -> 225.7, still well behind NHC on the same cases. Version 3.1's numbers match the earlier tests. (The Atlantic 12 h row has 708 cases, a few more than Step 89.) Full table: results_sides_2024.txt. 2023 stays unused. Named **Version 3.2** (2026-12-31).

## Step 96: side winds on top of ECMWF's own found storm (idea 2). Rules written before the run
- Atlantic only, existing data: storm_centers.csv.gz (Step 57) and global_sides.csv.gz (Step 92). Test 2019-2022, each year trained on earlier years only.
- base = Step 58 design B (learn the correction to the found ECMWF path; 1.8 where the storm is lost). sides = the same plus side values and north-south, east-west differences.
- Passes if sides is lower than base at 48 AND 72 h, storm-resampled 95% range excluding zero. The found path alone is shown beside both, on the cases where the storm was found. 2023 unused, 2024-2025 not touched.

Result (results_center_sides.txt): NOT passed. base -> sides, Atlantic 2019-2022: 12 h 45.9 -> 46.1, 24 h 80.4 -> 80.6, 48 h 150.3 -> 150.0 (-3.9 to +3.4), 72 h 248.3 -> 248.4 (-8.5 to +8.2). Side winds add nothing once ECMWF's found storm path is known. At 72 h the found path alone (213.3 km, found cases) is as good or better than our correction of it (224.1). Run here with the repo's storm list in place of the NOAA download; base matches the earlier Step 58 numbers.


## Step 97: ECMWF ensemble (idea 3). Plan and rules written before any download
- get_ens.py: for every 2018-2022 storm point, follow the wind (same recipe as before: 500/700/850 hPa, 500 km disc, 12 h steps) in each of the 50 ensemble members (WeatherBench 2 IFS ENS, 1.5 degrees, same run time as global_follow). Saved: mean and spread of the 50 end points.
- Test 2019-2022, each year trained on 2018..Y-1, all oceans. base = Step 92 "sides" recipe on the same training rows. ens = base plus the ensemble mean movement and spread.
- Passes if 48 AND 72 h errors are lower, storm-resampled 95% range excluding zero. Also shown (no rule): the ensemble-mean path alone, and whether a larger spread goes with a larger error. 2023 and 2024-2025 are not touched.

### Step 97 result: PASSED, but the gain is small (results_ens.txt)
All oceans 2019-2022, base -> ens: 12 h 48.9 -> 48.9, 24 h 88.2 -> 88.1, 48 h 167.8 -> 166.6 (-2.1 to -0.3), 72 h 271.5 -> 268.4 (-5.2 to -1.1). That is about 1% at 48-72 h. The East Pacific is the only ocean where both ranges exclude zero; the Atlantic does not change clearly. Following the wind with the ensemble mean alone is much worse (72 h 535.9 km). Member spread did not tell which forecasts would have large errors (rank correlation -0.06 to 0.03). No new version: 3.2 stays. 2023 and 2024-2025 not used.

## Step 98: other ways to use the ensemble. Rules written before the run
- Same test as Step 97, 48 and 72 h only. Variants: diff = ens plus (ensemble mean movement minus the single control path); all = diff plus ensemble median and covariance; trees = half the ens model, half Extra Trees; trees_base = the same without ensemble inputs (to see how much is the trees alone).
- A variant counts if it beats "ens" at 48 AND 72 h, storm-resampled 95% range excluding zero. Several tries on the same years, so a winner is only an idea to check later, not a new version.

### Step 98 result: none passed (results_ens2.txt)
48 / 72 h: ens 166.6 / 268.4; diff 166.5 / 269.0; all 166.5 / 268.6; trees 174.3 / 276.9; trees without ensemble 175.1 / 278.7. More ensemble columns add nothing, and mixing in Extra Trees is clearly worse than the current model recipe. Version 3.2 stays.

## Step 99: forecast ranges for Version 3.2. Rules written before the run
- Radius set only from 2019-2022 errors of the 3.2 recipe (results_sidesold_cases, "sides"), checked on the frozen 3.2 errors for 2024-2025 (results_sides_2024_cases). 50%, 80% and 90% circles for 12/24/48/72 h. No retraining of 3.2.
- fixed = one radius per lead. sized = radius that grows or shrinks with things known at forecast time (ocean, position, speed, wind, gap between the two wind readings).
- A range is reliable if the share inside is within 5 points of the target at every lead. sized replaces fixed only if it is reliable and its 80% quantile loss is lower at 48 AND 72 h, storm-resampled 95% range excluding zero.

### Step 99 result (results_ranges_v3_2.txt)
Both kinds of range are reliable on 2024-2025 (every share within 3 points of target). "sized" passed the rule (80% quantile loss lower at 48 and 72 h) and is the one to use. The gain over one fixed radius is small. 80% radius, average: 12 h 64, 24 h 114, 48 h 212, 72 h 347 km. Research use only: the inputs include corrected storm records that are not available live, and 2024-2025 had already been used to check 3.2.

## Step 100: what kind of error is left in 3.2 (description only, no model change)
Frozen 3.2, all oceans, 2024-2025 (error_parts.py, results_error_parts.txt). At 72 h (228 km): ahead/behind 155, sideways 135; the forecast is on average 62 km behind, 107 km behind for big turns (45 deg or more) and 130 km for storms that went from west to east. Typical direction error is 5 deg. Big turns are 24% of the moving 72 h cases and 29% of their error. Turn groups are known only afterwards, which by itself tends to make fast or sharp cases look under-forecast. Turn timing inside the period and forecast-wind error against model error were not measured. Any fix must be chosen on 2019-2022, not on these years.

## Step 101: why storms turn (description only)
2019-2022, all oceans (why_turns.py, results_why_turns.txt). Following the forecast wind turns the same way (at least half as much) in 75% (48 h) and 79% (72 h) of big turns, and misses the direction in 10%. Among storms heading west, the ones that end up east are best told apart by the forecast steering wind turning eastward (0.94-0.95 for the wind-following path), then by current steering wind, latitude, and weaker high pressure on the pole side (0.71-0.79). These are associations, not proof of cause. No model change; 3.2 already reads these.

## Step 102: forecast error or model error? Plan written before the download
- get_truth.py reads the real winds (ERA5) for the 2019-2022 storm points, the same way as the forecast winds (same points and paths for the second reading and side winds).
- One model, the 3.2 recipe trained up to 2018, is then run twice on 2019-2022: with forecast winds and with real winds. The gap at 48 and 72 h, with storm-resampled ranges, shows how much error comes from the weather forecast. It is a diagnosis only: real future winds are never available when forecasting. No new version from it.

### Step 102 result (results_truth.txt)
Same model (3.2 recipe trained to 2018), 2019-2022, all oceans, forecast winds -> real winds: 12 h 46.2 -> 44.1, 24 h 81.8 -> 70.6 (-14%), 48 h 151.5 -> 108.0 (-29%), 72 h 243.1 -> 171.7 km (-29%). Big turns at 72 h: 290 -> 222; nearly straight: 223 -> 150. Read as an upper estimate of what a perfect weather forecast would give this model: ERA5 winds contain the storm itself at its true place, and the model learned mostly from ERA5 (1980-2015), which both can favour the real-wind run. Most of the error remains with real winds. No new version.

## Step 103: how the high and the troughs change in the forecast (rules written before the run)
Data: get_ridge.py reads ECMWF forecasts only (500 hPa height, 200 hPa west-east wind) at 0, 24, 48 and 72 h, in windows fixed at the storm's starting place. No ERA5.
Four models on the same storms, 2019-2022: 3.2, 3.2 + high features, 3.2 + trough features, 3.2 + both.
A version passes only if the error at 48 h or 72 h goes down with the whole 95% range (storms resampled) below zero, neither gets clearly worse, and straight-moving storms get no clearly worse.
Big-turn storms are reported separately (that group is only known afterwards). 2023 stays unused.
If none passes, 3.2 stays and this line of work stops.

### Step 103 result (results_ridge.txt)
- 12 h: all              10291  base   47.1 | high   47.3 (+0.0 to +0.4) | trough   47.3 (-0.0 to +0.3) | both   47.6 (+0.2 to +0.7)
- 24 h: all               9630  base   84.7 | high   84.9 (-0.3 to +0.8) | trough   84.9 (-0.4 to +0.7) | both   85.5 (+0.3 to +1.4)
- 48 h: all               8257  base  158.3 | high  159.5 (+0.1 to +2.3) | trough  158.8 (-0.7 to +1.5) | both  159.0 (-0.6 to +1.9)
- 72 h: all               6895  base  255.5 | high  255.7 (-1.9 to +2.4) | trough  257.4 (-0.3 to +3.9) | both  256.3 (-1.5 to +3.1)
None passed. 3.2 stays and this line of work stops, as written before the run.
