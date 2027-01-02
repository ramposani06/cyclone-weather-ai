# Cyclone Weather AI

Machine-learning forecasts of where tropical cyclones will move over the next 12 to 72 hours, across the world's oceans.

**This is a research project on past storms. It is not an official forecast or warning.** It does not run on live storms.

**Idea:** a cyclone is carried by the winds around it. The model follows ECMWF forecast winds to estimate a path, reads the winds again along and around that path, then corrects its forecast.

**Latest version (3.2), 2024-2025 storms, all oceans, average track error:** 80 km at 24 h, 143 km at 48 h, 228 km at 72 h. The official US forecast (NHC) is still more accurate from 24 h onward.

Related project: [Cyclone Formation Map](https://github.com/ramposani06/cyclone-formation-map), which estimates where new cyclones may form.

Earlier versions, including North Atlantic strength forecasts, are described further down.

## Version 3.2: side winds (experimental, not for live use)

Version 3.1 plus forecast winds and 500 hPa height averaged on each side of the storm's likely path (north, south, east and west, 300-900 km away). The first wind reading is 3.1's; only the second was retrained, on 1980-2022. The model was frozen and the pass rule written before the 2024-2025 side winds were downloaded.

Track error on 2024-2025, km (lower is better):

| Storms | Version | 12 h | 24 h | 48 h | 72 h |
|---|---|---|---|---|---|
| All oceans | 3.1 | 48.4 | 87.0 | 159.6 | 248.5 |
| All oceans | **3.2** | **45.9** | **80.1** | **143.3** | **228.4** |
| Atlantic | 3.1 | 45.5 | 85.6 | 164.5 | 246.5 |
| Atlantic | **3.2** | **42.7** | **79.0** | **146.0** | **225.7** |

- **Passed:** the gains at 48 h (12 to 20 km) and 72 h (13 to 27 km), all oceans, are clear (95% ranges).
- Lower on average in every ocean. The South Pacific has too few storms to be sure at 48 and 72 h.
- **NHC is still better.** On the Atlantic NHC cases at 72 h: NHC 136 km, Version 3.1 199 km, Version 3.2 185 km. At 12 h they are about even (35 and 37 km).
- 2024-2025 had been used before, and the model uses corrected storm records that are not available live.

Files: `frozen_next_first.joblib`, `frozen_sides_second.joblib` (the model), `freeze_sides.py`, `get_sides_2024.py`, `test_sides_2024.py`, `results_sides_2024.txt`.

**Forecast ranges (Step 99):** circles that should hold the real storm position 8 times in 10. On 2024-2025 they held it 79% to 82% of the time. Average radius: 12 h 64 km, 24 h 114 km, 48 h 212 km, 72 h 347 km. Run `python ranges_v3_2.py`.

## Version 3.1: older storms added (experimental, not for live use)

Same all-ocean idea as 3.0, but trained on 1980-2022: ERA5 past winds for 1980-2015 and ECMWF forecast winds for 2016-2022. The second wind reading predicts a correction to the wind-following position. The model was frozen and the pass rule written before each test.

Track error on 2024-2025, km (lower is better):

| Storms | Version | 12 h | 24 h | 48 h | 72 h |
|---|---|---|---|---|---|
| Other five oceans | 3.0 | 50.0 | 90.4 | 169.0 | 270.3 |
| Other five oceans | **3.1** | **48.9** | **87.2** | **158.7** | **248.8** |
| Atlantic | 3.0 | 43.3 | 87.6 | 169.0 | 261.3 |
| Atlantic | **3.1** | **42.9** | **85.6** | **164.5** | **246.5** |

- **Other five oceans: passed.** Neither model had trained on these storms, and the gains at 48 and 72 h are clear. North Indian is about unchanged.
- **Atlantic: not a clear gain.** The errors are lower, but the 95% ranges include zero, so it did not pass on the Atlantic alone.
- **NHC is still better.** On the Atlantic NHC cases at 72 h: NHC 136 km, Version 3.0 194 km, Version 3.1 199 km.
- It uses corrected storm records that are not available live.

Files: `frozen_next_first.joblib`, `frozen_next_second.joblib` (the model), `freeze_next.py`, `test_next_2024.py`, `test_other.py`, `results_next_2024.txt`, `results_other.txt`.

## Version 3.0: trained on all oceans (experimental, not for live use)

This model learns from 708 cyclones in six ocean areas (2016-2022), then reads the ECMWF forecast winds twice like 2.0. It does not use ERA5 or Version 1.8. The model was frozen and the pass rule written, then it was tested on 2024-2025 Atlantic storms:

| Track error, km (lower is better) | 12 h | 24 h | 48 h | 72 h |
|---|---|---|---|---|
| Version 2.0 | 43 | 89 | 189 | 327 |
| **Version 3.0** | **43** | **88** | **169** | **261** |

- It passed: the gains at 48 and 72 h are clear. There is no clear change at 12 and 24 h.
- At 72 h there are only 26 storms, so the size of the gain is uncertain (10 to 115 km, 95% range).
- **NHC is still better.** On the NHC cases at 72 h: NHC 136 km, ECMWF path alone 170 km, Version 3.0 194 km, Version 2.0 226 km.
- 2024-2025 had been used before, and the model uses corrected storm records that are not available live.
- 2019-2022, all-ocean against Atlantic-only training, 72 h: West Pacific 583 to 344 km, South Indian 450 to 242, South Pacific 744 to 311, North Indian 365 to 251, East Pacific 350 to 215. No clear change in the Atlantic.

Files: `frozen_global.joblib` (the model), `freeze_global.py`, `test_global_2024.py`, `get_global_pass2_2024.py`, `results_global_2024.txt`.

## Version 2.0: read the winds a second time (experimental, not for live use)

Version 1.8 predicts a path, the ECMWF forecast winds are read again along it, and a model with both sets of winds predicts again. ECMWF's storm position is not used. The model was frozen, then tested on 2024-2025:

| Track error, km (lower is better) | 12 h | 24 h | 48 h | 72 h |
|---|---|---|---|---|
| Version 1.8 | 45 | 98 | 225 | 381 |
| **Version 2.0** | **43** | **89** | **189** | **327** |

On the NHC cases at 72 h: NHC 136 km, ECMWF path alone 170 km, Version 2.0 226 km, Version 1.8 276 km. **NHC is still much better.** 2024-2025 had been used before, and like 1.8 the model uses data that is not available live.

East Pacific 2019-2022 (trained on Atlantic only): 72 h 332 to 302 km, but no clear gain at 48 h (213 to 209), so it did not pass there.

Files: `frozen_pass2.joblib` (the model), `freeze_pass2.py`, `test_pass2_2024.py`, `get_pass2.py`, `results_pass2_2024.txt`. It needs Version 1.8 to make the first path.

## Version 1.8: a test on 2024-2025 storms

Version 1.8 follows the ECMWF forecast winds along the storm's likely path. It was trained on 1980-2020, and nothing was changed for this test (31 storms or fewer).

| Track error, km (lower is better) | 24 h | 48 h | 72 h |
|---|---|---|---|
| Simple guess (keeps moving the same way) | 241 | 596 | 1029 |
| Version 1.6 (no forecast winds) | 130 | 381 | 638 |
| **Version 1.8** | **98** | **225** | **381** |

- At 72 hours, 1.8 has about 40% less error than the version without forecast winds.
- **The official US forecasts (NHC) are still much better**, even though these tests gave this model corrected storm records and past weather data that are not available live. On the same cases: NHC 55, 90 and 136 km; Version 1.8 79, 160 and 276 km.
- A newer model mix (1.9) scored a little lower, but did not pass the rule written down before the test, so it stays experimental.

Full report: [REPORT.md](REPORT.md). Every step, including what did not work: [CHANGELOG.md](CHANGELOG.md).

## What the project does

- **Track** 12 to 72 hours ahead, **wind strength**, and alerts for **rapid strengthening and weakening**.
- Data: NOAA storm records, ERA5 past weather, archived ECMWF forecasts.
- Models: gradient boosting, linear models and small neural networks (scikit-learn).
- Checks: tests on later years than training, and resampling whole storms to see if a gain could be chance.

## Earlier results and details

The sections below follow the project's history.

## Results on 2019-2025 (3,120 cases, 135 storms)

| Measure | Simple baseline | Without weather | Version 1 | Version 1.1 | Version 1.2 | Version 1.3 | Version 1.4 |
|---|---|---|---|---|---|---|---|
| Track error, km (lower is better) | 258.0 | 205.6 | 175.9 | 175.9 | 170.4 | 168.6 | **161.6** |
| Wind error, kt (lower is better) | 11.92 | 9.35 | 8.88 | 8.20 | 8.15 | 7.93 | **7.73** |
| Rapid cases caught (of 140) | - | 58 | 85 | 89 | **92** | same as 1.2 | same as 1.2 |
| False alarms | - | 167 | 233 | 210 | **205** | same as 1.2 | same as 1.2 |

- **Version 1:** ERA5 weather values around the storm.
- **Version 1.1:** adds a land factor (distance to land now and along the model's own forecast path).
- **Version 1.2:** adds storm history (pressure, earlier wind, speed), more weather values for track, and blends of models.
- **Version 1.3:** adds mid-level wind shear, rising air and low-level spin (vorticity) for track and wind strength. Rapid intensification is unchanged because these did not clearly help it.
- **Version 1.4:** adds a small neural network, averaged with the earlier models, for track and wind strength.

Baselines: track = the storm keeps moving the same way; wind = no change.
Rapid intensification alerts: recall 66%, precision 31%.
The changes were chosen on past storms before 2019. The 2019-2025 years have now been looked at several times, so treat these results as a little optimistic. A test on the 2026 season is planned.

## Version 1.5: longer forecasts, ranges and weakening alerts

The 24-hour models are unchanged from 1.4. Tested on 2019-2025:

| Ahead | Track, km (simple guess) | Wind, kt (no change) |
|---|---|---|
| 12 h | 61 (102) | 5.28 (6.83) |
| 48 h | 421 (619) | 12.63 (18.99) |
| 72 h | 692 (1031) | 14.90 (23.36) |

- **Track range:** the storm was inside the predicted circle 90% of the time (aim 90%).
- **Wind range:** the real wind was inside 80% of the time (aim 80%), but **only 29% during rapid strengthening**.
- **Rapid weakening** (wind falls 30 kt or more): 69 of 155 caught, 22 false alarms.

## How sure are these gains?

Checked by resampling whole storms (2,000 times) on 2019-2025. "Clear" means the 95% range stays above zero. This check was a separate run (newer scikit-learn, local storm file), so its values differ slightly from the table.

Version 1.4 compared with Version 1.3: track gain is clear (4.4 to 9.2 km) and wind strength gain is clear (0.08 to 0.28 kt).

Version 1.3 compared with Version 1.2: track gain is clear (0.3 to 3.6 km) and wind strength gain is clear (0.14 to 0.39 kt).

| Version 1.2 compared with | Track | Wind strength | Rapid intensification |
|---|---|---|---|
| Model without weather | clear | clear | clear |
| Version 1 | clear (2.8 to 7.8 km) | clear (0.29 to 1.27 kt) | not proven |
| Version 1.1 | same track model as Version 1 | no real change | not proven |

At the same 205 false alarms, rapid cases caught were: without weather 64, Version 1 82, Version 1.1 92, Version 1.2 93.

## Version 1.6: better track (reproduced on the laptop)

Adds how the steering winds changed over the last 6, 12 and 24 hours. Only past values are used. Run `train_v1_6.py`; version 1.5 stays unchanged. Chosen on 2001-2018, where the 24 h track error fell from 157.9 to 140.5 km.

## Version 1.9: new model mix for 48 and 72 hours (experimental; 1.8 stays the stable baseline)

Not a validated improvement yet. 12 and 24 hours stay with Version 1.8. Full tables and storm counts: `results_v1_9.txt`.

| Track km, 1.8 to 1.9 | Atlantic 2021-2022 | East Pacific 2019-2022 |
|---|---|---|
| 48 h | 251 to 233 | 229 to 217 |
| 72 h | 434 to 394 | 354 to 324 |

Two of its five parts learn only the correction to the follow-the-wind position. It is still far behind NHC (72 h, Atlantic tropical cases: 272 against 142 km). The 2024-2025 test is at the top of this page.

Files: `train_v1_9.py` (saves the model and `results_v1_9_atlantic.txt`), `test_v1_9.py`, `predict_v1_9.py`.

## Version 1.8: follow the forecast wind (experimental, not for live use; reproduced on the laptop)

Same as 1.7, but the forecast winds are read along a path that moves with the wind, 12 hours at a time, not along the storm's recent straight line. Versions 1.6 and 1.7 are unchanged.

Track error, km (same storms and times):

| Ahead | 2019-2020: 1.7 | 1.8 | 2021-2022: 1.7 | 1.8 |
|---|---|---|---|---|
| 12 h | 49 | 48 | 55 | 53 |
| 24 h | 118 | 110 | 128 | 114 |
| 48 h | 303 | 248 | 327 | 251 |
| 72 h | 540 | 412 | 527 | 434 |

On the 2021-2022 NHC cases only:

| Ahead | 1.7 | 1.8 | NHC official |
|---|---|---|---|
| 12 h | 44 | 44 | 42 |
| 24 h | 91 | 86 | 61 |
| 48 h | 213 | 175 | 96 |
| 72 h | 329 | 289 | 142 |

**NHC is still clearly better.** The idea came from studying two 2021-2022 storms, so 2019-2020 is the cleaner evidence. A real test needs new storms. Only track was tested.

Run `python train_v1_8.py` (about 25 minutes on 2 CPU cores), then `python test_v1_8.py`. Forecast data credit: see Version 1.7 below.

## Version 1.7: forecast winds (experimental, not for live use)

Adds archived ECMWF forecasts (2016-2022) from runs at least 6 hours old. Version 1.6 is unchanged. Each test year is trained on earlier years only. The method was chosen on 2019-2020 and checked on 2021-2022.

Track error, km (same storms and times):

| Ahead | 2019-2020: 1.6 | 1.7 | 2021-2022: 1.6 | 1.7 | Cases / storms (2021-2022) |
|---|---|---|---|---|---|
| 12 h | 53 | 49 | 59 | 55 | 811 / 35 |
| 24 h | 141 | 118 | 154 | 128 | 811 / 35 |
| 48 h | 393 | 303 | 408 | 327 | 672 / 31 |
| 72 h | 681 | 540 | 650 | 527 | 553 / 28 |

On the 2021-2022 NHC cases only:

| Ahead | 1.6 | 1.7 | NHC official |
|---|---|---|---|
| 12 h | 46 | 44 | 42 |
| 24 h | 113 | 91 | 61 |
| 48 h | 280 | 213 | 96 |
| 72 h | 458 | 329 | 142 |

**NHC is still clearly better.** These years had been looked at before, so a real test needs new storms. Only track was tested, and there is no live forecast feed yet.

Run `python train_v1_7.py` (about 20 minutes on 2 CPU cores), then `python predict_v1_7.py IDA "2021-08-27 12:00"`.

Forecast data: based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), obtained through WeatherBench 2 and reduced to averages around each storm.

## Compared with NHC (2019-2025, same storms and times)

Track error in km, tropical and subtropical cases:

| Ahead | This model (1.6) | NHC official | NHC baseline |
|---|---|---|---|
| 12 h | 45 | 41 | 82 |
| 24 h | 111 | 64 | 177 |
| 48 h | 302 | 110 | 378 |
| 72 h | 516 | 164 | 549 |

Wind error at 24 h: this model 9.1 kt, NHC official 7.6 kt, NHC baseline 11.1 kt.

NHC is clearly better. This model also had an easier job: it used corrected storm positions and weather data made after the event, while NHC forecasts live.

## Other oceans (2019-2025, 24 h)

Trained on Atlantic and North Indian storms to 2018 (the version 1.4 recipe). Simple guess in brackets.

| Ocean | Track, km | Wind, kt |
|---|---|---|
| East Pacific | 133 (139) | 9.8 (12.5) |
| West Pacific | 161 (229) | 10.3 (15.6) |
| South Indian | 162 (193) | 9.9 (14.0) |
| South Pacific | 197 (233) | 9.4 (13.4) |

Storm points near Australia are missing from the last two. Method and limits are in [CHANGELOG.md](CHANGELOG.md), Step 12.

## North Indian Ocean (2019-2025, 968 cases, 47 storms)

| 24-hour forecast | Simple guess | Atlantic data only | Indian data only | Atlantic + Indian |
|---|---|---|---|---|
| Track error, km | 155.6 | 183.8 | 120.9 | **118.1** |
| Wind error, kt | 15.21 | 11.04 | 9.25 | **9.09** |
| Rapid cases caught (of 74) | - | 26 | 31 | 29 |
| False alarms | - | 41 | 34 | 26 |

- Simple guess: the storm keeps moving the same way and the wind stays the same.
- The setup was chosen on 2013-2018, then tested on 2019-2025 (which had been scored once before, with Atlantic-only models).
- Training with local data matters most. The extra gain from adding Atlantic data is not proven.
- Run: `.\env\Scripts\python.exe train_ni.py` (prints the table; does not save a model).

## Data

- Storm records: [IBTrACS](https://www.ncei.noaa.gov/products/international-best-track-archive) (NOAA)
- Weather: ERA5 (ECMWF / Copernicus Climate Change Service), read from Google's public [ARCO-ERA5](https://github.com/google-research/arco-era5) copy
- 20,909 storm points, 1980-2025

## Method

- Version 1 settings were chosen by training on 1980-2012 and checking on 2013-2018. Version 1.2 and 1.3 choices were tested on 2001-2018, each 3-year block with a model trained only on earlier years. Final models were trained on 1980-2018 and tested on 2019-2025.
- Models (scikit-learn), each job averages several:
  - Track: neural network 50%, gradient boosting 37.5%, linear 12.5%
  - Wind strength: gradient boosting 70%, neural network 30%
  - Rapid intensification: gradient boosting and Extra Trees
  - The track model without weather is linear
- Weather gains were checked by resampling whole storms (bootstrap).
- For track, steering winds matter most, then 500 hPa height.

## Weaknesses

- Strength forecasts are too cautious. On validation (Version 1), when wind really rose by about 36 kt, the model predicted about 10 kt on average.
- About 7 in 10 rapid intensification alerts are false.
- Track error grows further north: 109 km below 20N, 293 km above 40N (validation).
- The test years had been looked at during development, so this is not a fully blind test.
- ERA5 is made after the event, so live accuracy would likely be worse.
- Official NHC forecasts are clearly better (see the comparison above).

Example: for Hurricane Lee (7 Sep 2023) Version 1 raised a correct rapid intensification alert, but forecast 94 kt when the wind reached 135 kt.

## Run it (Windows PowerShell, Python 3.13)

```
py -3.13 -m venv env
.\env\Scripts\python.exe -m pip install -r requirements.txt
.\env\Scripts\python.exe predict.py DORIAN "2019-09-01 00:00"
.\env\Scripts\python.exe chat.py
```

`predict.py` uses the newest model file it finds.
The first run downloads the storm records from NOAA.
In `chat.py`, ask for example: `how did Lee do on 2023-09-07?`
The answer is written by plain code. A local language model (Llama 3.2 3B) was tried, but it got facts wrong.

## Files

| File | What it does |
|---|---|
| `get_weather.py` | Builds the weather values around each storm (many hours) |
| `train.py` | Trains and tests the three models |
| `land.py` | The Version 1.1 land factor |
| `wind_factors.csv.gz` | Mid-level shear, rising air and vorticity (Version 1.3) |
| `get_wind.py` | Downloads those factors |
| `train_v1_6.py`, `steering.py` | Version 1.6 track model and its new factors |
| `train_v1_7.py`, `predict_v1_7.py`, `data_v1_7.py`, `forecast.py` | Version 1.7 experiment with forecast winds |
| `train_v1_8.py`, `predict_v1_8.py`, `test_v1_8.py`, `data_v1_8.py`, `get_follow.py` | Version 1.8 experiment: forecast winds along a follow-the-wind path |
| `get_forecast.py` | Downloads the archived forecasts |
| `get_nhc.py` | Downloads NHC forecasts for the comparison |
| `train_ni.py` | North Indian Ocean training and test |
| `get_region.py` | Downloads weather factors for another ocean |
| `ni_features.csv.gz`, `ni_tracks.csv.gz` | North Indian Ocean data |
| `CHANGELOG.md` | Project notes, every update in order |
| `cyclone_extra_v1_5.joblib` | Longer forecasts, ranges and weakening (made by `train.py`) |
| `extras.py` | History factors, model blends and the neural network |
| `predict.py` | Forecast for one past storm and time |
| `chat.py` | Ask about a storm in a sentence |
| `cyclone_models_v1_3.joblib` | The Version 1.3 models (load only model files you trust) |
| `cyclone_models_v1_2.joblib` | The Version 1.2 models |
| `cyclone_models_v1.joblib` | The older Version 1 models |
| `arco_features_ALL.csv.gz` | The prepared weather values |
| `storms_NA_clean.csv.gz` | Cleaned storm list, input for `get_weather.py` |

NOAA updates IBTrACS, so a new run may give slightly different numbers.
