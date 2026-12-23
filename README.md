# Cyclone Weather AI (Version 1.1)

Predicts, 24 hours ahead, for North Atlantic storms:

1. **Track:** where the storm will be
2. **Strength:** how its wind speed will change
3. **Rapid intensification:** the chance that wind rises by 30 knots or more

**This is a research project on past storms. It is not an official forecast or warning.** It does not run on live storms yet. North Atlantic only for now; more regions are planned.

## Results on 2019-2025 (3,120 cases, 135 storms)

| Measure | Simple baseline | Without weather | Version 1 | Version 1.1 |
|---|---|---|---|---|
| Track error (lower is better) | 258.0 km | 205.6 km | 175.9 km | **175.9 km** |
| Wind error (lower is better) | 11.92 kt | 9.35 kt | 8.88 kt | **8.20 kt** |
| Rapid cases caught (of 140) | - | 58 | 85 | **89** |
| False alarms | - | 167 | 233 | **210** |

Version 1 uses the weather values. Version 1.1 adds a land factor: distance to land now and along the model's own 24-hour forecast path. It does not change the track model.

Baselines: track = the storm keeps moving the same way; wind = no change.
Version 1.1 rapid intensification alerts: recall 64%, precision 30%.
The land factor was chosen on 2013-2018 (there, false alarms fell from 89 to 68 and wind error from 8.15 to 7.69 kt), before it was run on 2019-2025.

## Data

- Storm records: [IBTrACS](https://www.ncei.noaa.gov/products/international-best-track-archive) (NOAA)
- Weather: ERA5 (ECMWF / Copernicus Climate Change Service), read from Google's public [ARCO-ERA5](https://github.com/google-research/arco-era5) copy
- 20,909 storm points, 1980-2025

## Method

- Settings were chosen by training on 1980-2012 and checking on 2013-2018. Final models were trained on 1980-2018 and tested on 2019-2025.
- Models: gradient boosting (scikit-learn). The track model without weather is linear.
- Weather gains were checked by resampling whole storms (bootstrap).
- For track, steering winds matter most, then 500 hPa height.

## Weaknesses

- Strength forecasts are too cautious. On validation (Version 1), when wind really rose by about 36 kt, the model predicted about 10 kt on average.
- About 7 in 10 rapid intensification alerts are false.
- Track error grows further north: 109 km below 20N, 293 km above 40N (validation).
- The test years had been looked at during development, so this is not a fully blind test.
- ERA5 is made after the event, so live accuracy would likely be worse.
- Not yet compared with official NHC forecasts on the same cases.

Example: for Hurricane Lee (7 Sep 2023) Version 1 raised a correct rapid intensification alert, but forecast 94 kt when the wind reached 135 kt.

## Run it (Windows PowerShell, Python 3.13)

```
py -3.13 -m venv env
.\env\Scripts\python.exe -m pip install -r requirements.txt
.\env\Scripts\python.exe predict.py DORIAN "2019-09-01 00:00"
.\env\Scripts\python.exe chat.py
```

Run `train.py` first to build the newest model; without it, `predict.py` uses the saved Version 1 model.
The first run downloads the storm records from NOAA.
In `chat.py`, ask for example: `how did Lee do on 2023-09-07?`
The answer is written by plain code. A local language model (Llama 3.2 3B) was tried, but it got facts wrong.

## Version 1.2 (being tested)

Adds storm history (pressure, earlier wind, speed), more weather values for track, and blends of models.
Past-storm tests on 2001-2018 (290 storms, each block tested with a model trained only on earlier years):

| Measure | Before | Version 1.2 |
|---|---|---|
| Track error (Version 1 before) | 171.3 km | 165.4 km |
| Wind error (Version 1.1 before) | 8.42 kt | about 8.3 kt |
| False alarms when catching 150 of 319 rapid cases (1.1 before) | 448 | 375 |

Many options were tried on these years, so the gains may be a little optimistic. The rapid intensification gain is not fully proven.
Results on 2019-2025 are not added yet. `train.py` now builds Version 1.2.

## Files

| File | What it does |
|---|---|
| `get_weather.py` | Builds the weather values around each storm (many hours) |
| `train.py` | Trains and tests the three models |
| `land.py` | The Version 1.1 land factor |
| `extras.py` | Version 1.2 history factors and model blends |
| `predict.py` | Forecast for one past storm and time |
| `chat.py` | Ask about a storm in a sentence |
| `cyclone_models_v1.joblib` | The trained models (load only model files you trust) |
| `arco_features_ALL.csv.gz` | The prepared weather values |
| `storms_NA_clean.csv.gz` | Cleaned storm list, input for `get_weather.py` |

NOAA updates IBTrACS, so a new run may give slightly different numbers.
