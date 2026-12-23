# Cyclone Weather AI (Version 1)

Predicts, 24 hours ahead, for North Atlantic storms:

1. **Track:** where the storm will be
2. **Strength:** how its wind speed will change
3. **Rapid intensification:** the chance that wind rises by 30 knots or more

**This is a research project on past storms. It is not an official forecast or warning.** It does not run on live storms yet. North Atlantic only for now; more regions are planned.

## Results on 2019-2025 (3,120 cases, 135 storms)

| Measure | Simple baseline | Without weather | With weather |
|---|---|---|---|
| Track error (lower is better) | 258.0 km | 205.6 km | **175.9 km** |
| Wind error (lower is better) | 11.92 kt | 9.35 kt | **8.88 kt** |
| Rapid cases caught (of 140) | - | 58 | **85** |
| False alarms | - | 167 | 233 |

Baselines: track = the storm keeps moving the same way; wind = no change.
Rapid intensification alerts: recall 61%, precision 27%.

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

- Strength forecasts are too cautious. On validation, when wind really rose by about 36 kt, the model predicted about 10 kt on average.
- About 3 in 4 rapid intensification alerts are false.
- Track error grows further north: 109 km below 20N, 293 km above 40N (validation).
- The test years had been looked at during development, so this is not a fully blind test.
- ERA5 is made after the event, so live accuracy would likely be worse.
- Not yet compared with official NHC forecasts on the same cases.

Example: for Hurricane Lee (7 Sep 2023) the model raised a correct rapid intensification alert, but forecast 94 kt when the wind reached 135 kt.

## Run it (Windows PowerShell, Python 3.13)

```
py -3.13 -m venv env
.\env\Scripts\python.exe -m pip install -r requirements.txt
.\env\Scripts\python.exe predict.py DORIAN "2019-09-01 00:00"
.\env\Scripts\python.exe chat.py
```

The first run downloads the storm records from NOAA.
In `chat.py`, ask for example: `how did Lee do on 2023-09-07?`
The answer is written by plain code. A local language model (Llama 3.2 3B) was tried, but it got facts wrong.

## Version 1.1 (being tested)

Adds a land factor: distance to land now and along the model's own 24-hour forecast path.
On the 2013-2018 tuning years, rapid intensification false alarms fell from 89 to 68 (caught 45 to 47 of 99),
and strength error fell from 8.15 to 7.69 kt. Results on 2019-2025 are not added yet.
The results table above is Version 1. `train.py` now builds Version 1.1.

## Files

| File | What it does |
|---|---|
| `get_weather.py` | Builds the weather values around each storm (many hours) |
| `train.py` | Trains and tests the three models |
| `land.py` | The Version 1.1 land factor |
| `predict.py` | Forecast for one past storm and time |
| `chat.py` | Ask about a storm in a sentence |
| `cyclone_models_v1.joblib` | The trained models (load only model files you trust) |
| `arco_features_ALL.csv.gz` | The prepared weather values |
| `storms_NA_clean.csv.gz` | Cleaned storm list, input for `get_weather.py` |

NOAA updates IBTrACS, so a new run may give slightly different numbers.
