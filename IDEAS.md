# Ideas to try, one at a time

Rules: write the pass rule in CHANGELOG.md before the run. Test on the same storms as the current model. Keep 2023 unused until the final check.

| # | Idea | Why | Status |
|---|---|---|---|
| 1 | Side winds (north, south, east, west of the path) | The model sees only an average around the storm | PASSED on 2016-2022 and 1980-2022 data (Steps 92-93). 2024-2025 check PASSED (Step 95): Version 3.2 |
| 2 | Use ECMWF's own storm track as an input | Its track was more accurate than ours; a mix (1.9) helped on 2021-2022 | Tried with side winds, Atlantic (Step 96): no gain on top of the found ECMWF path |
| 3 | Forecast ensemble (average and spread of many forecasts) | New information | Tried (Steps 97-98): passed, but only about 1% at 48-72 h; no new version |
| 4 | Different sampling distances | Only if idea 1 helps | Can be tried now |
| 5 | Third wind reading along the newest path | The second reading helped; a smaller gain is expected | Not tried |

## Already tried without a clear gain (do not repeat without a new reason)
Sea temperature, ocean heat, cloud temperatures, storm size, deeper steering winds, wider pressure map, jet-stream map, NHC correction, ocean balancing, own-ocean models, longer movement history, motion minus wind, absolute-error trees, extra weight on recent years, first-path hint, gap between readings, side winds added to the found ECMWF path.
