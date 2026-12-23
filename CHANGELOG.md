# Project notes: how this project changed

Oldest first. New updates are added at the bottom. Atlantic scores are on 2019-2025 (3,120 cases).
Track = km error, wind = knot error (lower is better). "Rapid" = rapid intensification cases caught of 140, with false alarms.

## Dec 22, 2026: Version 1
- First models with ERA5 weather around each storm.
- Track 175.9 km, wind 8.88 kt, rapid 85 caught / 233 false.
- Without weather: track 205.6 km, wind 9.35 kt, rapid 58 caught / 167 false.
- A local language model was tried for the chat script, but it stated wrong facts. Replaced by plain code.

## Dec 22: Version 1.1 (land)
- Added distance to land, now and along the model's own forecast path.
- Track 175.9 km (same model), wind 8.20 kt, rapid 89 / 210.

## Dec 22: Version 1.2 (storm history)
- Added pressure, earlier wind, speed, and blends of models.
- Track 170.4 km, wind 8.15 kt, rapid 92 / 205.
- Checked by resampling storms: the rapid-intensification gain over Version 1.1 is not proven.

## Dec 22: ideas tested that did not clearly help
Tested on 2001-2018: longer history, shear/dry-air mixes, storm type, 12-hour weather change,
water ahead of the storm, storm size.

## Dec 22-23: screening more weather factors
- On a 2004-2018 sample, mid-level shear looked like it cut many false alarms.
- **Correction:** on all years 2001-2018 that rapid-intensification gain did not hold.
  Track (vorticity) and wind strength (shear and rising air) still improved.

## Dec 23: Version 1.3 (mid-level shear, rising air, vorticity)
- Track 168.6 km, wind 7.93 kt. Rapid unchanged from 1.2.

## Dec 23: first test on another ocean (North Indian)
- Atlantic Version 1.3 models, no retraining, 47 storms of 2019-2025.
- Wind 11.04 kt (simple guess 15.21): transfers well.
- Track 183.8 km (simple guess 155.6): **worse than the guess**.

## Dec 23: trained with North Indian data
- Atlantic + Indian data: track 118.1 km, wind 9.09 kt, rapid 29 of 74 caught / 26 false.
- Indian data alone: 120.9 km, 9.25 kt, 31 / 34. So local data was the main fix;
  the extra help from Atlantic data is small and not proven.
