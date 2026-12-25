"""Replay one past storm time with Version 1.9 (experimental, 48 and 72 h, 2016-2022 only).
python predict_v1_9.py IDA "2021-08-27 12:00" """
import os, sys, joblib, numpy as np, pandas as pd
import data_v1_8 as D
import train_v1_9 as V9

if len(sys.argv) != 3:
    raise SystemExit('Use:  python predict_v1_9.py NAME "YYYY-MM-DD HH:00"')
name, when = sys.argv[1].upper(), pd.Timestamp(sys.argv[2])
names = pd.read_csv(os.path.join(D.HERE, "storms_NA_clean.csv.gz"), usecols=["SID","NAME","SEASON"])
sids = names[(names.NAME == name) & (names.SEASON == when.year)].SID.unique()
saved = joblib.load(os.path.join(D.HERE, "cyclone_track_v1_9.joblib"))
print(f"{name} {when:%Y-%m-%d %H:%M}  Version 1.9, experimental (for 12 and 24 h use predict_v1_8.py)")
if when.year <= 2020:
    print("Note: the model learned from this year, so this is not a fair test. Use 2021 or 2022.")
shown = 0
for h, m in saved["ahead"].items():
    x = D.rows(h)[0]
    r = x[x.SID.isin(sids) & (x.ISO_TIME == when) & x.has]
    if not len(r):
        continue
    r = r.iloc[:1]
    e, n = (v[0] for v in V9.predict(m["track"], r, m["cols"]))
    lat = r.LAT.iloc[0] + n/111.2
    lon = r.LON.iloc[0] + e/(111.2*np.cos(np.radians((r.LAT.iloc[0] + lat)/2)))
    miss = np.hypot(e - r.te.iloc[0], n - r.tn.iloc[0])
    print(f"  +{h:2d} h  forecast {lat:5.1f}, {lon:6.1f}   real {r.lat_h.iloc[0]:5.1f}, {r.lon_h.iloc[0]:6.1f}   error {miss:4.0f} km")
    shown += 1
if not shown:
    print("No data for that storm and time. It must be a 2016-2022 Atlantic storm at 00, 06, 12 or 18 UTC.")
