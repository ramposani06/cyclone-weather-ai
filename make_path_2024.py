"""Saved 1.8's own predicted path for 2024-2025, for the second reading (Step 70). Run: python make_path_2024.py"""
import os, joblib, numpy as np, pandas as pd
_read = pd.read_csv
NEW = {"forecast_features.csv.gz": "new_straight.csv.gz", "forecast_follow.csv.gz": "new_follow.csv.gz"}
def _with_new(path, *a, **k):
    d, name = _read(path, *a, **k), os.path.basename(str(path))
    if name in NEW:
        d = pd.concat([d, _read(os.path.join(os.path.dirname(str(path)), NEW[name]), *a, **k)[d.columns]], ignore_index=True)
    return d
pd.read_csv = _with_new
import data_v1_8 as D
M8 = joblib.load(os.path.join(D.HERE, "cyclone_track_v1_8.joblib"))["ahead"]
out = None
for h in (12, 24, 48, 72):
    x, _, _ = D.rows(h)
    t = x[x.ISO_TIME.dt.year.isin([2024, 2025]) & x.has]
    e, n = [m.predict(t[M8[h]["cols"]]) for m in M8[h]["track"]]
    la = t.LAT.values + n/111.2
    lo = t.LON.values + e/(111.2*np.cos(np.radians((t.LAT.values + la)/2)))
    p = t[["SID","ISO_TIME"]].copy()
    p[f"p_lat_{h}"], p[f"p_lon_{h}"] = la.round(3), ((lo + 180) % 360 - 180).round(3)
    out = p if out is None else out.merge(p, on=["SID","ISO_TIME"], how="outer")
    print(h, "h:", len(p), "cases", flush=True)
out.sort_values(["SID","ISO_TIME"]).to_csv(os.path.join(D.HERE, "path_2024_2025.csv.gz"), index=False)
