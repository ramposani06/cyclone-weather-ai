"""Saved 1.8's predicted path for East Pacific storms 2019-2022 (Step 73). Run: python make_path_ep.py"""
import ep_data, os, joblib, numpy as np, pandas as pd
import data_v1_8 as D
M8 = joblib.load(os.path.join(D.HERE, "cyclone_track_v1_8.joblib"))["ahead"]
out = None
for h in (12, 24, 48, 72):
    x, _, _ = D.rows(h)
    t = x[x.ISO_TIME.dt.year.between(2019, 2022) & x.has]
    X = t.reindex(columns=M8[h]["cols"])          # 12 extra wind factors were never downloaded for this ocean: blank
    e, n = [m.predict(X) for m in M8[h]["track"]]
    la = t.LAT.values + n/111.2
    lo = t.LON.values + e/(111.2*np.cos(np.radians((t.LAT.values + la)/2)))
    p = t[["SID","ISO_TIME"]].copy()
    p[f"p_lat_{h}"], p[f"p_lon_{h}"] = la.round(3), ((lo + 180) % 360 - 180).round(3)
    out = p if out is None else out.merge(p, on=["SID","ISO_TIME"], how="outer")
    print(h, "h:", len(p), "cases", t.SID.nunique(), "storms, error", round(float(np.hypot(e-t.te, n-t.tn).mean()),1), flush=True)
out.sort_values(["SID","ISO_TIME"]).to_csv(os.path.join(D.HERE, "path_ep.csv.gz"), index=False)
