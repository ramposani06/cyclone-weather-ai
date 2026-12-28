"""The frozen all-ocean first reading for 2024-2025 (Step 79). Run: python make_path_global_2024.py"""
import os, joblib, numpy as np
import data_global_2024, global_data as G
M = joblib.load(os.path.join(G.HERE, "frozen_global.joblib"))
out = None
for h in (12, 24, 48, 72):
    d, _, _ = G.rows(h)
    e, n = [m.predict(d[M[h]["cols"]]) for m in M[h]["first"]]
    la = d.LAT.values + n/111.2
    lo = d.LON.values + e/(111.2*np.cos(np.radians((d.LAT.values + la)/2)))
    p = d[["SID","ISO_TIME"]].copy()
    p[f"p_lat_{h}"], p[f"p_lon_{h}"] = la.round(3), ((lo + 180) % 360 - 180).round(3)
    out = p if out is None else out.merge(p, on=["SID","ISO_TIME"], how="outer")
    print(h, "h:", len(p), "cases", flush=True)
out.sort_values(["SID","ISO_TIME"]).to_csv(os.path.join(G.HERE, "path_global_2024.csv.gz"), index=False)
