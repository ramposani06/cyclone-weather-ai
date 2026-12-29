"""Step 90: both frozen first readings for the other five oceans, 2024-2025. Run: python make_path_other.py"""
import os, joblib, numpy as np, pandas as pd
import global_data as G

def load():
    """Point the storm table at the 2024-2025 files. Changes no model."""
    G.T = G.read("other_storms.csv.gz")
    G.x = G.build(G.read("other_follow.csv.gz"))

if __name__ == "__main__":
    load()
    for name, file in (("30", "frozen_global.joblib"), ("next", "frozen_next_first.joblib")):
        M = joblib.load(os.path.join(G.HERE, file)); out = None
        for h in (12, 24, 48, 72):
            d, _, _ = G.rows(h)          # cases with a known outcome
            e, n = [m.predict(d[M[h]["cols"]]) for m in M[h]["first"]]
            la = d.LAT.values + n/111.2
            lo = d.LON.values + e/(111.2*np.cos(np.radians((d.LAT.values + la)/2)))
            p = d[["SID","ISO_TIME"]].copy()
            p[f"p_lat_{h}"], p[f"p_lon_{h}"] = la.round(3), ((lo + 180) % 360 - 180).round(3)
            out = p if out is None else out.merge(p, on=["SID","ISO_TIME"], how="outer")
            print(name, h, "h:", len(p), "cases", flush=True)
        out.sort_values(["SID","ISO_TIME"]).to_csv(os.path.join(G.HERE, f"path_other_{name}.csv.gz"), index=False)
