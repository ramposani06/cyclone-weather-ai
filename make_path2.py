"""Version 1.8's own predicted path, for reading the forecast winds a second time (Step 68).
The path for year Y is predicted by a model trained on years before Y only. Run: python make_path2.py"""
import os, time, numpy as np, pandas as pd
import data_v1_8 as D

T0, out, done = time.time(), None, 0
for h in (12, 24, 48, 72):
    x, _, cols = D.rows(h)
    y = x.ISO_TIME.dt.year
    parts = []
    for year in range(2016, 2023):
        past, test = x[y < year], x[(y == year) & x.has]
        use = [c for c in cols if past[c].nunique() > 1]     # 2016 has no earlier forecasts
        m = D.fit(past, use)
        la = test.LAT.values + m[1].predict(test[use]) / 111.2
        lo = test.LON.values + m[0].predict(test[use]) / (111.2*np.cos(np.radians((test.LAT.values + la)/2)))
        p = test[["SID","ISO_TIME"]].copy()
        p[f"p_lat_{h}"], p[f"p_lon_{h}"] = la.round(3), ((lo + 180) % 360 - 180).round(3)
        parts.append(p); done += 1
        used = (time.time()-T0)/60
        print(f"{h} h, {year} | {done}/28 | {used:.1f} min used, about {used/done*(28-done):.1f} min left", flush=True)
    p = pd.concat(parts)
    out = p if out is None else out.merge(p, on=["SID","ISO_TIME"], how="outer")
out.sort_values(["SID","ISO_TIME"]).to_csv(os.path.join(D.HERE, "path2.csv.gz"), index=False)
print("done", len(out))
