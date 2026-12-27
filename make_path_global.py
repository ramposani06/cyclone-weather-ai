"""First-reading paths for the second reading (Step 76). Path for year Y: model trained on earlier years only.
A = trained on Atlantic only, B = trained on all oceans. Run: python make_path_global.py"""
import time, os, numpy as np, pandas as pd
import global_data as G

T0, done, out = time.time(), 0, None
base = G.x[["SID","ISO_TIME","BASIN","south","LAT","LON"]]
for h in (12, 24, 48, 72):
    d, cols, _ = G.rows(h)
    y = d.ISO_TIME.dt.year
    part = {}
    for year in range(2017, 2023):
        test = d[y == year]
        for name, past in (("A", d[(y < year) & (d.BASIN == "NA")]), ("B", d[y < year])):
            m = G.fit(past, cols)
            la = test.LAT.values + m[1].predict(test[cols]) / 111.2
            lo = test.LON.values + m[0].predict(test[cols]) / (111.2*np.cos(np.radians((test.LAT.values + la)/2)))
            p = test[["SID","ISO_TIME"]].copy()
            p[f"p{name}_lat_{h}"], p[f"p{name}_lon_{h}"] = la.round(3), ((lo + 180) % 360 - 180).round(3)
            part.setdefault(name, []).append(p); done += 1
            used = (time.time()-T0)/60
            print(f"{h} h, {year}, {name} | {done}/48 | {used:.0f} min used, about {used/done*(48-done):.0f} min left", flush=True)
    for name in ("A","B"):
        base = base.merge(pd.concat(part[name]), on=["SID","ISO_TIME"], how="left")
base.to_csv(os.path.join(G.HERE, "path_global.csv.gz"), index=False)
print("done", len(base))
