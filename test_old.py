"""Step 83: do the 1980-2015 storms help the first reading? Also saves paths for the second reading. Run: python test_old.py
Safe to stop and run again: finished fits are kept in old_parts/."""
import os, glob, time, numpy as np, pandas as pd
import global_data as G

old_storms = G.read("global_storms_old.csv.gz")
T_all = pd.concat([G.T, old_storms]).drop_duplicates(["SID","ISO_TIME"])
F_old = pd.concat([G.read(os.path.basename(p)) for p in sorted(glob.glob(os.path.join(G.HERE, "global_old_????_????.csv.gz")))])
F = pd.concat([F_old[F_old.BASIN != "SA"], G.read("global_follow.csv.gz")])
G.T = T_all; G.x = G.build(F)
OUT = os.path.join(G.HERE, "old_parts"); os.makedirs(OUT, exist_ok=True)

jobs = []   # (name, h, which rows train, which rows are predicted)
for h in (12, 24, 48, 72):
    for year in (2019, 2020, 2021, 2022):
        jobs.append((f"new_{h}_{year}", h, (2016, year-1), (year, year)))
for h in (12, 24, 48, 72):
    for a, b in ((2016, 2018), (2019, 2019), (2020, 2020), (2021, 2021), (2022, 2022)):
        jobs.append((f"all_{h}_{a}", h, (1980, a-1), (a, b)))
    for a in (1980, 1992, 2004):
        jobs.append((f"block_{h}_{a}", h, None, (a, a+11)))

T0, ran, cache = time.time(), 0, {}
for i, (name, h, past, pred) in enumerate(jobs, 1):
    path = f"{OUT}/{name}.csv.gz"
    if os.path.exists(path):
        continue
    if h not in cache:
        cache = {h: G.rows(h)}
    d, cols, _ = cache[h]
    y = d.ISO_TIME.dt.year
    test = d[y.between(*pred)]
    train = d[y.between(*past)] if past else d[(y <= 2015) & ~y.between(*pred)]
    e, n = [m.predict(test[cols]) for m in G.fit(train, cols)]
    la = test.LAT.values + n/111.2
    lo = test.LON.values + e/(111.2*np.cos(np.radians((test.LAT.values + la)/2)))
    r = test[["SID","ISO_TIME","BASIN"]].copy()
    r["err"], r["lat"], r["lon"] = np.hypot(e - test.te, n - test.tn), la.round(3), ((lo + 180) % 360 - 180).round(3)
    r.to_csv(path, index=False); ran += 1
    used = (time.time()-T0)/60
    print(f"{i}/{len(jobs)} {name}: train {len(train)} | {used:.0f} min used, about {used/ran*(len(jobs)-i):.0f} min left", flush=True)
print("done", flush=True)
