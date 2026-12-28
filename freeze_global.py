"""Step 79: freeze the all-ocean model (2016-2022). Run: python freeze_global.py"""
import os, time, joblib
import global_data as G, second_global as S
p = G.read("global_pass2_B.csv.gz")
T0, M = time.time(), {}
for i, h in enumerate((12, 24, 48, 72), 1):
    d, cols, _ = G.rows(h)
    z, zcols, seen = S.add(h, p); assert seen.all()
    zcols = zcols + G.BASIN_COLS
    M[h] = {"first": G.fit(d, cols), "cols": cols, "second": G.fit(z, zcols), "cols2": zcols}
    used = (time.time()-T0)/60
    print(f"{h} h | {i}/4 | {used:.0f} min used, about {used/i*(4-i):.0f} min left", flush=True)
joblib.dump(M, os.path.join(G.HERE, "frozen_global.joblib"), compress=3)
