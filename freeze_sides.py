"""Step 95: freeze the side-wind model (second reading only; the first reading is Version 3.1's). Run: python freeze_sides.py"""
import os, time, joblib, numpy as np, pandas as pd
import global_data as G, second_global as S2
src = open(os.path.join(G.HERE, "test_sides_old.py")).read()
exec(src[:src.index("CASES = os.path.join")])
T0, M = time.time(), {}
for i, h in enumerate((12, 24, 48, 72), 1):
    n, cn, sn = S2.add(h, P)
    m = n[sn].merge(D.drop(columns="BASIN"), on=["SID","ISO_TIME"], how="left", validate="1:1", suffixes=("", "_sd")).reset_index(drop=True)
    m, extra = add_sides(m, h)
    cols = cn + G.BASIN_COLS + extra
    assert m.ISO_TIME.dt.year.max() <= 2022
    M[h] = {"second": fit_fix(m, cols), "cols2": cols}
    used = (time.time()-T0)/60
    print(f"{h} h | {i}/4 | trained on {len(m)} | {used:.0f} min used, about {used/i*(4-i):.0f} min left", flush=True)
joblib.dump(M, os.path.join(G.HERE, "frozen_sides_second.joblib"), compress=3)
print("saved", flush=True)
