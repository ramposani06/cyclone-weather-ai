"""Step 89: freeze the 1980-2022 all-ocean model. Run: python freeze_next.py"""
import os, glob, time, joblib, numpy as np, pandas as pd
import global_data as G, second_global as S2
src = open(os.path.join(G.HERE, "test_oldpass2.py")).read()
new = open(os.path.join(G.HERE, "test_newpath.py")).read()
exec(new[new.index("def fit_fix"):new.index("def err")])
exec(src[src.index("G.T = pd.concat"):src.rindex("T0, out, done =")])
T0, M = time.time(), {}
for i, h in enumerate((12, 24, 48, 72), 1):
    d, cols, _ = G.rows(h)
    z, zcols, seen = S2.add(h, P); z = z[seen].reset_index(drop=True); zcols = zcols + G.BASIN_COLS
    assert d.ISO_TIME.dt.year.max() <= 2022 and z.ISO_TIME.dt.year.max() <= 2022
    M[h] = {"first": G.fit(d, cols), "cols": cols, "second": fit_fix(z, zcols), "cols2": zcols}
    used = (time.time()-T0)/60
    print(f"{h} h | {i}/4 | trained on {len(z)} | {used:.0f} min used, about {used/i*(4-i):.0f} min left", flush=True)
for part in ("first", "second"):
    k = "cols" if part == "first" else "cols2"
    joblib.dump({h: {part: M[h][part], k: M[h][k]} for h in M}, os.path.join(G.HERE, f"frozen_next_{part}.joblib"), compress=3)
print("saved", flush=True)
