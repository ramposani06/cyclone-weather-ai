"""Step 95: frozen side-wind model against Version 3.1 on 2024-2025, all six oceans. Rules are in CHANGELOG. Run: python test_sides_2024.py"""
import os, joblib, numpy as np, pandas as pd
import global_data as G, second_global as S2
from make_path_other import load
src = open(os.path.join(G.HERE, "test_sides.py")).read()
exec(src[src.index("def add_sides"):src.index("T0, out, done =")])
M31 = joblib.load(os.path.join(G.HERE, "frozen_next_second.joblib"))
MS = joblib.load(os.path.join(G.HERE, "frozen_sides_second.joblib"))
D = G.read("sides_2024.csv.gz")
out = []
def run(p):
    for h in (12, 24, 48, 72):
        n, _, seen = S2.add(h, p)
        t = n[seen].merge(D.drop(columns="BASIN"), on=["SID","ISO_TIME"], how="left", validate="1:1", suffixes=("", "_sd")).reset_index(drop=True)
        assert t.sd_north_su_here0.notna().mean() > 0.99
        t, _ = add_sides(t, h)
        r = t[["SID","ISO_TIME","BASIN"]].copy(); r["h"] = h
        for k, M in (("v31", M31), ("sides", MS)):
            e, north = [m.predict(t[M[h]["cols2"]]) for m in M[h]["second"]]   # both predict a correction
            r[k] = np.hypot(e + t.f_east_2 - t.te, north + t.f_north_2 - t.tn)
        out.append(r)
        print(h, "h:", len(r), "cases", flush=True)
import data_global_2024                      # Atlantic storms
run(G.read("next_pass2.csv.gz"))
load()                                       # the other five oceans
run(G.read("other_pass2_next.csv.gz"))
R = pd.concat(out)
R.to_csv(os.path.join(G.HERE, "results_sides_2024_cases.csv.gz"), index=False)
rng = np.random.default_rng(0)
def ci(g):
    s = (g.sides - g.v31).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (5000, len(s)))
    lo, hi = np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
    return f"{(g.sides-g.v31).mean():+7.1f} ({lo:+.1f} to {hi:+.1f})", hi
lines = ["Step 95: frozen side-wind model on 2024-2025. Track km, lower is better. 95% ranges, storms resampled.",
         "", "          ahead cases storms    3.1  sides | sides - 3.1"]
passed = []
for name, pick in [("ALL", R.BASIN.notna()), ("NA", R.BASIN == "NA"), ("other 5", R.BASIN != "NA")] + [(b, R.BASIN == b) for b in ["EP","WP","NI","SI","SP"]]:
    for h, g in R[pick].groupby("h"):
        text, hi = ci(g)
        if name == "ALL" and h in (48, 72): passed.append(hi < 0)
        lines.append(f"  {name:7s} {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.v31.mean():6.1f} {g.sides.mean():6.1f} | {text}")
lines.append(f"\nRule (all oceans, 48 and 72 h): {'PASSED' if len(passed) == 2 and all(passed) else 'NOT passed'}")
text = "\n".join(lines)
open(os.path.join(G.HERE, "results_sides_2024.txt"), "w").write(text + "\n")
print("\n" + text)
