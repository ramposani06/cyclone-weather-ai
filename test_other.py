"""Step 90: 1980-2022 model against Version 3.0 on the other five oceans, 2024-2025. Rules are in CHANGELOG. Run: python test_other.py"""
import os, joblib, numpy as np, pandas as pd
import global_data as G, second_global as S2
from make_path_other import load
load()
files = {"v30": ("frozen_global.joblib", "30"), "new": ("frozen_next_second.joblib", "next")}
M = {k: joblib.load(os.path.join(G.HERE, f)) for k, (f, _) in files.items()}
P = {k: G.read(f"other_pass2_{n}.csv.gz") for k, (_, n) in files.items()}
out = []
for h in (12, 24, 48, 72):
    R = None
    for k in files:
        z, _, seen = S2.add(h, P[k]); t = z[seen]
        e, n = [m.predict(t[M[k][h]["cols2"]]) for m in M[k][h]["second"]]
        if k == "new": e, n = e + t.f_east_2.values, n + t.f_north_2.values      # this model predicts a correction
        r = t[["SID","ISO_TIME","BASIN"]].copy()
        r[k] = np.hypot(e - t.te, n - t.tn)
        r["still" if k == "v30" else "still2"] = np.hypot(t.e12*h/12 - t.te, t.n12*h/12 - t.tn)    # same movement as last 12 h
        R = r if R is None else R.merge(r, on=["SID","ISO_TIME","BASIN"])
    out.append(R.assign(h=h))
    print(h, "h:", len(R), "cases", flush=True)
R = pd.concat(out).drop(columns="still2")
R.to_csv(os.path.join(G.HERE, "results_other_cases.csv.gz"), index=False)
rng = np.random.default_rng(0)
def ci(g):
    s = (g.new - g.v30).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (5000, len(s)))
    lo, hi = np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
    return f"{(g.new-g.v30).mean():+7.1f} ({lo:+.1f} to {hi:+.1f})"
lines = ["Step 90: other five oceans, 2024-2025. Track km, lower is better. 95% ranges, storms resampled.",
         "still = keeps moving as in the last 12 h.", "", "       ahead cases storms  still    3.0    new | new - 3.0"]
for basin in ["ALL","EP","WP","NI","SI","SP"]:
    for h, g in R[(R.BASIN == basin) | (basin == "ALL")].groupby("h"):
        lines.append(f"  {basin:4s} {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.still.mean():6.1f} {g.v30.mean():6.1f} {g.new.mean():6.1f} | {ci(g)}")
text = "\n".join(lines)
open(os.path.join(G.HERE, "results_other.txt"), "w").write(text + "\n")
print("\n" + text)
