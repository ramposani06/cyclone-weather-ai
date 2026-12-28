"""Step 79: frozen all-ocean model on 2024-2025. Rules are in CHANGELOG. Run: python test_global_2024.py
python test_global_2024.py dry   only checks that it runs (old winds as a stand-in, no scores shown or saved)."""
import os, sys, joblib, numpy as np, pandas as pd
import data_global_2024, global_data as G, second_global as S2
dry = "dry" in sys.argv
M = joblib.load(os.path.join(G.HERE, "frozen_global.joblib"))
p = G.read("new_pass2.csv.gz" if dry else "new_global_pass2.csv.gz")
V = G.read("results_pass2_2024_cases.csv").rename(columns={"second": "v20"})
out = []
for h in (12, 24, 48, 72):
    z, _, seen = S2.add(h, p)
    t = z[seen]
    e, n = [m.predict(t[M[h]["cols2"]]) for m in M[h]["second"]]
    r = t[["SID","ISO_TIME"]].copy(); r["h"] = h
    r["new"] = np.hypot(e - t.te, n - t.tn)
    out.append(V[V.h == h].merge(r, on=["SID","ISO_TIME","h"]))
    print(h, "h:", len(out[-1]), "of", int((V.h == h).sum()), "Version 2.0 cases", flush=True)
if dry:
    sys.exit(print("dry run finished"))
R = pd.concat(out)
R.to_csv(os.path.join(G.HERE, "results_global_2024_cases.csv"), index=False)
rng = np.random.default_rng(0)
def ci(g, a, b):
    s = (g[a] - g[b]).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (5000, len(s)))
    lo, hi = np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
    return f"{(g[a]-g[b]).mean():+7.1f} ({lo:+.1f} to {hi:+.1f})"
lines = ["Step 79: frozen all-ocean model, 2024-2025 Atlantic. Track km, lower is better. 95% ranges, storms resampled.",
         "\nAll cases\n  ahead cases storms    1.8    2.0    new | new - 2.0"]
for h, g in R.groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.v18.mean():6.1f} {g.v20.mean():6.1f} {g.new.mean():6.1f} | {ci(g,'new','v20')}")
lines.append("\nSame cases as NHC\n  ahead cases storms    NHC    2.0    new | new - NHC")
for h, g in R.dropna(subset=["nhc"]).groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.nhc.mean():6.1f} {g.v20.mean():6.1f} {g.new.mean():6.1f} | {ci(g,'new','nhc')}")
text = "\n".join(lines)
open(os.path.join(G.HERE, "results_global_2024.txt"), "w").write(text + "\n")
print("\n" + text)
