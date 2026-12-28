"""Step 83 scores and second-reading paths, from old_parts/. Run after test_old.py."""
import os, glob, numpy as np, pandas as pd
import global_data as G
def part(n): return G.read(f"old_parts/{n}.csv.gz")
rng = np.random.default_rng(0)
lines = ["Step 83: FIRST reading only, track km 2019-2022. new = trained 2016..Y-1, all = 1980..Y-1. Range: all minus new, 95%, storms resampled."]
table = []
for h in (12, 24, 48, 72):
    for year in (2019, 2020, 2021, 2022):
        a = part(f"all_{h}_{year}")[["SID","ISO_TIME","BASIN","err"]].rename(columns={"err": "all"})
        b = part(f"new_{h}_{year}")[["SID","ISO_TIME","err"]].rename(columns={"err": "new"})
        table.append(a.merge(b, on=["SID","ISO_TIME"]).assign(h=h))
S = pd.concat(table)
for basin in ["NA","EP","WP","NI","SI","SP"]:
    lines.append(f"\n{basin}\n  ahead cases    new    all   all - new")
    for h, g in S[S.BASIN == basin].groupby("h"):
        s = (g["all"] - g.new).groupby(g.SID).agg(["sum","count"]).values
        i = rng.integers(0, len(s), (5000, len(s)))
        lo, hi = np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
        lines.append(f"  {h:3d} h {len(g):5d} {g.new.mean():6.1f} {g['all'].mean():6.1f}   ({lo:+.1f} to {hi:+.1f})")
text = "\n".join(lines); print(text)
open(os.path.join(G.HERE, "results_old_first.txt"), "w").write(text + "\n")
# paths for the second reading: every storm time, each predicted by a model that did not see it
out = None
for h in (12, 24, 48, 72):
    p = pd.concat([part(os.path.basename(f)[:-7]) for f in sorted(glob.glob(os.path.join(G.HERE, f"old_parts/block_{h}_*.csv.gz")))
                   + sorted(glob.glob(os.path.join(G.HERE, f"old_parts/all_{h}_*.csv.gz")))])
    p = p[["SID","ISO_TIME","lat","lon"]].rename(columns={"lat": f"p_lat_{h}", "lon": f"p_lon_{h}"})
    assert not p.duplicated(["SID","ISO_TIME"]).any()
    out = p if out is None else out.merge(p, on=["SID","ISO_TIME"], how="outer")
out.sort_values(["SID","ISO_TIME"]).to_csv(os.path.join(G.HERE, "path_old.csv.gz"), index=False)
print("\npaths:", len(out))
