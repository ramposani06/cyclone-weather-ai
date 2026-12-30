"""Step 91: three ideas on the old-storm model, train 1980-2018, test 2019-2022. Run: python test_ideas2.py"""
import os, glob, time, numpy as np, pandas as pd
import global_data as G, second_global as S2
src = open(os.path.join(G.HERE, "test_oldpass2.py")).read()
new = open(os.path.join(G.HERE, "test_newpath.py")).read()
exec(new[new.index("def fit_fix"):new.index("T0, out, done =")])
exec(src[src.index("G.T = pd.concat"):src.rindex("T0, out, done =")])
path = G.read("path_old.csv.gz")

T0, out, done = time.time(), [], 0
for h in (72, 48):
    z, cols, seen = S2.add(h, P); z = z[seen].reset_index(drop=True); cols = cols + G.BASIN_COLS
    q = z[["SID","ISO_TIME"]].merge(path[["SID","ISO_TIME",f"p_lat_{h}",f"p_lon_{h}"]], on=["SID","ISO_TIME"], how="left")
    z["p_east"], z["p_north"] = G.move(z.LAT, z.LON, q[f"p_lat_{h}"], q[f"p_lon_{h}"])
    z["gap_east"], z["gap_north"] = z.f_east_2 - z.f_east, z.f_north_2 - z.f_north
    y = z.ISO_TIME.dt.year
    tr, te = z[y <= 2018], z[y.between(2019, 2022)]
    r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"] = h
    runs = {"base": (tr, cols), "weight": (pd.concat([tr] + [tr[tr.ISO_TIME.dt.year >= 2016]]*2), cols),
            "hint": (tr, cols + ["p_east","p_north"]), "gap": (tr, cols + ["gap_east","gap_north"])}
    for name, (a, c) in runs.items():
        r[name] = err(fit_fix(a, c), te, c, True); done += 1
        used = (time.time()-T0)/60
        print(f"{h} h {name} | {done}/8 | {r[name].mean():.1f} km | {used:.0f} min used, about {used/done*(8-done):.0f} min left", flush=True)
    out.append(r)
S = pd.concat(out); S.to_csv(os.path.join(G.HERE, "results_ideas2_cases.csv.gz"), index=False)
rng = np.random.default_rng(0)
def ci(g, a):
    s = (g[a] - g.base).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
lines = ["Step 91: train 1980-2018, test 2019-2022, track km, lower is better. Range: idea minus base, 95%, storms resampled."]
for h, g in S.groupby("h"):
    t = f"{h:3d} h {len(g):5d}  base {g.base.mean():6.1f}"
    for k in ("weight","hint","gap"):
        lo, hi = ci(g, k); t += f" | {k} {g[k].mean():6.1f} ({lo:+.1f} to {hi:+.1f})"
    lines.append(t)
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_ideas2.txt"), "w").write(text + "\n")
