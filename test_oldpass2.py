"""Step 88: add the 1980-2015 storms (both readings), test 2019-2022. Run after test_newpath.py: python test_oldpass2.py"""
import os, glob, time, numpy as np, pandas as pd
import global_data as G, second_global as S2
src = open(os.path.join(G.HERE, "test_newpath.py")).read()
exec(src[src.index("def fit_fix"):src.index("T0, out, done =")])

G.T = pd.concat([G.T, G.read("global_storms_old.csv.gz")]).drop_duplicates(["SID","ISO_TIME"])
def files(pat): return pd.concat([G.read(os.path.basename(p)) for p in sorted(glob.glob(os.path.join(G.HERE, pat)))])
F = files("global_old_????_????.csv.gz")
G.x = G.build(pd.concat([F[F.BASIN != "SA"], G.read("global_follow.csv.gz")]))
P = pd.concat([files("global_oldpass2_????_????.csv.gz"), G.read("global_pass2_all.csv.gz")])

T0, out, done = time.time(), [], 0
for h in (72, 48, 24, 12):
    n, cn, sn = S2.add(h, P)
    n = n[sn].reset_index(drop=True); cn = cn + G.BASIN_COLS
    for year in (2019, 2020, 2021, 2022):
        yr = n.ISO_TIME.dt.year
        tr, te = n[yr < year], n[yr == year]
        r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"] = h
        r["old"] = err(G.fit(tr, cn), te, cn)
        r["oldfix"] = err(fit_fix(tr, cn), te, cn, True)
        out.append(r); done += 1
        pd.concat(out).to_csv(os.path.join(G.HERE, "results_oldpass2_cases.csv.gz"), index=False)
        used = (time.time()-T0)/60
        print(f"{h} h, {year} | {done}/16 | train {len(tr)} | old {r.old.mean():.1f} fix {r.oldfix.mean():.1f} | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(out)
prev = G.read("results_newpath_cases.csv.gz")[["h","SID","ISO_TIME","base","path"]]
m = S.merge(prev, on=["h","SID","ISO_TIME"])
print("rows", len(S), len(prev), len(m))
rng = np.random.default_rng(0)
def ci(g, a, b):
    s = (g[a] - g[b]).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    lo, hi = np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5]); return f"({lo:+.1f} to {hi:+.1f})"
lines = ["Step 88: 2019-2022, track km, lower is better. Ranges: first minus second, 95%, storms resampled."]
for basin in ["ALL"] + G.BASINS:
    for h, g in m[(m.BASIN == basin) | (basin == "ALL")].groupby("h"):
        lines.append(f"{basin:4s}{h:3d} h {len(g):5d}  base {g.base.mean():6.1f}  path {g.path.mean():6.1f}  old {g.old.mean():6.1f}  fix {g.oldfix.mean():6.1f}"
                     f" | old-path {ci(g,'old','path')} | old-base {ci(g,'old','base')} | fix-old {ci(g,'oldfix','old')}")
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_oldpass2.txt"), "w").write(text + "\n")
