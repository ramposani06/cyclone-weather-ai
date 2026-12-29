"""Step 85 check: the winning ideas on 2019-2022, each year trained on 1980..Y-1. Run after test_old.py and test_ideas.py."""
import os, time, numpy as np, pandas as pd
src = open("test_ideas.py").read()
exec(src[:src.index("T0, out, done, total")])
T0, out, done = time.time(), [], 0
for h in (48, 72):
    d, cols, _ = G.rows(h)
    y = d.ISO_TIME.dt.year
    for year in (2019, 2020, 2021, 2022):
        tr, te = d[y < year], d[y == year]
        res = {"small": [], "big": []}
        for axis, t in (("east","te"), ("north","tn")):
            fix_tr, fix_te = tr[f"f_{axis}"], te[f"f_{axis}"].values
            target = tr[t] - fix_tr
            a = trees(tr, cols, target).predict(te[cols]); b = trees(tr, cols, target, max_leaf_nodes=63).predict(te[cols])
            c = ridge(tr, cols, target).predict(te[cols]); n = NeuralNet().fit(tr[cols], target).predict(te[cols])
            res["small"].append(0.375*a + 0.125*c + 0.5*n + fix_te); res["big"].append(0.375*b + 0.125*c + 0.5*n + fix_te)
        r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"] = h
        for k, (e, n) in res.items():
            r[k] = np.hypot(e - te.te, n - te.tn)
        base = G.read(f"old_parts/all_{h}_{year}.csv.gz")[["SID","ISO_TIME","err"]]
        out.append(r.merge(base, on=["SID","ISO_TIME"])); done += 1
        used = (time.time()-T0)/60
        print(f"{h} h, {year} | {done}/8 | {used:.0f} min used, about {used/done*(8-done):.0f} min left", flush=True)
S = pd.concat(out); S.to_csv(os.path.join(G.HERE, "results_ideas_check_cases.csv.gz"), index=False)
rng = np.random.default_rng(0)
def ci(g, a):
    s = (g[a] - g.err).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
lines = ["Step 85 check, 2019-2022, first reading. base = present recipe; small = correct the wind path; big = same with larger trees."]
for basin in ["ALL","NA","EP","WP","NI","SI","SP"]:
    for h, g in S[(S.BASIN == basin) | (basin == "ALL")].groupby("h"):
        t = f"{basin:4s}{h:3d} h {len(g):5d}  base {g.err.mean():6.1f}"
        for k in ("small","big"):
            lo, hi = ci(g, k); t += f" | {k} {g[k].mean():6.1f} ({lo:+.1f} to {hi:+.1f})"
        lines.append(t)
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_ideas_check.txt"), "w").write(text + "\n")
