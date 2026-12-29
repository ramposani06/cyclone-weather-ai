"""Step 87: second reading along the older-storm paths, 2019-2022, each year trained on 2016..Y-1. Run: python test_newpath.py"""
import os, time, numpy as np, pandas as pd
import global_data as G, second_global as S2

B, N = G.read("global_pass2_B.csv.gz"), G.read("global_pass2_all.csv.gz")
def fit_fix(d, cols):
    """Predict the correction to the wind end point, with larger trees."""
    d = d.copy(); d["te"] = d.te - d.f_east_2; d["tn"] = d.tn - d.f_north_2
    y = d[["te","tn"]]
    return [G.Blend([G.Blend([G.Reg(max_leaf_nodes=63, learning_rate=0.02, max_iter=1500, min_samples_leaf=60, **G.kw).fit(d[cols], y[t]),
                  G.make_pipeline(G.SimpleImputer(), G.StandardScaler(), G.Ridge(alpha=10)).fit(d[cols], y[t])], [0.75, 0.25]),
              G.NeuralNet().fit(d[cols], y[t])], [0.5, 0.5]) for t in ("te","tn")]
def err(m, t, cols, fix=False):
    e, n = m[0].predict(t[cols]), m[1].predict(t[cols])
    if fix: e, n = e + t.f_east_2.values, n + t.f_north_2.values
    return np.hypot(e - t.te, n - t.tn)

T0, out, done = time.time(), [], 0
for h in (72, 48, 24, 12):
    b, cb, sb = S2.add(h, B); n, cn, sn = S2.add(h, N)
    k = sb & sn
    b, n = b[k].reset_index(drop=True), n[k].reset_index(drop=True)
    cb, cn = cb + G.BASIN_COLS, cn + G.BASIN_COLS
    for year in (2019, 2020, 2021, 2022):
        yr = b.ISO_TIME.dt.year
        tr, te, trn, ten = b[yr < year], b[yr == year], n[yr < year], n[yr == year]
        r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"] = h
        r["base"] = err(G.fit(tr, cb), te, cb)
        r["path"] = err(G.fit(trn, cn), ten, cn)
        r["fix"] = err(fit_fix(trn, cn), ten, cn, True)
        out.append(r); done += 1
        pd.concat(out).to_csv(os.path.join(G.HERE, "results_newpath_cases.csv.gz"), index=False)
        used = (time.time()-T0)/60
        print(f"{h} h, {year} | {done}/16 | base {r.base.mean():.1f} path {r.path.mean():.1f} fix {r.fix.mean():.1f} | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(out); rng = np.random.default_rng(0)
def ci(g, a):
    s = (g[a] - g.base).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
lines = ["Step 87: second reading, 2019-2022, track km, lower is better. Range: variant minus base, 95%, storms resampled."]
for basin in ["ALL"] + G.BASINS:
    for h, g in S[(S.BASIN == basin) | (basin == "ALL")].groupby("h"):
        t = f"{basin:4s}{h:3d} h {len(g):5d}  base {g.base.mean():6.1f}"
        for k in ("path","fix"):
            lo, hi = ci(g, k); t += f" | {k} {g[k].mean():6.1f} ({lo:+.1f} to {hi:+.1f})"
        lines.append(t)
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_newpath.txt"), "w").write(text + "\n")
