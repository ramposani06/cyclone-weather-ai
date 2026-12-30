"""Step 94: other model mixes with side winds, 2019-2022, 48 and 72 h. Run: python test_mixes.py"""
import os, time, numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
import global_data as G, second_global as S2

exec(open("test_sides.py").read().split("T0, out, done")[0])       # same side-wind inputs as Step 92
T0, out, done = time.time(), [], 0
for h in (72, 48):
    n, cn, sn = S2.add(h, N)
    m = n[sn].merge(D.drop(columns="BASIN"), on=["SID","ISO_TIME"], how="left", validate="1:1", suffixes=("", "_sd")).reset_index(drop=True)
    m, extra = add_sides(m, h)
    cols = cn + G.BASIN_COLS + extra
    for year in (2019, 2020, 2021, 2022):
        yr = m.ISO_TIME.dt.year
        tr, te = m[yr < year], m[yr == year]
        p = {k: [] for k in ("base", "fix", "extra", "bignet", "half")}
        for t, f in (("te", "f_east_2"), ("tn", "f_north_2")):
            X, y, Xt = tr[cols], tr[t], te[cols]
            trees = G.Reg(max_leaf_nodes=31, learning_rate=0.02, max_iter=1500, min_samples_leaf=60, **G.kw).fit(X, y).predict(Xt)
            ridge = G.make_pipeline(G.SimpleImputer(), G.StandardScaler(), G.Ridge(alpha=10)).fit(X, y).predict(Xt)
            nn = G.NeuralNet().fit(X, y).predict(Xt)
            base = 0.375*trees + 0.125*ridge + 0.5*nn
            c = tr[t] - tr[f]
            fix = (0.375*G.Reg(max_leaf_nodes=63, learning_rate=0.02, max_iter=1500, min_samples_leaf=60, **G.kw).fit(X, c).predict(Xt)
                   + 0.125*G.make_pipeline(G.SimpleImputer(), G.StandardScaler(), G.Ridge(alpha=10)).fit(X, c).predict(Xt)
                   + 0.5*G.NeuralNet().fit(X, c).predict(Xt) + te[f].values)
            et = G.make_pipeline(G.SimpleImputer(), ExtraTreesRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.3, n_jobs=-1, random_state=0)).fit(X, y).predict(Xt)
            mean, std = y.mean(), y.std()
            big = mean + std*np.mean([G.make_pipeline(G.SimpleImputer(), G.StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1.0,
                    batch_size=256, early_stopping=True, max_iter=300, random_state=s)).fit(X, (y-mean)/std).predict(Xt) for s in range(3)], axis=0)
            for k, v in (("base", base), ("fix", fix), ("extra", 0.75*base + 0.25*et),
                         ("bignet", 0.375*trees + 0.125*ridge + 0.5*big), ("half", (base + fix)/2)):
                p[k].append(v)
        r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"] = h
        for k, (e, nn_) in p.items():
            r[k] = np.hypot(e - te.te.values, nn_ - te.tn.values)
        out.append(r); done += 1
        pd.concat(out).to_csv(os.path.join(G.HERE, "results_mixes_cases.csv.gz"), index=False)
        used = (time.time()-T0)/60
        print(f"{h} h, {year} | {done}/8 | " + " ".join(f"{k} {r[k].mean():.1f}" for k in p) + f" | {used:.0f} min used, about {used/done*(8-done):.0f} min left", flush=True)

S = pd.concat(out); rng = np.random.default_rng(0)
lines = ["Step 94: model mixes with side winds, 2019-2022, track km, lower is better. Range: variant minus base, 95%, storms resampled."]
good = {}
for h, g in S.groupby("h"):
    lines.append(f"{h} h ({len(g)} cases): base {g.base.mean():.1f}")
    for k in ("fix", "extra", "bignet", "half"):
        s = (g[k] - g.base).groupby(g.SID).agg(["sum","count"]).values
        i = rng.integers(0, len(s), (4000, len(s)))
        lo, hi = np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
        lines.append(f"   {k:6s} {g[k].mean():6.1f} ({lo:+.1f} to {hi:+.1f})")
        good[k] = good.get(k, True) and hi < 0
lines.append("Passed: " + (", ".join(k for k in good if good[k]) or "none"))
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_mixes.txt"), "w").write(text + "\n")
