"""Step 85: model ideas on the first reading. Train 1980-2015, test 2016-2018. Run: python test_ideas.py"""
import os, glob, time, numpy as np, pandas as pd
import global_data as G
from extras import NeuralNet

T_all = pd.concat([G.T, G.read("global_storms_old.csv.gz")]).drop_duplicates(["SID","ISO_TIME"])
F_old = pd.concat([G.read(os.path.basename(p)) for p in sorted(glob.glob(os.path.join(G.HERE, "global_old_????_????.csv.gz")))])
G.T = T_all; G.x = G.build(pd.concat([F_old[F_old.BASIN != "SA"], G.read("global_follow.csv.gz")]))

def trees(d, c, y, **more):
    kw = dict(max_leaf_nodes=31, learning_rate=0.02, max_iter=1500, min_samples_leaf=60, l2_regularization=1.0, early_stopping=False, random_state=0)
    kw.update(more); return G.Reg(**kw).fit(d[c], y)
def ridge(d, c, y): return G.make_pipeline(G.SimpleImputer(), G.StandardScaler(), G.Ridge(alpha=10)).fit(d[c], y)

def history(d):
    """Earlier movement of the storm (mirrored like e12, n12)."""
    sg = np.where(d.south == 1, -1.0, 1.0)
    p = {n: G.shifted(d, -n, ["LAT","LON"]) for n in (12, 24)}
    e, n = G.move(sg*p[24].LAT.values, p[24].LON.values, sg*p[12].LAT.values, p[12].LON.values)
    return pd.DataFrame({"e_prev": e, "n_prev": n, "e_turn": d.e12.values - e, "n_turn": d.n12.values - n}, index=d.index)

T0, out, done, total = time.time(), [], 0, 12
def tick(what):
    global done
    done += 1; used = (time.time()-T0)/60
    print(f"{done}/{total} {what} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)

for h in (48, 72):
    d, cols, _ = G.rows(h)
    d = pd.concat([d, history(d)], axis=1)
    d["gap_e"], d["gap_n"] = d.e12*h/12 - d.f_east, d.n12*h/12 - d.f_north
    y = d.ISO_TIME.dt.year
    tr, te = d[y <= 2015], d[y.between(2016, 2018)]
    P = {}
    def both(name, make):
        P[name] = [make(t).predict(te[cols_]) for t, cols_ in make.axes]
    def run(name, fit, c, base=None):
        res = []
        for axis, t in (("east","te"), ("north","tn")):
            offset_tr = tr[f"f_{axis}"] if base else 0
            offset_te = te[f"f_{axis}"].values if base else 0
            res.append(fit(tr, c, tr[t] - offset_tr).predict(te[c]) + offset_te)
        P[name] = res
    net = lambda d_, c, y_: NeuralNet().fit(d_[c], y_)
    run("trees", trees, cols); run("ridge", ridge, cols); run("net", net, cols); tick(f"{h} h base")
    for tag, c, base in (("corr", cols, True), ("hist", cols + ["e_prev","n_prev","e_turn","n_turn"], False), ("gap", cols + ["gap_e","gap_n"], False)):
        run(f"trees_{tag}", trees, c, base); run(f"ridge_{tag}", ridge, c, base); run(f"net_{tag}", net, c, base); tick(f"{h} h {tag}")
    run("trees_abs", lambda *a: trees(*a, loss="absolute_error"), cols); tick(f"{h} h absolute-error trees")
    run("trees_big", lambda *a: trees(*a, max_leaf_nodes=63), cols); tick(f"{h} h larger trees")

    def mix(tree="trees", rid="ridge", nn="net", w=(0.375, 0.125, 0.5)):
        e, n = [w[0]*P[tree][k] + w[1]*P[rid][k] + w[2]*P[nn][k] for k in (0, 1)]
        return np.hypot(e - te.te, n - te.tn)
    r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"] = h
    r["base"] = mix()
    r["trees only"] = mix(w=(1,0,0)); r["net only"] = mix(w=(0,0,1))
    r["more net"] = mix(w=(0.225,0.075,0.7)); r["more trees"] = mix(w=(0.525,0.175,0.3))
    for tag, label in (("corr","correct the wind path"), ("hist","longer history"), ("gap","motion minus wind")):
        r[label] = mix(f"trees_{tag}", f"ridge_{tag}", f"net_{tag}")
    r["absolute-error trees"] = mix("trees_abs"); r["larger trees"] = mix("trees_big")
    out.append(r)

S = pd.concat(out); S.to_csv(os.path.join(G.HERE, "results_ideas_cases.csv.gz"), index=False)
rng = np.random.default_rng(0)
def ci(g, a):
    s = (g[a] - g.base).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
lines = ["Step 85: first reading, trained 1980-2015, tested 2016-2018. Track km. Range: idea minus base, 95%."]
for name in [c for c in S.columns if c not in ("SID","ISO_TIME","BASIN","h")]:
    t = name.ljust(24)
    for h, g in S.groupby("h"):
        t += f" | {h} h {g[name].mean():6.1f}"
        if name != "base": lo, hi = ci(g, name); t += f" ({lo:+.1f} to {hi:+.1f})"
    lines.append(t)
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_ideas.txt"), "w").write(text + "\n")
