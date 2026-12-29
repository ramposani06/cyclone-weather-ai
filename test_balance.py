"""Step 86: balance the oceans in training. Run: python test_balance.py"""
import os, time, numpy as np, pandas as pd
src = open("test_ideas.py").read()
exec(src[:src.index("T0, out, done, total")])
T0, out, done = time.time(), [], 0
for h in (48, 72):
    d, cols, _ = G.rows(h)
    y = d.ISO_TIME.dt.year
    tr0, te = d[y <= 2015], d[y.between(2016, 2018)]
    share = tr0.BASIN.map(tr0.BASIN.value_counts(normalize=True))
    r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"] = h
    for name, power in (("ordinary", 0), ("half", 0.5), ("full", 1.0)):
        if power:
            p = (share ** -power).values
            tr = tr0.iloc[np.random.default_rng(0).choice(len(tr0), len(tr0), p=p/p.sum())]
        else:
            tr = tr0
        res = []
        for axis, t in (("east","te"), ("north","tn")):
            target = tr[t] - tr[f"f_{axis}"]
            res.append(0.375*trees(tr, cols, target, max_leaf_nodes=63).predict(te[cols]) + 0.125*ridge(tr, cols, target).predict(te[cols])
                       + 0.5*NeuralNet().fit(tr[cols], target).predict(te[cols]) + te[f"f_{axis}"].values)
        r[name] = np.hypot(res[0] - te.te, res[1] - te.tn); done += 1
        used = (time.time()-T0)/60
        print(f"{h} h {name} | {done}/6 | {used:.0f} min used, about {used/done*(6-done):.0f} min left", flush=True)
    out.append(r)
S = pd.concat(out); S.to_csv(os.path.join(G.HERE, "results_balance_cases.csv.gz"), index=False)
rng = np.random.default_rng(0)
def ci(g, a):
    s = (g[a] - g.ordinary).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
lines = ["Step 86: balancing oceans, first reading, tested 2016-2018. Track km. Range: variant minus ordinary, 95%."]
for basin in ["ALL","NA","EP","WP","NI","SI","SP"]:
    for h, g in S[(S.BASIN == basin) | (basin == "ALL")].groupby("h"):
        t = f"{basin:4s}{h:3d} h {len(g):5d}  ordinary {g.ordinary.mean():6.1f}"
        for k in ("half","full"):
            lo, hi = ci(g, k); t += f" | {k} {g[k].mean():6.1f} ({lo:+.1f} to {hi:+.1f})"
        lines.append(t)
for h, g in S[S.BASIN != "SA"].groupby("h"):
    m = g.groupby("BASIN")[["ordinary","half","full"]].mean().mean()
    lines.append(f"average of the six oceans {h} h: " + ", ".join(f"{k} {v:.1f}" for k, v in m.items()))
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_balance.txt"), "w").write(text + "\n")
