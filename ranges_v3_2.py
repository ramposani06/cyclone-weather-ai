"""Step 99: forecast ranges for Version 3.2 (rules in CHANGELOG). Run: python ranges_v3_2.py"""
import os, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import global_data as G, second_global as S2
from make_path_other import load
H = (12, 24, 48, 72)
def feats(p, errors):
    """Things known at forecast time, joined to the saved errors."""
    out = []
    for h in H:
        n, _, seen = S2.add(h, p)
        t = n[seen]
        f = t[["SID","ISO_TIME","LAT","LON","USA_WIND","wind_change12","e12","n12","south","run_age_h"]].copy()
        f["h"] = h
        f["move"] = np.hypot(t.f_east_2, t.f_north_2)
        f["gap"] = np.hypot(t.f_east_2 - t.f_east, t.f_north_2 - t.f_north)
        out.append(f)
    return errors.merge(pd.concat(out), on=["SID","ISO_TIME","h"], how="inner", validate="1:1")

old = G.read("results_sidesold_cases.csv.gz")
cal = feats(G.read("global_pass2_all.csv.gz"), old[["SID","ISO_TIME","BASIN","h","year","sides"]])
new = G.read("results_sides_2024_cases.csv.gz")[["SID","ISO_TIME","BASIN","h","sides"]]
import data_global_2024
a = feats(G.read("next_pass2.csv.gz"), new[new.BASIN == "NA"])
load()
b = feats(G.read("other_pass2_next.csv.gz"), new[new.BASIN != "NA"])
test = pd.concat([a, b]).reset_index(drop=True)
assert len(cal) == len(old) and len(test) == len(new), (len(cal), len(old), len(test), len(new))

for d in (cal, test):
    d["ocean"] = d.BASIN.map({k: i for i, k in enumerate(G.BASINS)})
X = ["h","ocean","LAT","LON","USA_WIND","wind_change12","e12","n12","south","run_age_h","move","gap"]
def size_model(d):
    return HistGradientBoostingRegressor(max_leaf_nodes=15, learning_rate=0.02, max_iter=400, min_samples_leaf=200, random_state=0, early_stopping=False).fit(d[X], np.log(d.sides + 10))
cal["size"] = np.nan
for y in sorted(cal.year.unique()):          # each year sized by a model that did not see it
    cal.loc[cal.year == y, "size"] = np.exp(size_model(cal[cal.year != y]).predict(cal.loc[cal.year == y, X]))
test["size"] = np.exp(size_model(cal).predict(test[X]))

def quant(v, p):
    v = np.sort(v); return v[min(int(np.ceil((len(v) + 1)*p)), len(v)) - 1]
rng = np.random.default_rng(0)
def boot(s, v, mean=True):
    g = pd.DataFrame({"s": s, "v": v}).groupby("s").v.agg(["sum","count"]).values
    i = rng.integers(0, len(g), (4000, len(g)))
    return np.percentile(g[i,0].sum(1)/g[i,1].sum(1), [2.5, 97.5])
def loss(e, r, p): return np.where(e > r, p*(e - r), (1 - p)*(r - e))
lines = ["Step 99: Version 3.2 forecast ranges. Circle radius (km) set from 2019-2022, share of 2024-2025 cases inside."]
ok = {"fixed": True, "sized": True}; better = []; table = {}
for h in H:
    c, t = cal[cal.h == h], test[test.h == h]
    lines.append(f"\n{h} h ({len(t)} cases)")
    for p in (0.5, 0.8, 0.9):
        rf = np.full(len(t), quant(c.sides.values, p))
        rs = quant((c.sides/c["size"]).values, p)*t["size"].values
        table[f"{h}_{int(p*100)}"] = float(rf[0])
        for k, r in (("fixed", rf), ("sized", rs)):
            inside = float((t.sides.values <= r).mean())
            lo, hi = boot(t.SID.values, (t.sides.values <= r).astype(float))
            ok[k] &= abs(inside - p) <= 0.05
            lines.append(f"   {p:.0%} {k}: radius {r.mean():5.0f} km (average) | inside {inside:.0%} ({lo:.0%} to {hi:.0%})")
        if p == 0.8:
            d = loss(t.sides.values, rs, p) - loss(t.sides.values, rf, p)
            lo, hi = boot(t.SID.values, d)
            lines.append(f"   80% loss, sized minus fixed: {d.mean():+.2f} ({lo:+.2f} to {hi:+.2f})")
            if h >= 48: better.append(hi < 0)
lines.append(f"\nReliable: fixed {'yes' if ok['fixed'] else 'NO'}, sized {'yes' if ok['sized'] else 'NO'}")
lines.append("Use: " + ("sized" if ok["sized"] and all(better) else "fixed" if ok["fixed"] else "neither"))
text = "\n".join(lines); print(text)
open(os.path.join(G.HERE, "results_ranges_v3_2.txt"), "w").write(text + "\n")
print("\nSized 80% radius, easiest to hardest tenth of cases (km):")
for h in H:
    c, t = cal[cal.h == h], test[test.h == h]
    r = quant((c.sides/c["size"]).values, 0.8)*t["size"]
    print(f"  {h} h: {r.quantile(0.1):.0f} to {r.quantile(0.9):.0f}")
