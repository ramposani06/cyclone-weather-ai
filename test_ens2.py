"""Step 98: other ways to use the ensemble (rules in CHANGELOG). Safe to run again: finished parts are skipped."""
import os, time, numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import global_data as G, second_global as S2
s2 = open(os.path.join(G.HERE, "test_sides.py")).read()
exec(s2[s2.index("def add_sides"):s2.index("T0, out, done =")])

N, D = G.read("global_pass2_all.csv.gz"), G.read("global_sides.csv.gz")
E = pd.concat([G.read(f"ens_{y}.csv.gz") for y in range(2018, 2023)])
C = G.x.drop_duplicates(["SID","ISO_TIME"])
CASES = os.path.join(G.HERE, "results_ens2_cases.csv.gz")
out = [G.read("results_ens2_cases.csv.gz")] if os.path.exists(CASES) else []
have = {(int(h), int(y)) for h, y in out[0][["h","year"]].drop_duplicates().values} if out else set()
todo = [(h, y) for h in (72, 48) for y in (2019, 2020, 2021, 2022) if (h, y) not in have]

T0, done, table = time.time(), 0, {}
for h, year in todo:
    if h not in table:
        n, cn, sn = S2.add(h, N)
        m = n[sn].merge(D.drop(columns="BASIN"), on=["SID","ISO_TIME"], how="left", validate="1:1", suffixes=("", "_sd")).reset_index(drop=True)
        m, extra = add_sides(m, h)
        leads = range(12, h + 1, 12)
        use = [f"en_{k}{l}" for l in leads for k in ("e","n","sde","sdn")]
        more = [f"en_{k}{l}" for l in leads for k in ("mede","medn","cov")]
        m = m.merge(E[["SID","ISO_TIME"] + use + more], on=["SID","ISO_TIME"], how="left", validate="1:1")
        c = m[["SID","ISO_TIME"]].merge(C, on=["SID","ISO_TIME"], how="left")
        diff = {}
        for l in leads:
            e, nn = G.move(c.LAT.values, c.LON.values, c[f"fc_lat_follow{l}"].values, c[f"fc_lon_follow{l}"].values)
            diff[f"dif_e{l}"], diff[f"dif_n{l}"] = m[f"en_e{l}"].values - e, m[f"en_n{l}"].values - nn
        m = pd.concat([m, pd.DataFrame(diff)], axis=1)
        table = {h: (m, cn + G.BASIN_COLS + extra, use, list(diff), more)}
    m, base, use, dif, more = table[h]
    yr = m.ISO_TIME.dt.year
    tr, te = m[(yr >= 2018) & (yr < year)], m[yr == year]
    r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"], r["year"] = h, year
    def std(cols):
        a = G.fit(tr, cols)
        return a[0].predict(te[cols]), a[1].predict(te[cols])
    def trees(cols):
        return [make_pipeline(SimpleImputer(), ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=2))
                .fit(tr[cols], tr[t]).predict(te[cols]) for t in ("te","tn")]
    def err(p): return np.hypot(p[0] - te.te, p[1] - te.tn)
    b, en = std(base), std(base + use)
    r["base"], r["ens"] = err(b), err(en)
    r["diff"] = err(std(base + use + dif))
    r["all"] = err(std(base + use + dif + more))
    for k, p, cols in (("trees", en, base + use), ("trees_base", b, base)):
        t = trees(cols)
        r[k] = err(((p[0] + t[0])/2, (p[1] + t[1])/2))
    out.append(r); done += 1
    pd.concat(out).to_csv(CASES, index=False)
    used = (time.time()-T0)/60
    print(f"{h} h, {year} | {done}/{len(todo)} | " + " ".join(f"{k} {r[k].mean():.1f}" for k in ("base","ens","diff","all","trees","trees_base")) + f" | {used:.0f} min used, about {used/done*(len(todo)-done):.0f} min left", flush=True)

S = pd.concat(out); rng = np.random.default_rng(0)
def ci(g, a, b):
    s = (g[a] - g[b]).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
lines = ["Step 98: other ways to use the ensemble, 2019-2022, all oceans, track km, lower is better. Ranges: 95%, storms resampled."]
ok = {}
for h, g in S.groupby("h"):
    lines.append(f"{h} h ({len(g)} cases): base {g.base.mean():.1f} | ens {g.ens.mean():.1f}")
    for k in ("diff","all","trees","trees_base"):
        lo, hi = ci(g, k, "ens"); ok.setdefault(k, []).append(hi < 0)
        lines.append(f"   {k:11s} {g[k].mean():6.1f}  minus ens {g[k].mean()-g.ens.mean():+5.1f} ({lo:+.1f} to {hi:+.1f})")
lines.append("Passed: " + (", ".join(k for k, v in ok.items() if all(v)) or "none"))
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_ens2.txt"), "w").write(text + "\n")
