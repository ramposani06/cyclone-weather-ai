"""Step 97: does the ECMWF 50-member ensemble help? 2019-2022, each year trained on 2018..Y-1, all oceans. Run: python test_ens.py"""
import os, glob, time, numpy as np, pandas as pd
import global_data as G, second_global as S2
s2 = open(os.path.join(G.HERE, "test_sides.py")).read()
exec(s2[s2.index("def add_sides"):s2.index("T0, out, done =")])

N, D = G.read("global_pass2_all.csv.gz"), G.read("global_sides.csv.gz")
E = pd.concat([G.read(f"ens_{y}.csv.gz") for y in range(2018, 2023)])
assert not E.duplicated(["SID","ISO_TIME"]).any()

T0, out, done = time.time(), [], 0
for h in (72, 48, 24, 12):
    n, cn, sn = S2.add(h, N)
    m = n[sn].merge(D.drop(columns="BASIN"), on=["SID","ISO_TIME"], how="left", validate="1:1", suffixes=("", "_sd")).reset_index(drop=True)
    m, extra = add_sides(m, h)
    use = [f"en_{k}{l}" for l in range(12, h + 1, 12) for k in ("e", "n", "sde", "sdn")]
    m = m.merge(E[["SID","ISO_TIME"] + use], on=["SID","ISO_TIME"], how="left", validate="1:1")
    base = cn + G.BASIN_COLS + extra
    for year in (2019, 2020, 2021, 2022):
        yr = m.ISO_TIME.dt.year
        tr, te = m[(yr >= 2018) & (yr < year)], m[yr == year]
        r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"] = h
        for k, cols in (("base", base), ("ens", base + use)):
            a = G.fit(tr, cols)
            r[k] = np.hypot(a[0].predict(te[cols]) - te.te, a[1].predict(te[cols]) - te.tn)
        r["alone"] = np.hypot(te[f"en_e{h}"] - te.te, te[f"en_n{h}"] - te.tn)
        r["spread"] = np.hypot(te[f"en_sde{h}"], te[f"en_sdn{h}"])
        out.append(r); done += 1
        used = (time.time()-T0)/60
        print(f"{h} h, {year} | {done}/16 | train {len(tr)} | has ensemble {r.spread.notna().mean():.1%} | base {r.base.mean():.1f} ens {r.ens.mean():.1f} | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(out); S.to_csv(os.path.join(G.HERE, "results_ens_cases.csv.gz"), index=False)
rng = np.random.default_rng(0)
def ci(g):
    s = (g.ens - g.base).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
lines = ["Step 97: ECMWF ensemble wind-following, 2019-2022, track km, lower is better. Range: ens minus base, 95%, storms resampled."]
ok = {}
for basin in ["ALL"] + G.BASINS:
    for h, g in S[(S.BASIN == basin) | (basin == "ALL")].groupby("h"):
        lo, hi = ci(g)
        lines.append(f"{basin:4s}{h:3d} h {len(g):5d}  base {g.base.mean():6.1f} | ens {g.ens.mean():6.1f} ({lo:+.1f} to {hi:+.1f}) | ensemble-mean path alone {g.alone.mean():6.1f}")
        if basin == "ALL": ok[h] = hi < 0
lines.append("PASSED" if ok[48] and ok[72] else "NOT passed")
lines.append("\nSpread and error (all oceans, error of the ens model by spread third, km):")
for h, g in S.dropna(subset=["spread"]).groupby("h"):
    t = g.groupby(pd.qcut(g.spread, 3, labels=["small","middle","large"]), observed=True).ens.mean()
    lines.append(f"  {h:3d} h  small {t['small']:6.1f} | middle {t['middle']:6.1f} | large {t['large']:6.1f} | rank correlation {g.spread.rank().corr(g.ens.rank()):.2f}")
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_ens.txt"), "w").write(text + "\n")
