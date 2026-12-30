"""Step 92: do side winds help? 2019-2022, each year trained on 2016..Y-1, all oceans. Run: python test_sides.py"""
import os, time, numpy as np, pandas as pd
import global_data as G, second_global as S2

N, D = G.read("global_pass2_all.csv.gz"), G.read("global_sides.csv.gz")
assert len(N) == len(D) and not D.duplicated(["SID","ISO_TIME"]).any()

def add_sides(n, h):
    tags = ["here0"] + [f"follow{l}" for l in (12, 24, 36, 48, 60, 72) if l <= h]
    cols = {}
    for tag in tags:
        for v in ("su", "sv", "u200", "v200", "z500"):
            s = {k: n[f"sd_{k}_{v}_{tag}"] for k in ("north", "south", "east", "west")}
            cols[f"sd_ns_{v}_{tag}"] = s["north"] - s["south"]
            cols[f"sd_ew_{v}_{tag}"] = s["east"] - s["west"]
    raw = [f"sd_{k}_{v}_{tag}" for tag in tags for v in ("su", "sv", "u200", "v200", "z500") for k in ("north", "south", "east", "west")]
    return pd.concat([n, pd.DataFrame(cols)], axis=1), raw + list(cols)

T0, out, done = time.time(), [], 0
for h in (72, 48, 24, 12):
    n, cn, sn = S2.add(h, N)
    m = n[sn].merge(D.drop(columns="BASIN"), on=["SID","ISO_TIME"], how="left", validate="1:1", suffixes=("", "_sd")).reset_index(drop=True)
    assert m.sd_north_su_here0.notna().mean() > 0.95
    m, extra = add_sides(m, h)
    cn = cn + G.BASIN_COLS
    for year in (2019, 2020, 2021, 2022):
        yr = m.ISO_TIME.dt.year
        tr, te = m[yr < year], m[yr == year]
        r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"] = h
        for k, cols in (("base", cn), ("sides", cn + extra)):
            a = G.fit(tr, cols)
            r[k] = np.hypot(a[0].predict(te[cols]) - te.te, a[1].predict(te[cols]) - te.tn)
        out.append(r); done += 1
        pd.concat(out).to_csv(os.path.join(G.HERE, "results_sides_cases.csv.gz"), index=False)
        used = (time.time()-T0)/60
        print(f"{h} h, {year} | {done}/16 | base {r.base.mean():.1f} sides {r.sides.mean():.1f} | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(out); rng = np.random.default_rng(0)
def ci(g):
    s = (g.sides - g.base).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
lines = ["Step 92: side winds, 2019-2022, track km, lower is better. Range: sides minus base, 95%, storms resampled."]
ok = {}
for basin in ["ALL"] + G.BASINS:
    for h, g in S[(S.BASIN == basin) | (basin == "ALL")].groupby("h"):
        lo, hi = ci(g)
        lines.append(f"{basin:4s}{h:3d} h {len(g):5d}  base {g.base.mean():6.1f} | sides {g.sides.mean():6.1f} ({lo:+.1f} to {hi:+.1f})")
        if basin == "ALL": ok[h] = hi < 0
lines.append("PASSED" if ok[48] and ok[72] else "NOT passed")
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_sides.txt"), "w").write(text + "\n")
