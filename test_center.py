"""Does knowing where the forecast maps put the storm help? Rules: CHANGELOG Step 57.
Needs storm_centers.csv.gz (get_center.py). Run:  python test_center.py"""
import os, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import data_v1_8 as D

C = pd.read_csv(os.path.join(D.HERE, "storm_centers.csv.gz"), parse_dates=["ISO_TIME"])
T0, done, out = time.time(), 0, []
for h in (12, 24, 48, 72):
    x, _, cols = D.rows(h)
    use = [c for c in C.columns if c.startswith("ct_") and int(c.split("_")[-1]) <= h]
    x = x.merge(C[["SID", "ISO_TIME"] + use], on=["SID", "ISO_TIME"], how="left")
    new = list(cols)
    for a in range(12, h + 1, 12):              # movement of the found centre since T
        x[f"ct_east{a}"], x[f"ct_north{a}"] = D.D7.move(x.ct_lat_0, x.ct_lon_0, x[f"ct_lat_{a}"], x[f"ct_lon_{a}"])
        x[f"ct_dp{a}"] = x[f"ct_p_{a}"] - x.ct_p_0
        new += [f"ct_east{a}", f"ct_north{a}", f"ct_dp{a}"]
    new.append("ct_p_0")
    y = x.ISO_TIME.dt.year
    found = x[f"ct_east{h}"].notna()
    for year in (2019, 2020, 2021, 2022):
        past, t = x[y < year], x[(y == year) & x.has]
        base = D.fit(past, cols); A = D.fit(past, new)
        p18 = [m.predict(t[cols]) for m in base]
        r = t[["SID"]].assign(h=h, year=year, found=found[t.index].astype(int))
        err = lambda e, n: np.hypot(e - t.te, n - t.tn)
        r["v18"] = err(*p18)
        r["A"] = err(*[m.predict(t[new]) for m in A])
        q = past[found[past.index]].copy()      # learn the correction to the found path
        q["te"] = q.te - q[f"ct_east{h}"]; q["tn"] = q.tn - q[f"ct_north{h}"]
        B = D.fit(q, new)
        f = found[t.index]
        e = np.where(f, t[f"ct_east{h}"] + B[0].predict(t[new]), p18[0])
        n = np.where(f, t[f"ct_north{h}"] + B[1].predict(t[new]), p18[1])
        r["B"] = err(e, n)
        r["path"] = err(t[f"ct_east{h}"], t[f"ct_north{h}"]).where(f)
        out.append(r); done += 1
        used = (time.time() - T0)/60
        print(f"{h} h, {year} done | {done}/16 | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(out)
rng = np.random.default_rng(0)
def diff(g, b):
    s = g.assign(d=g[b] - g.v18).groupby("SID").d.agg(["sum", "count"]); i = rng.integers(0, len(s), (4000, len(s)))
    lo, hi = np.percentile(s["sum"].values[i].sum(1)/s["count"].values[i].sum(1), [2.5, 97.5])
    return f"{g[b].mean() - g.v18.mean():+6.1f} ({lo:+.1f} to {hi:+.1f}) {(s['sum'] < 0).sum()}/{(s['sum'] > 0).sum()}"
pick = S[(S.year <= 2020) & (S.h >= 48)]
best = min("AB", key=lambda k: pick.groupby("h")[k].mean().sum())
lines = ["Step 57: storm centre found in the forecast maps. Track km, lower is better.", f"Chosen on 2019-2020: {best}"]
for name, q in (("2019-2020, used to choose", S.year <= 2020), ("2021-2022, check", S.year >= 2021)):
    lines.append(f"\n{name}\n  ahead cases found    1.8      A      B | found path alone (1.8 on those) | chosen - 1.8, 95% range, storms better/worse")
    for h, g in S[q].groupby("h"):
        lines.append(f"  {h:3d} h {len(g):5d} {g.found.mean()*100:4.0f}% {g.v18.mean():6.1f} {g.A.mean():6.1f} {g.B.mean():6.1f} | "
                     f"{g.path.mean():6.1f} ({g.v18[g.path.notna()].mean():.1f}) | {diff(g, best)}")
text = "\n".join(lines)
open(os.path.join(D.HERE, "results_center.txt"), "w").write(text + "\n")
print("\n" + text)
