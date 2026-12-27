"""Does a deeper steering path help? Rules: CHANGELOG Step 50. Needs deep_follow.csv.gz (get_deep.py).
Run:  python test_deep.py"""
import os, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import data_v1_8 as D

deep = pd.read_csv(os.path.join(D.HERE, "deep_follow.csv.gz"), parse_dates=["ISO_TIME"])
T0, done, out = time.time(), 0, []
for h in (12, 24, 48, 72):
    x, _, cols = D.rows(h)
    use = [c for c in deep.columns if c.startswith("dp_") and int(c.split("follow")[-1] if "follow" in c else 0) <= h
           and not c.startswith(("dp_lat", "dp_lon"))]
    end = [f"dp_lat_follow{h}", f"dp_lon_follow{h}"]
    x = x.merge(deep[["SID", "ISO_TIME"] + use + end], on=["SID", "ISO_TIME"], how="left")
    x["dp_east"], x["dp_north"] = D.D7.move(x.LAT, x.LON, x[end[0]], x[end[1]])
    new = cols + use + ["dp_east", "dp_north"]
    y = x.ISO_TIME.dt.year
    for year in (2019, 2020, 2021, 2022):
        past, t = x[y < year], x[(y == year) & x.has]
        r = t[["SID", "LAT", "e12"]].assign(h=h, year=year)
        for name, c in (("v18", cols), ("deep", new)):
            m = D.fit(past, c)
            r[name] = np.hypot(m[0].predict(t[c]) - t.te, m[1].predict(t[c]) - t.tn)
        out.append(r); done += 1
        used = (time.time() - T0)/60
        print(f"{h} h, {year} done | {done}/16 | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(out)
rng = np.random.default_rng(0)
lines = ["Step 50: deeper steering path. Track km 2019-2022, lower is better. Each year trained on earlier years only.",
         "  group          ahead cases    1.8   deep | change, 95% range, storms better/worse"]
for name, q in (("all", S.LAT > -99), ("north of 30N", S.LAT >= 30), ("moving east", S.e12 >= 0)):
    for h, g in S[q].groupby("h"):
        s = g.assign(d=g.deep - g.v18).groupby("SID").d.agg(["sum", "count"]); i = rng.integers(0, len(s), (4000, len(s)))
        lo, hi = np.percentile(s["sum"].values[i].sum(1)/s["count"].values[i].sum(1), [2.5, 97.5])
        lines.append(f"  {name:14s} {h:3d} h {len(g):5d} {g.v18.mean():6.1f} {g.deep.mean():6.1f} | {g.deep.mean()-g.v18.mean():+6.1f} ({lo:+.1f} to {hi:+.1f}) {(s['sum']<0).sum()}/{(s['sum']>0).sum()}")
text = "\n".join(lines)
open(os.path.join(D.HERE, "results_deep.txt"), "w").write(text + "\n")
print("\n" + text)
