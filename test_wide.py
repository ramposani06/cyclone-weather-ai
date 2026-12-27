"""Do forecast maps far from the storm help? Rules: CHANGELOG Step 53. Needs wide_maps.csv.gz (get_wide.py).
Run:  python test_wide.py height     then  python test_wide.py jet"""
import os, sys, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import data_v1_8 as D

KIND = sys.argv[1]                      # "height" or "jet"
wide = pd.read_csv(os.path.join(D.HERE, "wide_maps.csv.gz"), parse_dates=["ISO_TIME"])
starts = {"height": ("wz_",), "jet": ("wu_", "wv_")}[KIND]
T0, done, out = time.time(), 0, []
for h in (12, 24, 48, 72):
    x, _, cols = D.rows(h)
    use = [c for c in wide.columns if c.startswith(starts) and int(c.split("_")[-1]) <= h]
    x = x.merge(wide[["SID", "ISO_TIME"] + use], on=["SID", "ISO_TIME"], how="left")
    new = cols + use
    y = x.ISO_TIME.dt.year
    for year in (2019, 2020, 2021, 2022):
        past, t = x[y < year], x[(y == year) & x.has]
        r = t[["SID", "LAT", "e12"]].assign(h=h, year=year)
        for name, c in (("v18", cols), (KIND, new)):
            m = D.fit(past, c)
            r[name] = np.hypot(m[0].predict(t[c]) - t.te, m[1].predict(t[c]) - t.tn)
        out.append(r); done += 1
        used = (time.time() - T0)/60
        print(f"{h} h, {year} done | {done}/16 | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(out)
rng = np.random.default_rng(0)
lines = [f"Step 53: wide {KIND} map. Track km 2019-2022, lower is better. Each year trained on earlier years only.",
         "  group          ahead cases    1.8    new | change, 95% range, storms better/worse"]
for name, q in (("all", S.LAT > -99), ("north of 30N", S.LAT >= 30), ("moving east", S.e12 >= 0)):
    for h, g in S[q].groupby("h"):
        s = g.assign(d=g[KIND] - g.v18).groupby("SID").d.agg(["sum", "count"]); i = rng.integers(0, len(s), (4000, len(s)))
        lo, hi = np.percentile(s["sum"].values[i].sum(1)/s["count"].values[i].sum(1), [2.5, 97.5])
        lines.append(f"  {name:14s} {h:3d} h {len(g):5d} {g.v18.mean():6.1f} {g[KIND].mean():6.1f} | {g[KIND].mean()-g.v18.mean():+6.1f} ({lo:+.1f} to {hi:+.1f}) {(s['sum']<0).sum()}/{(s['sum']>0).sum()}")
text = "\n".join(lines)
open(os.path.join(D.HERE, f"results_wide_{KIND}.txt"), "w").write(text + "\n")
print("\n" + text)
