"""Design B with and without the ERA5 inputs. Rules: CHANGELOG Step 61. Needs storm_centers.csv.gz.
Run:  python test_live.py"""
import os, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import data_v1_8 as D

C = pd.read_csv(os.path.join(D.HERE, "storm_centers.csv.gz"), parse_dates=["ISO_TIME"])
REC = ["LAT","LON","e12","n12","e6","n6","USA_WIND","wind_change","sin_day","cos_day","USA_PRES","dpres12","dw18","dw24","speed","accel"]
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
        r = t[["SID"]].assign(h=h, year=year)
        err = lambda e, n: np.hypot(e - t.te, n - t.tn)
        f = found[t.index]
        q = past[found[past.index]].copy()
        q["te"] = q.te - q[f"ct_east{h}"]; q["tn"] = q.tn - q[f"ct_north{h}"]
        noera = [c for c in cols if c in REC or c.startswith(("fc_", "f_")) or c == "run_age_h"]
        for name, old, full in (("B", cols, new), ("live", noera, noera + [c for c in new if c not in cols])):
            base = D.fit(past, old); corr = D.fit(q, full)
            e = np.where(f, t[f"ct_east{h}"] + corr[0].predict(t[full]), base[0].predict(t[old]))
            n = np.where(f, t[f"ct_north{h}"] + corr[1].predict(t[full]), base[1].predict(t[old]))
            r[name] = err(e, n)
        if year == 2019: print(f"{h} h inputs: B {len(new)}, live-style {len(noera) + len(new) - len(cols)}", flush=True)
        out.append(r); done += 1
        used = (time.time() - T0)/60
        print(f"{h} h, {year} done | {done}/16 | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(out)
rng = np.random.default_rng(0)
lines = ["Step 61: design B without ERA5 inputs. Track km, lower is better.",
         "  years      ahead cases      B  live-style | difference, 95% range, storms better/worse | pass limit"]
for name, q in (("2019-2022", S.year > 0), ("2019-2020", S.year <= 2020), ("2021-2022", S.year >= 2021)):
    for h, g in S[q].groupby("h"):
        s = g.assign(d=g.live - g.B).groupby("SID").d.agg(["sum", "count"]); i = rng.integers(0, len(s), (4000, len(s)))
        lo, hi = np.percentile(s["sum"].values[i].sum(1)/s["count"].values[i].sum(1), [2.5, 97.5])
        lines.append(f"  {name}  {h:3d} h {len(g):5d} {g.B.mean():6.1f} {g.live.mean():6.1f} | {g.live.mean()-g.B.mean():+6.1f} ({lo:+.1f} to {hi:+.1f}) {(s['sum']<0).sum()}/{(s['sum']>0).sum()} | {0.05*g.B.mean():.1f}")
text = "\n".join(lines)
open(os.path.join(D.HERE, "results_live.txt"), "w").write(text + "\n")
print("\n" + text)
