"""Step 96: side winds on top of the found ECMWF path (Atlantic). Rules are in CHANGELOG. Run: python test_center_sides.py"""
import os, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import data_v1_8 as D

src = open(os.path.join(D.HERE, "test_sides.py")).read()
exec(src[src.index("def add_sides"):src.index("T0, out, done =")])
READ = dict(keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])     # "NA" is the Atlantic
C = pd.read_csv(os.path.join(D.HERE, "storm_centers.csv.gz"), **READ)
S = pd.read_csv(os.path.join(D.HERE, "global_sides.csv.gz"), **READ)
S = S[S.BASIN == "NA"].drop(columns="BASIN")
T0, done, out = time.time(), 0, []
for h in (72, 48, 24, 12):
    x, _, cols = D.rows(h)
    use = [c for c in C.columns if c.startswith("ct_") and int(c.split("_")[-1]) <= h]
    x = x.merge(C[["SID","ISO_TIME"] + use], on=["SID","ISO_TIME"], how="left", validate="m:1")
    x = x.merge(S, on=["SID","ISO_TIME"], how="left", validate="m:1", suffixes=("", "_sd"))
    new = list(cols)
    for a in range(12, h + 1, 12):              # movement of the found centre since T
        x[f"ct_east{a}"], x[f"ct_north{a}"] = D.D7.move(x.ct_lat_0, x.ct_lon_0, x[f"ct_lat_{a}"], x[f"ct_lon_{a}"])
        x[f"ct_dp{a}"] = x[f"ct_p_{a}"] - x.ct_p_0
        new += [f"ct_east{a}", f"ct_north{a}", f"ct_dp{a}"]
    new.append("ct_p_0")
    x, extra = add_sides(x, h)
    y = x.ISO_TIME.dt.year
    found = x[f"ct_east{h}"].notna()
    for year in (2019, 2020, 2021, 2022):
        past, t = x[y < year], x[(y == year) & x.has]
        f = found[t.index]
        assert t[f].sd_north_su_here0.notna().mean() > 0.9, "side winds missing"
        q = past[found[past.index]].copy()
        q["te"] = q.te - q[f"ct_east{h}"]; q["tn"] = q.tn - q[f"ct_north{h}"]
        p18 = [m.predict(t[cols]) for m in D.fit(past, cols)]
        r = t[["SID"]].assign(h=h, year=year, found=f.astype(int))
        for k, c in (("base", new), ("sides", new + extra)):
            B = D.fit(q, c)
            e = np.where(f, t[f"ct_east{h}"] + B[0].predict(t[c]), p18[0])
            n = np.where(f, t[f"ct_north{h}"] + B[1].predict(t[c]), p18[1])
            r[k] = np.hypot(e - t.te, n - t.tn)
        r["path"] = np.hypot(t[f"ct_east{h}"] - t.te, t[f"ct_north{h}"] - t.tn).where(f)
        out.append(r); done += 1
        used = (time.time() - T0)/60
        print(f"{h} h, {year} | {done}/16 | base {r.base.mean():.1f} sides {r.sides.mean():.1f} | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)
        pd.concat(out).to_csv(os.path.join(D.HERE, "results_center_sides_cases.csv.gz"), index=False)

R = pd.concat(out); rng = np.random.default_rng(0)
def ci(g, a, b):
    g = g.dropna(subset=[a, b])
    s = (g[a] - g[b]).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (5000, len(s)))
    lo, hi = np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
    return f"{(g[a]-g[b]).mean():+6.1f} ({lo:+.1f} to {hi:+.1f})", hi
lines = ["Step 96: side winds on top of the found ECMWF path. Atlantic 2019-2022, track km, lower is better. 95% ranges, storms resampled.",
         "", "  ahead cases storms   base  sides | sides - base           | found cases: path alone, sides | sides - path"]
passed = []
for h, g in R.groupby("h"):
    text, hi = ci(g, "sides", "base"); fg = g.dropna(subset=["path"])
    if h >= 48: passed.append(hi < 0)
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.base.mean():6.1f} {g.sides.mean():6.1f} | {text:22s} | {fg.path.mean():6.1f} {fg.sides.mean():6.1f} | {ci(g,'sides','path')[0]}")
lines.append(f"\nRule (48 and 72 h): {'PASSED' if all(passed) else 'NOT passed'}")
text = "\n".join(lines)
open(os.path.join(D.HERE, "results_center_sides.txt"), "w").write(text + "\n")
print("\n" + text)
