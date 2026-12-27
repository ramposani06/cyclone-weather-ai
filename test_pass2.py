"""Step 68: forecast winds read a second time along 1.8's own path. Rules are in CHANGELOG. Run: python test_pass2.py
Each test year 2019-2022 is trained on earlier years only. 1.8 is not changed."""
import os, time, numpy as np, pandas as pd
import data_v1_8 as D
D7 = D.D7
p2 = pd.read_csv(os.path.join(D.HERE, "forecast_pass2.csv.gz"), parse_dates=["ISO_TIME"])

def rows2(h):
    """Same as data_v1_8.rows, with the winds from the second reading (columns end in _2)."""
    x, cols17 = D7.rows(h)
    cols = [c for c in p2.columns if c.startswith("fc_") and D.lead(c) <= h
            and not c.endswith("here0") and not c.startswith(("fc_lat", "fc_lon"))]
    end = [f"fc_lat_follow{h}", f"fc_lon_follow{h}"]
    here = [c for c in p2.columns if c.endswith("here0")]
    y = x[["SID","ISO_TIME","LAT","LON"]].merge(p2[["SID","ISO_TIME"] + here + cols + end], on=["SID","ISO_TIME"], how="left")
    new = {}
    for k in ("steer_u","steer_v","u500","v500","u700","v700","u850","v850"):
        path = [f"fc_{k}_here0"] + [f"fc_{k}_follow{a}" for a in (12,24,36,48,60,72) if a <= h]
        new[f"f_km_{k}"] = y[path].mean(axis=1)*3.6*h
    new["f_east"], new["f_north"] = D7.move(y.LAT, y.LON, y[end[0]], y[end[1]])
    z = pd.concat([y[cols], pd.DataFrame(new, index=y.index)], axis=1).add_suffix("_2")
    return z

T0, out, done = time.time(), [], 0
for h in (12, 24, 48, 72):
    x, cols17, cols = D.rows(h)
    z = rows2(h)
    assert len(z) == len(x)
    x = pd.concat([x.reset_index(drop=True), z], axis=1)
    kept = [c for c in cols17 if "_path" not in c and not c.startswith("km_")]
    variants = {"v18": cols, "replace": kept + list(z.columns), "add": cols + list(z.columns)}
    y = x.ISO_TIME.dt.year
    for year in (2019, 2020, 2021, 2022):
        past, test = x[y < year], x[(y == year) & x.has]
        r = pd.DataFrame({"h": h, "year": year, "SID": test.SID, "ISO_TIME": test.ISO_TIME})
        for name, c in variants.items():
            m = D.fit(past, c)
            r[name] = np.hypot(m[0].predict(test[c]) - test.te, m[1].predict(test[c]) - test.tn)
        out.append(r); done += 1
        used = (time.time()-T0)/60
        print(f"{h} h, {year} | {done}/16 | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(out)
S.to_csv(os.path.join(D.HERE, "results_pass2_cases.csv"), index=False)
rng = np.random.default_rng(0)
def ci(g, a):
    s = (g[a] - g.v18).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (5000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
lines = ["Step 68: winds read along 1.8's own path. Track km, lower is better. Range: new minus 1.8, 95%, storms resampled."]
for title, years in (("2019-2020, to choose", (2019, 2020)), ("2021-2022, check", (2021, 2022))):
    lines.append(f"\n{title}\n  ahead cases storms    1.8  replace (range)          add (range)")
    for h, g in S[S.year.isin(years)].groupby("h"):
        t = "".join(f"  {g[a].mean():6.1f} ({ci(g,a)[0]:+.1f} to {ci(g,a)[1]:+.1f})" for a in ("replace","add"))
        lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.v18.mean():6.1f}{t}")
text = "\n".join(lines)
open(os.path.join(D.HERE, "results_pass2.txt"), "w").write(text + "\n")
print("\n" + text)
