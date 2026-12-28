"""Step 77: second reading with all-ocean data, 2019-2022, each year trained on earlier years. Run: python test_global.py
A = trained on Atlantic only, B = all oceans, C = all oceans + ocean/hemisphere inputs, L = own ocean only (extra check)."""
import os, time, numpy as np, pandas as pd
import global_data as G

P = {n: G.read(f"global_pass2_{n}.csv.gz") for n in "AB"}
def both(h, n):
    """First-reading table plus the second-reading winds (columns ending _2)."""
    d, cols, _ = G.rows(h)
    p = P[n]
    q = d[["SID","ISO_TIME","LAT","LON"]].merge(p, on=["SID","ISO_TIME"], how="left")
    assert len(q) == len(d) and q.fc_steer_u_here0.notna().all()
    w = G.winds(q.drop(columns=["SID","ISO_TIME","BASIN","LAT","LON","south","run_age_h"]), h)
    w = w[[c for c in w.columns if not c.endswith("here0")]].copy()
    w["f_east"], w["f_north"] = G.move(q.LAT, q.LON, q[f"fc_lat_follow{h}"], q[f"fc_lon_follow{h}"])
    w = w.add_suffix("_2")
    return pd.concat([d, w], axis=1), cols + list(w.columns)

T0, out, done, total = time.time(), [], 0, 16
for h in (12, 24, 48, 72):
    a, ca = both(h, "A"); b, cb = both(h, "B")
    for year in (2019, 2020, 2021, 2022):
        ya, yb = a.ISO_TIME.dt.year, b.ISO_TIME.dt.year
        ta, tb = a[ya == year], b[yb == year]
        r = tb[["SID","ISO_TIME","BASIN"]].copy(); r["h"], r["year"] = h, year
        def err(m, t, c): return np.hypot(m[0].predict(t[c]) - t.te, m[1].predict(t[c]) - t.tn)
        r["A"] = err(G.fit(a[(ya < year) & (a.BASIN == "NA")], ca), ta, ca)
        r["B"] = err(G.fit(b[yb < year], cb), tb, cb)
        cc = cb + G.BASIN_COLS
        r["C"] = err(G.fit(b[yb < year], cc), tb, cc)
        r["L"] = np.nan
        for basin in G.BASINS:
            k = tb.BASIN == basin
            r.loc[k, "L"] = err(G.fit(b[(yb < year) & (b.BASIN == basin)], cb), tb[k], cb)
        out.append(r); done += 1
        used = (time.time()-T0)/60
        print(f"{h} h, {year} | {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)

S = pd.concat(out)
S.to_csv(os.path.join(G.HERE, "results_global_cases.csv.gz"), index=False)
rng = np.random.default_rng(0)
def ci(g, new, base):
    s = (g[new] - g[base]).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (5000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
def fmt(g, new, base):
    lo, hi = ci(g, new, base); return f"({lo:+.1f} to {hi:+.1f})"
lines = ["Step 77: track km 2019-2022, lower is better. Range: first minus second, 95%, storms resampled.",
         "A Atlantic only, B all oceans, C all oceans + ocean inputs, L own ocean only."]
for basin in G.BASINS:
    lines.append(f"\n{basin}\n  ahead cases storms      A      B      C      L   B-A             C-A             B-L")
    for h, g in S[S.BASIN == basin].groupby("h"):
        lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d}" + "".join(f" {g[n].mean():6.1f}" for n in "ABCL")
                     + f"   {fmt(g,'B','A'):15s} {fmt(g,'C','A'):15s} {fmt(g,'B','L')}")
old = os.path.join(G.HERE, "results_pass2_cases.csv")
if os.path.exists(old):
    v = G.read("results_pass2_cases.csv") if False else pd.read_csv(old, parse_dates=["ISO_TIME"])
    m = S[S.BASIN == "NA"].merge(v[["h","SID","ISO_TIME","add"]].rename(columns={"add": "v20"}), on=["h","SID","ISO_TIME"])
    lines.append("\nAtlantic, same cases, against Version 2.0 (1980+ with ERA5)\n  ahead cases    2.0      A      B      C   B-2.0")
    for h, g in m.groupby("h"):
        lines.append(f"  {h:3d} h {len(g):5d}" + "".join(f" {g[n].mean():6.1f}" for n in ("v20","A","B","C")) + f"   {fmt(g,'B','v20')}")
text = "\n".join(lines)
open(os.path.join(G.HERE, "results_global.txt"), "w").write(text + "\n")
print("\n" + text)
