"""Step 70: frozen second-reading model on 2024-2025. Rules are in CHANGELOG. Run: python test_pass2_2024.py"""
import os, joblib, numpy as np, pandas as pd
_read = pd.read_csv
NEW = {"forecast_features.csv.gz": "new_straight.csv.gz", "forecast_follow.csv.gz": "new_follow.csv.gz"}
def _with_new(path, *a, **k):
    d, name = _read(path, *a, **k), os.path.basename(str(path))
    if name in NEW:
        d = pd.concat([d, _read(os.path.join(os.path.dirname(str(path)), NEW[name]), *a, **k)[d.columns]], ignore_index=True)
    return d
pd.read_csv = _with_new
import pass2_data as P
D = P.D
here = lambda f: os.path.join(D.HERE, f)
M8 = joblib.load(here("cyclone_track_v1_8.joblib"))["ahead"]
M2 = joblib.load(here("frozen_pass2.joblib"))["ahead"]
src = open(here("test_v1_9.py")).read()
ns = {"D": D, "np": np, "pd": pd, "os": os, "here": here}
exec(src[src.index("names = pd.read_csv"):src.index("out = []\nfor h")], ns)
km, nhc, tropical = ns["km"], ns["nhc"], ns["tropical"]
assert nhc is not None, "nhc_forecasts.csv.gz is needed"
L = _read(here("results_2025_live_cases.csv"), parse_dates=["ISO_TIME"])
out = []
for h in (12, 24, 48, 72):
    x, _, _ = P.rows(h)
    t = x[x.ISO_TIME.dt.year.isin([2024, 2025]) & x.has & x.has2]
    r = t[["SID","ISO_TIME"]].copy(); r["h"] = h
    for name, M in (("v18", M8), ("second", M2)):
        e, n = [m.predict(t[M[h]["cols"]]) for m in M[h]["track"]]
        r[name] = np.hypot(e - t.te, n - t.tn)
        if name == "second":
            la = t.LAT + n/111.2; lo = t.LON + e/(111.2*np.cos(np.radians((t.LAT + la)/2)))
    z = r[["SID","ISO_TIME"]].assign(a=la.values, b=lo.values).merge(nhc[nhc.tau==h][["SID","ISO_TIME","lat","lon"]], on=["SID","ISO_TIME"], how="left")
    d = km(t.lat_h.values, t.lon_h.values, z.lat.values, z.lon.values)
    now = r[["SID","ISO_TIME"]].merge(tropical.assign(q=1), how="left").q.notna().values
    after = r[["SID"]].assign(ISO_TIME=r.ISO_TIME + pd.Timedelta(hours=h)).merge(tropical.assign(q=1), how="left").q.notna().values
    r["nhc"] = np.where(now & after, d, np.nan)
    out.append(r)
S = pd.concat(out)
S.to_csv(here("results_pass2_2024_cases.csv"), index=False)
rng = np.random.default_rng(0)
def ci(g, a, b):
    s = (g[a] - g[b]).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (5000, len(s)))
    lo, hi = np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
    return f"{(g[a]-g[b]).mean():+7.1f} ({lo:+.1f} to {hi:+.1f})"
lines = ["Step 70: frozen second-reading model, 2024-2025. Track km, lower is better. 95% ranges, storms resampled.",
         "\nAll cases\n  ahead cases storms    1.8  second | second - 1.8"]
for h, g in S.groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.v18.mean():6.1f} {g.second.mean():6.1f} | {ci(g,'second','v18')}")
lines.append("\nSame cases as NHC\n  ahead cases storms    NHC    1.8  second | second - NHC")
for h, g in S.dropna(subset=["nhc"]).groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.nhc.mean():6.1f} {g.v18.mean():6.1f} {g.second.mean():6.1f} | {ci(g,'second','nhc')}")
K = S.dropna(subset=["nhc"]).merge(L[["SID","ISO_TIME","h","path","model"]], on=["SID","ISO_TIME","h"]).dropna(subset=["path","model"])
lines.append("\nSame cases for every method (ECMWF path alone and the correction method start from real-time positions)\n  ahead cases    NHC  ECMWF alone  correction method    1.8  second | second - ECMWF alone")
for h, g in K.groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.nhc.mean():6.1f} {g.path.mean():12.1f} {g.model.mean():18.1f} {g.v18.mean():6.1f} {g.second.mean():7.1f} | {ci(g,'second','path')}")
text = "\n".join(lines)
open(here("results_pass2_2024.txt"), "w").write(text + "\n")
print(text)
