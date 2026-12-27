"""GFS experiment (rules: CHANGELOG Step 46): frozen Version 1.8 run with ECMWF winds and with GFS winds
on 2024-2025 storms, then the two positions averaged. Nothing is retrained.
First run train_v1_8.py, then:  python test_gfs.py    (NHC is shown too if get_nhc.py was run)"""
import os, joblib, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")

SOURCE = {"model": "new"}      # which 2024-2025 forecast files to add: "new" (ECMWF) or "gfs"
_read = pd.read_csv
def _with_extra(path, *a, **k):
    d = _read(path, *a, **k)
    ends = {"forecast_features.csv.gz": "_straight.csv.gz", "forecast_follow.csv.gz": "_follow.csv.gz"}
    name = os.path.basename(str(path))
    if name in ends:
        extra = _read(os.path.join(os.path.dirname(str(path)), SOURCE["model"] + ends[name]), *a, **k)
        d = pd.concat([d, extra[d.columns]], ignore_index=True)
    return d
pd.read_csv = _with_extra

import data_v1_8 as D
here = lambda f: os.path.join(D.HERE, f)
M8 = joblib.load(here("cyclone_track_v1_8.joblib"))["ahead"]
src = open(here("test_v1_9.py")).read()
ns = {"D": D, "np": np, "pd": pd, "os": os, "here": here}
exec(src[src.index("names = pd.read_csv"):src.index("out = []\nfor h")], ns)
km, nhc, tropical = ns["km"], ns["nhc"], ns["tropical"]

def run(model):
    SOURCE["model"] = model
    D.fw = pd.read_csv(here("forecast_follow.csv.gz"), parse_dates=["ISO_TIME"])
    out = []
    for h in (12, 24, 48, 72):
        x, _, _ = D.rows(h)
        t = x[x.ISO_TIME.dt.year.isin([2024, 2025]) & x.has]
        r = t[["SID", "ISO_TIME", "LAT", "LON", "te", "tn", "lat_h", "lon_h", "e12", "n12"]].copy()
        r["h"] = h
        r["e"], r["n"] = [m.predict(t[M8[h]["cols"]]) for m in M8[h]["track"]]
        out.append(r)
        print(f"{model} winds: {h} h done", flush=True)
    return pd.concat(out)

E, G = run("new"), run("gfs")
S = E.merge(G[["SID", "ISO_TIME", "h", "e", "n"]], on=["SID", "ISO_TIME", "h"], suffixes=("", "_g"))
S["ecmwf"] = np.hypot(S.e - S.te, S.n - S.tn)
S["gfs"] = np.hypot(S.e_g - S.te, S.n_g - S.tn)
S["both"] = np.hypot((S.e + S.e_g)/2 - S.te, (S.n + S.n_g)/2 - S.tn)
S["apart"] = np.hypot(S.e - S.e_g, S.n - S.n_g)

# same cases as NHC
S["nhc"] = np.nan
if nhc is not None:
    la = S.LAT + (S.n + S.n_g)/2/111.2
    lo = S.LON + (S.e + S.e_g)/2/(111.2*np.cos(np.radians((S.LAT + la)/2)))
    z = S[["SID", "ISO_TIME", "h"]].merge(nhc.rename(columns={"tau": "h"}), on=["SID", "ISO_TIME", "h"], how="left")
    then = S[["SID", "ISO_TIME"]].merge(tropical.assign(q=1), how="left").q.notna().values
    after = S[["SID"]].assign(ISO_TIME=S.ISO_TIME + pd.to_timedelta(S.h, unit="h")).merge(tropical.assign(q=1), how="left").q.notna().values
    S["nhc"] = np.where(then & after, km(S.lat_h.values, S.lon_h.values, z.lat.values, z.lon.values), np.nan)

rng = np.random.default_rng(0)
def diff(g, a, b):
    s = g.assign(d=g[b] - g[a]).groupby("SID").d.agg(["sum", "count"]); i = rng.integers(0, len(s), (4000, len(s)))
    lo, hi = np.percentile(s["sum"].values[i].sum(1)/s["count"].values[i].sum(1), [2.5, 97.5])
    return f"{g[b].mean() - g[a].mean():+6.1f} ({lo:+.1f} to {hi:+.1f}) {(s['sum'] < 0).sum()}/{(s['sum'] > 0).sum()}"

lines = ["GFS experiment, 2024-2025 storms. Track km, lower is better. Frozen 1.8; 'both' = average of the two positions.",
         "  ahead cases storms  ECMWF    GFS   both | both - ECMWF, 95% range, storms better/worse"]
for h, g in S.groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.ecmwf.mean():6.1f} {g.gfs.mean():6.1f} {g.both.mean():6.1f} | {diff(g, 'ecmwf', 'both')}")
lines.append("\nBy year, both - ECMWF")
for y, q in S.groupby(S.ISO_TIME.dt.year):
    for h, g in q[q.h >= 48].groupby("h"):
        lines.append(f"  {y} {h} h: {g.ecmwf.mean():.0f} -> {g.both.mean():.0f} | {diff(g, 'ecmwf', 'both')}")
lines.append("\nWhen the two disagree more, is the error bigger? (error of 'both', quarter that agree most / disagree most)")
for h, g in S.groupby("h"):
    q = pd.qcut(g.apart, 4, labels=False)
    lines.append(f"  {h:3d} h: {g.both[q == 0].mean():5.0f} / {g.both[q == 3].mean():5.0f} km   correlation {np.corrcoef(g.apart, g.both)[0, 1]:.2f}")
if nhc is not None:
    lines.append("\nSame cases as NHC\n  ahead cases   NHC  ECMWF   both")
    for h, g in S.dropna(subset=["nhc"]).groupby("h"):
        lines.append(f"  {h:3d} h {len(g):5d} {g.nhc.mean():5.0f} {g.ecmwf.mean():6.0f} {g.both.mean():6.0f}")
text = "\n".join(lines)
open(here("results_gfs.txt"), "w").write(text + "\n")
S[["SID", "ISO_TIME", "h", "ecmwf", "gfs", "both", "apart"]].to_csv(here("results_gfs_cases.csv"), index=False)
print(text)
