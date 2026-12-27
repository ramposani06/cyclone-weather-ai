"""Other models' storm paths, with and without 1.8. Rules: CHANGELOG Step 55.
Needs train_v1_8.py, get_nhc.py and get_models.py to have been run. Then:  python test_models.py"""
import os, time, joblib, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")

_read = pd.read_csv
def _with_new(path, *a, **k):
    d = _read(path, *a, **k)
    ends = {"forecast_features.csv.gz": "new_straight.csv.gz", "forecast_follow.csv.gz": "new_follow.csv.gz"}
    name = os.path.basename(str(path))
    if name in ends:
        d = pd.concat([d, _read(os.path.join(os.path.dirname(str(path)), ends[name]), *a, **k)[d.columns]], ignore_index=True)
    return d
pd.read_csv = _with_new
import data_v1_8 as D
here = lambda f: os.path.join(D.HERE, f)

def km_en(la0, lo0, la1, lo1):          # movement east, north in km
    q = (lo1 - lo0 + 180) % 360 - 180
    return q*111.2*np.cos(np.radians((la0 + la1)/2)), (la1 - la0)*111.2

# NHC official forecasts, matched to storms (same rule as test_new.py)
n = _read(here("nhc_forecasts.csv.gz"))
n["ISO_TIME"] = pd.to_datetime(n.init.astype(str), format="%Y%m%d%H")
at = n[n.tech == "CARQ"][["storm", "ISO_TIME", "lat", "lon"]].drop_duplicates(["storm", "ISO_TIME"])
m = at.merge(D.tr[["SID", "ISO_TIME", "LAT", "LON"]], on="ISO_TIME")
m["gap"] = np.hypot(*km_en(m.LAT, m.LON, m.lat, m.lon))
m = m[m.gap < 150].sort_values("gap").drop_duplicates(["storm", "ISO_TIME"])
ok = n[n.vmax > 0]
both = ok[ok.tech == "OFCL"].merge(ok[ok.tech == "OCD5"][["storm", "init", "tau"]], on=["storm", "init", "tau"])
nhc = both.merge(m[["storm", "ISO_TIME", "SID"]].assign(la0=m.lat, lo0=m.lon), on=["storm", "ISO_TIME"])
nhc = nhc[["SID", "ISO_TIME", "tau", "lat", "lon", "la0", "lo0"]].drop_duplicates(["SID", "ISO_TIME", "tau"])
tr = _read(here("storms_NA_clean.csv.gz"), usecols=["SID", "ISO_TIME", "NATURE"], parse_dates=["ISO_TIME"])
tropical = tr[tr.NATURE.isin(["TS", "SS"])][["SID", "ISO_TIME"]].drop_duplicates().assign(q=1)


# other models' forecasts, as movement from the storm position given to them (CARQ)
mt = _read(here("model_tracks.csv.gz"))
mt["ISO_TIME"] = pd.to_datetime(mt.init.astype(str), format="%Y%m%d%H")
car = mt[mt.tech == "CARQ"][["storm", "ISO_TIME", "lat", "lon"]].drop_duplicates(["storm", "ISO_TIME"])
j = car.merge(D.tr[["SID", "ISO_TIME", "LAT", "LON"]], on="ISO_TIME")
j["gap"] = np.hypot(*km_en(j.LAT, j.LON, j.lat, j.lon))
j = j[j.gap < 150].sort_values("gap").drop_duplicates(["storm", "ISO_TIME"])
o = mt[mt.tech != "CARQ"].merge(j[["storm", "ISO_TIME", "SID"]].assign(la0=j.lat, lo0=j.lon), on=["storm", "ISO_TIME"])
o["e"], o["n"] = km_en(o.la0, o.lo0, o.lat, o.lon)
o = o.drop_duplicates(["SID", "ISO_TIME", "tau", "tech"])
MODELS = sorted(o.tech.unique())

M8 = joblib.load(here("cyclone_track_v1_8.joblib"))["ahead"]
rng = np.random.default_rng(0)
def diff(g, a, b):
    s = g.assign(d=g[b] - g[a]).groupby("SID").d.agg(["sum", "count"]); i = rng.integers(0, len(s), (4000, len(s)))
    lo, hi = np.percentile(s["sum"].values[i].sum(1)/s["count"].values[i].sum(1), [2.5, 97.5])
    return f"{g[b].mean() - g[a].mean():+6.1f} ({lo:+.1f} to {hi:+.1f}) {(s['sum'] < 0).sum()}/{(s['sum'] > 0).sum()}"

keep, T0 = [], time.time()
for h in (12, 24, 48, 72):
    x, _, cols = D.rows(h)
    y = x.ISO_TIME.dt.year
    t = x[y.isin([2019, 2020, 2021, 2022]) & x.has].copy()
    t["year"] = t.ISO_TIME.dt.year
    e = pd.Series(0.0, t.index); n_ = e.copy()
    for year in (2019, 2020):
        mod = D.fit(x[(y <= 2020) & (y != year)], M8[h]["cols"])
        q = t.year == year
        e[q], n_[q] = [k.predict(t.loc[q, M8[h]["cols"]]) for k in mod]
    q = t.year > 2020
    e[q], n_[q] = [k.predict(t.loc[q, M8[h]["cols"]]) for k in M8[h]["track"]]
    t["our_e"], t["our_n"] = e, n_
    p = o[o.tau == h].pivot_table(index=["SID", "ISO_TIME"], columns="tech", values=["e", "n"])
    z = t.merge(pd.DataFrame({f"{a}_{m}": p[(a, m)] for a, m in p.columns}).reset_index(), on=["SID", "ISO_TIME"])
    ce, cn = z[[f"e_{m}" for m in MODELS if f"e_{m}" in z]], z[[f"n_{m}" for m in MODELS if f"n_{m}" in z]]
    count = ce.notna().sum(1)
    me, mn = ce.mean(axis=1), cn.mean(axis=1)
    err = lambda a, b: np.hypot(a - z.te, b - z.tn)
    z["v18"] = err(z.our_e, z.our_n)
    z["models"] = err(me, mn)
    z["combined"] = err((me*count + z.our_e)/(count + 1), (mn*count + z.our_n)/(count + 1))
    for m in MODELS:
        z[m] = err(z[f"e_{m}"], z[f"n_{m}"]) if f"e_{m}" in z else np.nan
    z = z[count >= 2].copy()
    z["h"], z["count"] = h, count[count >= 2]
    # NHC, on the cases it forecast (tropical at both times)
    a = z.merge(nhc[nhc.tau == h], on=["SID", "ISO_TIME"], how="left")
    then = a[["SID", "ISO_TIME"]].merge(tropical, how="left").q.notna().values
    after = a[["SID"]].assign(ISO_TIME=a.ISO_TIME + pd.Timedelta(hours=h)).merge(tropical, how="left").q.notna().values
    ne, nn = km_en(a.la0, a.lo0, a.lat, a.lon)
    z["nhc"] = np.where(then & after, np.hypot(ne - a.te, nn - a.tn), np.nan)
    keep.append(z[["SID", "ISO_TIME", "year", "h", "count", "v18", "models", "combined", "nhc"] + MODELS])
    print(f"{h} h done, {(time.time()-T0)/60:.0f} min", flush=True)

S = pd.concat(keep)
lines = ["Step 55: other models' storm paths, 2019-2022. Track km, lower is better. No tuned weights.",
         "  ahead cases storms models/case    1.8  Models Combined | Combined - Models, 95% range, storms better/worse"]
for h, g in S.groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g['count'].mean():11.1f} {g.v18.mean():6.1f} {g.models.mean():7.1f} {g.combined.mean():8.1f} | {diff(g, 'models', 'combined')}")
lines.append("\nBy year, Combined - Models at 48 and 72 h")
for (yr, h), g in S[S.h >= 48].groupby(["year", "h"]):
    lines.append(f"  {yr} {h} h: {g.models.mean():.0f} -> {g.combined.mean():.0f} | {diff(g, 'models', 'combined')}")
lines.append("\nSame cases as NHC\n  ahead cases    NHC    1.8  Models Combined | Combined - NHC, 95% range, storms better/worse")
for h, g in S.dropna(subset=["nhc"]).groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.nhc.mean():6.1f} {g.v18.mean():6.1f} {g.models.mean():7.1f} {g.combined.mean():8.1f} | {diff(g, 'nhc', 'combined')}")
lines.append("\nEach model alone, on the cases it has (1.8 on those same cases in brackets)")
for h, g in S.groupby("h"):
    lines.append(f"  {h:3d} h " + "  ".join(f"{m} {g[m].mean():.0f} ({g.v18[g[m].notna()].mean():.0f}, n={g[m].count()})" for m in MODELS))
text = "\n".join(lines)
open(here("results_models.txt"), "w").write(text + "\n")
S.round(1).to_csv(here("results_models_cases.csv"), index=False)
print("\n" + text)
