"""Found ECMWF path with other models (CHANGELOG Step 59). Needs storm_centers, model_tracks and nhc_forecasts.
Run:  python test_found_models.py"""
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


C = _read(here("storm_centers.csv.gz"), parse_dates=["ISO_TIME"])
st = _read(here("storms_NA_clean.csv.gz"), usecols=["SID","ISO_TIME","LAT","LON","USA_WIND"], parse_dates=["ISO_TIME"]).drop_duplicates(["SID","ISO_TIME"])
rng = np.random.default_rng(0)
def diff(g, a, b):
    s = g.assign(d=g[b] - g[a]).groupby("SID").d.agg(["sum", "count"]); i = rng.integers(0, len(s), (4000, len(s)))
    lo, hi = np.percentile(s["sum"].values[i].sum(1)/s["count"].values[i].sum(1), [2.5, 97.5])
    return f"{g[b].mean() - g[a].mean():+6.1f} ({lo:+.1f} to {hi:+.1f}) {(s['sum'] < 0).sum()}/{(s['sum'] > 0).sum()}"
others = [m for m in MODELS if m != "EMXI"]
keep, desc = [], None
for h in (12, 24, 48, 72):
    f = st[["SID","ISO_TIME","LAT","LON"]].rename(columns={"LAT": "lat_h", "LON": "lon_h"}); f["ISO_TIME"] -= pd.Timedelta(hours=h)
    t = st.merge(f, on=["SID","ISO_TIME"]).merge(C, on=["SID","ISO_TIME"])
    t = t[t.ISO_TIME.dt.year.between(2019, 2022)].copy()
    t["te"], t["tn"] = km_en(t.LAT, t.LON, t.lat_h, t.lon_h)
    t["ce"], t["cn"] = km_en(t.ct_lat_0, t.ct_lon_0, t[f"ct_lat_{h}"], t[f"ct_lon_{h}"])
    t["found"] = np.hypot(t.ce - t.te, t.cn - t.tn)
    if h == 72:
        desc = t.dropna(subset=["found"]).copy()
        desc["start_miss"] = np.hypot(*km_en(desc.LAT, desc.LON, desc.ct_lat_0, desc.ct_lon_0))
    p = o[(o.tau == h) & o.tech.isin(others)].pivot_table(index=["SID","ISO_TIME"], columns="tech", values=["e","n"])
    me, mn, k = p["e"].mean(axis=1), p["n"].mean(axis=1), p["e"].notna().sum(axis=1)
    z = t.merge(pd.DataFrame({"me": me, "mn": mn, "k": k}).reset_index(), on=["SID","ISO_TIME"])
    z = z[(z.k >= 2) & z.ce.notna()].copy()
    z["others"] = np.hypot(z.me - z.te, z.mn - z.tn)
    z["plus"] = np.hypot((z.me*z.k + z.ce)/(z.k+1) - z.te, (z.mn*z.k + z.cn)/(z.k+1) - z.tn)
    a = z.merge(nhc[nhc.tau == h], on=["SID","ISO_TIME"], how="left")
    then = a[["SID","ISO_TIME"]].merge(tropical, how="left").q.notna().values
    after = a[["SID"]].assign(ISO_TIME=a.ISO_TIME + pd.Timedelta(hours=h)).merge(tropical, how="left").q.notna().values
    ne, nn = km_en(a.la0, a.lo0, a.lat, a.lon)
    z["nhc"] = np.where(then & after, np.hypot(ne - a.te, nn - a.tn), np.nan)
    z["h"] = h; keep.append(z)
S = pd.concat(keep)
lines = ["Step 59: found ECMWF path added to the other models' average, 2019-2022. Track km, lower is better.",
         "  ahead cases storms  found  Others  Plus | Plus - Others, 95% range, storms better/worse"]
for h, g in S.groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.found.mean():6.1f} {g.others.mean():6.1f} {g.plus.mean():6.1f} | {diff(g, 'others', 'plus')}")
lines.append("\nSame cases as NHC\n  ahead cases    NHC  Others   Plus | Plus - NHC, 95% range, storms better/worse")
for h, g in S.dropna(subset=["nhc"]).groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.nhc.mean():6.1f} {g.others.mean():6.1f} {g.plus.mean():6.1f} | {diff(g, 'nhc', 'plus')}")
d = desc; big = d.found >= d.found.quantile(0.9)
lines += ["", f"Where the found path misses most, 72 h ({len(d)} cases; worst tenth is {d.found.quantile(0.9):.0f} km or more, {d.found[big].sum()/d.found.sum()*100:.0f}% of all error)",
          "  group                       cases  mean km  share in worst tenth"]
e, n_ = d.te, d.tn
for name, q in (("all", d.LAT > -99), ("weak now (< 40 kt)", d.USA_WIND < 40), ("40 to 63 kt", (d.USA_WIND >= 40) & (d.USA_WIND < 64)),
                ("hurricane now (64+ kt)", d.USA_WIND >= 64), ("south of 20N", d.LAT < 20), ("north of 30N", d.LAT >= 30),
                ("forecast start off by 75+ km", d.start_miss >= 75), ("forecast start within 25 km", d.start_miss < 25)):
    lines.append(f"  {name:27s} {q.sum():5d} {d.found[q].mean():8.0f} {big[q].mean()*100:12.0f}%")
lines += ["", "Ten largest storm averages at 72 h (storms with 4+ cases): km, cases"]
names = _read(here("storms_NA_clean.csv.gz"), usecols=["SID","NAME"]).drop_duplicates("SID").set_index("SID").NAME
q = d.groupby("SID").found.agg(["mean","size"]); q = q[q["size"] >= 4].sort_values("mean", ascending=False).head(10)
for sid, r in q.iterrows():
    lines.append(f"  {names.get(sid, sid)} {sid[:4]}: {r['mean']:.0f} km, {int(r['size'])}")
text = "\n".join(lines)
open(here("results_found_models.txt"), "w").write(text + "\n")
print(text)
