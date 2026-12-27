"""2024-2025 check of the frozen live-style model (CHANGELOG Step 65).
Needs rt_straight, rt_follow, rt_centers (get_2024.py), nhc_forecasts.csv.gz, frozen_live.joblib and
results_new_cases.csv (test_new.py, for 1.8 on the same cases). Run:  python test_2025.py"""
import os, joblib, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")

_read = pd.read_csv          # add the real-time 2024-2025 forecast rows when the forecast files are read
def _with_rt(path, *a, **k):
    d = _read(path, *a, **k)
    ends = {"forecast_features.csv.gz": "rt_straight.csv.gz", "forecast_follow.csv.gz": "rt_follow.csv.gz",
            "storm_centers.csv.gz": "rt_centers.csv.gz"}
    name = os.path.basename(str(path))
    if name in ends:
        d = pd.concat([d, _read(os.path.join(os.path.dirname(str(path)), ends[name]), *a, **k)[d.columns]], ignore_index=True)
    return d
pd.read_csv = _with_rt
import data_v1_8 as D
here = lambda f: os.path.join(D.HERE, f)

def km_en(la0, lo0, la1, lo1):
    q = (lo1 - lo0 + 180) % 360 - 180
    return q*111.2*np.cos(np.radians((la0 + la1)/2)), (la1 - la0)*111.2
def dist(la0, lo0, la1, lo1): return np.hypot(*km_en(la0, lo0, la1, lo1))

n = pd.read_csv(here("nhc_forecasts.csv.gz"))
n["ISO_TIME"] = pd.to_datetime(n.init.astype(str), format="%Y%m%d%H")
car = n[n.tech == "CARQ"].drop_duplicates(["storm", "ISO_TIME"])[["storm", "ISO_TIME", "lat", "lon", "vmax"]]
m = car.merge(D.tr[["SID", "ISO_TIME", "LAT", "LON"]], on="ISO_TIME")
m["gap"] = dist(m.LAT, m.LON, m.lat, m.lon)
m = m[m.gap < 150].sort_values("gap").drop_duplicates(["storm", "ISO_TIME"])
now = m[["storm", "SID", "ISO_TIME", "lat", "lon", "vmax"]].drop_duplicates(["SID", "ISO_TIME"])
for h in (6, 12, 18, 24):               # what was known h hours earlier
    p = car.rename(columns={"lat": f"lat{h}", "lon": f"lon{h}", "vmax": f"v{h}"}); p["ISO_TIME"] = p.ISO_TIME + pd.Timedelta(hours=h)
    now = now.merge(p, on=["storm", "ISO_TIME"], how="left")
c = now[["SID", "ISO_TIME"]].copy()
c["LAT"], c["LON"], c["USA_WIND"] = now.lat, now.lon, now.vmax.where(now.vmax > 0)
c["e12"], c["n12"] = km_en(now.lat12, now.lon12, now.lat, now.lon)
c["e6"], c["n6"] = km_en(now.lat6, now.lon6, now.lat, now.lon)
c["wind_change"] = c.USA_WIND - now.v12.where(now.v12 > 0)
c["dw18"] = c.USA_WIND - now.v18.where(now.v18 > 0)
c["dw24"] = c.USA_WIND - now.v24.where(now.v24 > 0)
c["speed"] = np.hypot(c.e6, c.n6)
c["accel"] = np.hypot(c.e6 - c.e12/2, c.n6 - c.n12/2)

ok = n[n.vmax > 0]
both = ok[ok.tech == "OFCL"].merge(ok[ok.tech == "OCD5"][["storm", "init", "tau"]], on=["storm", "init", "tau"])
fc = both.merge(ok[ok.tech == "OCD5"][["storm", "init", "tau", "lat", "lon"]], on=["storm", "init", "tau"], suffixes=("", "_c"))
fc = fc.merge(now[["storm", "ISO_TIME", "SID"]], on=["storm", "ISO_TIME"])[["SID", "ISO_TIME", "tau", "lat", "lon", "lat_c", "lon_c"]].drop_duplicates(["SID", "ISO_TIME", "tau"])
st = pd.read_csv(here("storms_NA_clean.csv.gz"), usecols=["SID", "ISO_TIME", "NATURE"], parse_dates=["ISO_TIME"])
tropical = st[st.NATURE.isin(["TS", "SS"])][["SID", "ISO_TIME"]].drop_duplicates().assign(q=1)

C = pd.read_csv(here("storm_centers.csv.gz"), parse_dates=["ISO_TIME"])
M = joblib.load(here("frozen_live.joblib"))["ahead"]
old18 = _read(here("results_new_cases.csv"), parse_dates=["ISO_TIME"])[["SID", "ISO_TIME", "h", "v18"]]
out = []
for h in (12, 24, 48, 72):
    x, _, _ = D.rows(h)
    x = x.merge(C, on=["SID", "ISO_TIME"], how="left")
    for a in range(12, h + 1, 12):
        x[f"ct_east{a}"], x[f"ct_north{a}"] = D.D7.move(x.ct_lat_0, x.ct_lon_0, x[f"ct_lat_{a}"], x[f"ct_lon_{a}"])
        x[f"ct_dp{a}"] = x[f"ct_p_{a}"] - x.ct_p_0
    t = x[x.ISO_TIME.dt.year.isin([2024, 2025]) & x.has]
    t = t.merge(c[["SID", "ISO_TIME"]], on=["SID", "ISO_TIME"]).reset_index(drop=True)
    live = t[["SID", "ISO_TIME"]].merge(c, on=["SID", "ISO_TIME"], how="left")
    for k in [k for k in c.columns if k not in ("SID", "ISO_TIME")]:
        t[k] = live[k].values
    t["f_east"], t["f_north"] = D.D7.move(t.LAT, t.LON, t[f"fc_lat_follow{h}"], t[f"fc_lon_follow{h}"])
    m = M[h]
    f = t[f"ct_east{h}"].notna().values
    e = np.where(f, t[f"ct_east{h}"] + m["corr"][0].predict(t[m["full"]]), m["base"][0].predict(t[m["old"]]))
    nn = np.where(f, t[f"ct_north{h}"] + m["corr"][1].predict(t[m["full"]]), m["base"][1].predict(t[m["old"]]))
    te, tn = km_en(t.LAT, t.LON, t.lat_h, t.lon_h)               # true movement from the real-time position
    r = t[["SID", "ISO_TIME"]].assign(h=h, year=t.ISO_TIME.dt.year, found=f.astype(int))
    r["model"] = np.hypot(e - te, nn - tn)
    r["path"] = np.hypot(t[f"ct_east{h}"] - te, t[f"ct_north{h}"] - tn)
    r["simple"] = np.hypot(t.e12.fillna(0)*h/12 - te, t.n12.fillna(0)*h/12 - tn)
    r = r.merge(old18, on=["SID", "ISO_TIME", "h"], how="left")
    a = r[["SID", "ISO_TIME"]].merge(fc[fc.tau == h], on=["SID", "ISO_TIME"], how="left")
    then = r[["SID", "ISO_TIME"]].merge(tropical, how="left").q.notna().values
    after = r[["SID"]].assign(ISO_TIME=r.ISO_TIME + pd.Timedelta(hours=h)).merge(tropical, how="left").q.notna().values
    r["nhc"] = np.where(then & after, dist(t.lat_h.values, t.lon_h.values, a.lat.values, a.lon.values), np.nan)
    r["cliper"] = np.where(then & after, dist(t.lat_h.values, t.lon_h.values, a.lat_c.values, a.lon_c.values), np.nan)
    out.append(r); print(f"{h} h done", flush=True)

S = pd.concat(out)
rng = np.random.default_rng(0)
def diff(g, a, b):
    s = g.assign(d=g[b] - g[a]).dropna(subset=["d"]).groupby("SID").d.agg(["sum", "count"]); i = rng.integers(0, len(s), (4000, len(s)))
    lo, hi = np.percentile(s["sum"].values[i].sum(1)/s["count"].values[i].sum(1), [2.5, 97.5])
    return f"{s['sum'].sum()/s['count'].sum():+6.1f} ({lo:+.1f} to {hi:+.1f}) {(s['sum'] < 0).sum()}/{(s['sum'] > 0).sum()}"
lines = ["Step 65: 2024-2025, frozen live-style model, real-time inputs. Track km, lower is better.",
         "",  "All cases",
         "  ahead cases storms found  model  path alone  1.8 (corrected)  persistence | model - 1.8, 95% range, storms better/worse"]
for h, g in S.groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.found.mean()*100:4.0f}% {g.model.mean():6.1f} {g.path.mean():11.1f} {g.v18.mean():16.1f} {g.simple.mean():12.1f} | {diff(g, 'v18', 'model')}")
lines += ["", "Same cases as NHC", "  ahead cases storms    NHC  model  path alone  OCD5 (CLIPER type) | model - NHC, 95% range, storms better/worse"]
for h, g in S.dropna(subset=["nhc"]).groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.nhc.mean():6.1f} {g.model.mean():6.1f} {g.path.mean():11.1f} {g.cliper.mean():19.1f} | {diff(g, 'nhc', 'model')}")
lines += ["", "By year, same cases as NHC (NHC / model)"]
for (y, h), g in S.dropna(subset=["nhc"]).groupby(["year", "h"]):
    lines.append(f"  {y} {h:3d} h: {g.nhc.mean():.0f} / {g.model.mean():.0f}")
text = "\n".join(lines)
open(here("results_2025_live.txt"), "w").write(text + "\n")
S.round(1).to_csv(here("results_2025_live_cases.csv"), index=False)
print("\n" + text)
