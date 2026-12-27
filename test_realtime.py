"""How much is lost with real-time storm positions? Rules: CHANGELOG Step 63.
Needs storm_centers.csv.gz (get_center.py) and nhc_forecasts.csv.gz (get_nhc.py). Run:  python test_realtime.py"""
import os, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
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
REC = ["LAT", "LON", "e12", "n12", "e6", "n6", "USA_WIND", "wind_change", "sin_day", "cos_day", "dw18", "dw24", "speed", "accel"]
T0, done, out = time.time(), 0, []
for h in (12, 24, 48, 72):
    x, _, cols = D.rows(h)
    use = [k for k in C.columns if k.startswith("ct_") and int(k.split("_")[-1]) <= h]
    x = x.merge(C[["SID", "ISO_TIME"] + use], on=["SID", "ISO_TIME"], how="left")
    extra = []
    for a in range(12, h + 1, 12):
        x[f"ct_east{a}"], x[f"ct_north{a}"] = D.D7.move(x.ct_lat_0, x.ct_lon_0, x[f"ct_lat_{a}"], x[f"ct_lon_{a}"])
        x[f"ct_dp{a}"] = x[f"ct_p_{a}"] - x.ct_p_0
        extra += [f"ct_east{a}", f"ct_north{a}", f"ct_dp{a}"]
    extra.append("ct_p_0")
    old = [k for k in cols if k in REC or k.startswith(("fc_", "f_")) or k == "run_age_h"]
    full = old + extra
    found = x[f"ct_east{h}"].notna()
    y = x.ISO_TIME.dt.year
    for year in (2019, 2020, 2021, 2022):
        past, t = x[y < year], x[(y == year) & x.has]
        t = t.merge(c[["SID", "ISO_TIME"]], on=["SID", "ISO_TIME"]).reset_index(drop=True)    # storms with a real-time position
        live = t[["SID", "ISO_TIME"]].merge(c, on=["SID", "ISO_TIME"], how="left")
        r_in = t.copy()
        for k in [k for k in c.columns if k not in ("SID", "ISO_TIME")]:
            r_in[k] = live[k].values
        q = past[found[past.index]].copy()
        q["te"] = q.te - q[f"ct_east{h}"]; q["tn"] = q.tn - q[f"ct_north{h}"]
        base = D.fit(past, old); corr = D.fit(q, full)
        f = t[f"ct_east{h}"].notna().values
        r = t[["SID", "ISO_TIME"]].assign(h=h, year=year)
        for name, inp in (("corrected", t), ("realtime", r_in)):
            e = np.where(f, inp[f"ct_east{h}"] + corr[0].predict(inp[full]), base[0].predict(inp[old]))
            nn = np.where(f, inp[f"ct_north{h}"] + corr[1].predict(inp[full]), base[1].predict(inp[old]))
            te, tn = km_en(inp.LAT, inp.LON, t.lat_h, t.lon_h)      # true movement from the start position used
            r[name] = np.hypot(e - te, nn - tn)
        v = D.fit(past, cols)                                        # 1.8 with corrected inputs
        r["v18"] = np.hypot(v[0].predict(t[cols]) - t.te, v[1].predict(t[cols]) - t.tn)
        a = r[["SID", "ISO_TIME"]].merge(fc[fc.tau == h], on=["SID", "ISO_TIME"], how="left")
        then = r[["SID", "ISO_TIME"]].merge(tropical, how="left").q.notna().values
        after = r[["SID"]].assign(ISO_TIME=r.ISO_TIME + pd.Timedelta(hours=h)).merge(tropical, how="left").q.notna().values
        r["nhc"] = np.where(then & after, dist(t.lat_h.values, t.lon_h.values, a.lat.values, a.lon.values), np.nan)
        r["cliper"] = np.where(then & after, dist(t.lat_h.values, t.lon_h.values, a.lat_c.values, a.lon_c.values), np.nan)
        out.append(r); done += 1
        used = (time.time() - T0)/60
        print(f"{h} h, {year} done | {done}/16 | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(out)
rng = np.random.default_rng(0)
def diff(g, a, b):
    s = g.assign(d=g[b] - g[a]).groupby("SID").d.agg(["sum", "count"]); i = rng.integers(0, len(s), (4000, len(s)))
    lo, hi = np.percentile(s["sum"].values[i].sum(1)/s["count"].values[i].sum(1), [2.5, 97.5])
    return f"{g[b].mean() - g[a].mean():+6.1f} ({lo:+.1f} to {hi:+.1f}) {(s['sum'] < 0).sum()}/{(s['sum'] > 0).sum()}"
lines = ["Step 63: real-time storm positions, 2019-2022. Track km, lower is better.",
         "  ahead cases  corrected  real-time | 1.8 (corrected) | real-time - 1.8, 95% range, storms better/worse"]
for h, g in S.groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.corrected.mean():9.1f} {g.realtime.mean():10.1f} | {g.v18.mean():6.1f} | {diff(g, 'v18', 'realtime')}")
lines += ["", "Same cases as NHC", "  ahead cases    NHC  real-time  CLIPER5 type | real-time - NHC, 95% range, storms better/worse"]
for h, g in S.dropna(subset=["nhc"]).groupby("h"):
    lines.append(f"  {h:3d} h {len(g):5d} {g.nhc.mean():6.1f} {g.realtime.mean():10.1f} {g.cliper.mean():13.1f} | {diff(g, 'nhc', 'realtime')}")
text = "\n".join(lines)
open(here("results_realtime.txt"), "w").write(text + "\n")
print("\n" + text)
