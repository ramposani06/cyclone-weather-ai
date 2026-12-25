"""Test the saved Version 1.9 model (48 and 72 h) on every 2021-2022 Atlantic storm (it learned only from 1980-2020).
Run after train_v1_9.py:  python test_v1_9.py     No training. If nhc_forecasts.csv.gz is here, NHC is shown too."""
import os, time, joblib, numpy as np, pandas as pd
import data_v1_8 as D
import train_v1_9 as V9

T0 = time.time()
here = lambda f: os.path.join(D.HERE, f)
saved = joblib.load(here("cyclone_track_v1_9.joblib"))
names = pd.read_csv(here("storms_NA_clean.csv.gz"), usecols=["SID","NAME","ISO_TIME","NATURE"], parse_dates=["ISO_TIME"])
nature = names[["SID","ISO_TIME","NATURE"]].drop_duplicates(["SID","ISO_TIME"])
names = names[["SID","NAME"]].drop_duplicates("SID")
tropical = nature[nature.NATURE.isin(["TS","SS"])][["SID","ISO_TIME"]]

def km(la1, lo1, la2, lo2):
    q = (lo2 - lo1 + 180) % 360 - 180
    return np.hypot(q*111.2*np.cos(np.radians((la1+la2)/2)), (la2-la1)*111.2)

nhc = None
if os.path.exists(here("nhc_forecasts.csv.gz")):
    n = pd.read_csv(here("nhc_forecasts.csv.gz"))
    n["ISO_TIME"] = pd.to_datetime(n.init.astype(str), format="%Y%m%d%H")
    at = n[n.tech == "CARQ"][["storm","ISO_TIME","lat","lon"]]        # where NHC placed the storm then
    m = at.merge(D.tr[["SID","ISO_TIME","LAT","LON"]], on="ISO_TIME")
    m["gap"] = km(m.lat, m.lon, m.LAT, m.LON)
    m = m[m.gap < 150].sort_values("gap").drop_duplicates(["storm","ISO_TIME"])
    ok = n[n.vmax > 0]                       # same rule as Step 13: official and baseline forecasts both exist
    both = ok[ok.tech == "OFCL"].merge(ok[ok.tech == "OCD5"][["storm","init","tau"]], on=["storm","init","tau"])
    nhc = both.merge(m[["storm","ISO_TIME","SID"]], on=["storm","ISO_TIME"])
    nhc = nhc[["SID","ISO_TIME","tau","lat","lon"]].drop_duplicates(["SID","ISO_TIME","tau"])

out = []
for h, model in saved["ahead"].items():
    print(f"[{time.time()-T0:3.0f}s] {h} h ...", flush=True)
    x = D.rows(h)[0]
    x = x[x.ISO_TIME.dt.year.isin([2021, 2022]) & x.has].copy()
    e, n = V9.predict(model["track"], x, model["cols"])
    x["ours"] = np.hypot(e - x.te, n - x.tn)
    x["simple"] = np.hypot(h/12*x.e12 - x.te, h/12*x.n12 - x.tn)        # keeps moving the same way
    x["la"] = x.LAT + n/111.2
    x["lo"] = x.LON + e/(111.2*np.cos(np.radians((x.LAT + x.la)/2)))
    if nhc is not None:
        x = x.merge(nhc[nhc.tau == h][["SID","ISO_TIME","lat","lon"]], on=["SID","ISO_TIME"], how="left")
        x["nhc"] = km(x.lat_h, x.lon_h, x.lat, x.lon)
        then = x[["SID","ISO_TIME"]].merge(tropical.assign(a=True), how="left").a.notna().values
        after = x[["SID"]].assign(ISO_TIME=x.ISO_TIME + pd.Timedelta(hours=h)).merge(tropical.assign(a=True), how="left").a.notna().values
        x.loc[~(then & after), "nhc"] = np.nan          # tropical and subtropical cases only
    else:
        x["nhc"] = np.nan
    out.append(x[["SID","ISO_TIME","ours","simple","nhc"]].assign(h=h))
S = pd.concat(out).merge(names, on="SID", how="left")
S["year"] = S.ISO_TIME.dt.year

S["ours_n"] = S.ours.where(S.nhc.notna())                # our error on exactly the cases NHC is scored on
for h in (48, 72):
    g = S[S.h == h].groupby(["year","NAME","SID"])
    t = g[["ours","simple","ours_n","nhc"]].mean().round(0)
    t.insert(0, "cases", g.size())
    t.columns = ["cases", "1.9", "simple", "1.9*", "NHC*"]
    print(f"\n{h} h track error by storm, km  (* = same tropical cases)\n" + t.droplevel("SID").to_string(na_rep="-"))
    c = t.dropna(subset=["NHC*"])
    print(f"1.9 beats simple on {(t['1.9'] < t['simple']).sum()} of {len(t)} storms; beats NHC on {(c['1.9*'] < c['NHC*']).sum()} of {len(c)}")
print("\nAll storms, average track error, km")
for h, g in S.groupby("h"):
    line = f"  {h:2d} h: 1.9 {g.ours.mean():4.0f} | simple {g.simple.mean():4.0f} ({len(g)} cases)"
    c = g.dropna(subset=["nhc"])
    if len(c):
        line += f" || tropical cases with NHC ({len(c)}): 1.9 {c.ours.mean():4.0f}, NHC {c.nhc.mean():4.0f}"
    print(line)
S.to_csv(here("results_v1_9_storms.csv"), index=False)
print("\nsaved -> results_v1_9_storms.csv")
