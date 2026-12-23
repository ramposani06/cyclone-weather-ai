# Extra ERA5 factors. Safe to stop and run again: only missing times are downloaded.
# Usage:  %run get_extra.py                  (all: 1980-2025, 4 times a day)
#         %run get_extra.py 2004 2018 0,12   (test sample)
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "zarr", "gcsfs", "xarray", "tcpyPI"])
import os, time, numpy as np, pandas as pd, xarray as xr
from concurrent.futures import ThreadPoolExecutor, as_completed
from google.colab import drive, files
drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/weather_ai/extra"; os.makedirs(OUT, exist_ok=True)

storms = pd.read_csv("https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/storms_NA_clean.csv.gz",
                     usecols=["SID","ISO_TIME","LAT","LON"], parse_dates=["ISO_TIME"])
args = sys.argv[1:]
FIRST, LAST = (int(args[0]), int(args[1])) if len(args) >= 2 else (1980, 2025)
HOURS = [int(h) for h in args[2].split(",")] if len(args) >= 3 else [0, 6, 12, 18]
storms = storms[storms.ISO_TIME.dt.year.between(FIRST, LAST) & storms.ISO_TIME.dt.hour.isin(HOURS)
                & (storms.ISO_TIME.dt.minute == 0)].reset_index(drop=True)

PLEV = [1000,975,950,925,900,850,800,700,600,500,400,300,250,200,150,100,70,50]
UP = ["u_component_of_wind","v_component_of_wind","vertical_velocity","temperature","specific_humidity"]
SFC = ["sea_surface_temperature","mean_sea_level_pressure","total_column_water_vapour"]

def features(x, lats, lons, rlat, rlon):
    """x: dict of arrays. Upper-air arrays are (levels in PLEV order, lat, lon)."""
    A = 6371000.0; p, l = np.radians(lats), np.radians(lons); P, L = np.meshgrid(p, l, indexing="ij")
    W = np.cos(P)
    dx = lambda F: np.gradient(F, l, axis=1) / (A*np.cos(P))
    dy = lambda F: np.gradient(F, p, axis=0) / A
    U, V = x["u_component_of_wind"], x["v_component_of_wind"]
    T, q = x["temperature"], x["specific_humidity"]
    k = PLEV.index
    fields = {f"div{h}": (dx(U[k(h)]) + dy(V[k(h)]) - V[k(h)]*np.tan(P)/A)*1e5 for h in (200,)}
    for h in (850, 700):
        fields[f"vort{h}"] = (dx(V[k(h)]) - dy(U[k(h)]) + U[k(h)]*np.tan(P)/A)*1e5
    for h in (700, 500, 300):
        fields[f"w{h}"] = x["vertical_velocity"][k(h)]
    fields["tcwv"] = x["total_column_water_vapour"]
    fields["shear_mid"] = np.hypot(U[k(500)]-U[k(850)], V[k(500)]-V[k(850)])
    fields["t200"] = T[k(200)] - 273.15
    sst = x["sea_surface_temperature"] - 273.15
    def mean(F, m):
        m = m & np.isfinite(F)
        return float(np.average(F[m], weights=W[m])) if m.any() else np.nan
    rows = []
    for la0, lo0 in zip(rlat, rlon):
        r = {}
        if lats.min()+8 <= la0 <= lats.max()-8 and lons.min()+8 <= lo0 <= lons.max()-8:
            a, b = np.radians(la0), np.radians(lo0)
            h = np.sin((P-a)/2)**2 + np.cos(a)*np.cos(P)*np.sin((L-b)/2)**2
            km = 2*6371*np.arcsin(np.sqrt(h))
            brg = np.degrees(np.arctan2(np.sin(L-b)*np.cos(P), np.cos(a)*np.sin(P)-np.sin(a)*np.cos(P)*np.cos(L-b))) % 360
            disc, ring = km <= 500, (km >= 200) & (km <= 800)
            for name, F in fields.items():
                r[name+"_disc"], r[name+"_ring"] = mean(F, disc), mean(F, ring)
            r["sst_disc"] = mean(sst, km <= 200)
            r["msl"] = mean(x["mean_sea_level_pressure"]/100, km <= 500)
            for i, d in enumerate(["N","NE","E","SE","S","SW","W","NW"]):   # water around the storm
                r["sst_"+d] = mean(sst, (km >= 100) & (km <= 400) & (np.abs((brg - 45*i + 180) % 360 - 180) <= 22.5))
            for j, lev in enumerate(PLEV):                                   # air column, for potential intensity
                r[f"T{lev}"] = mean(T[j] - 273.15, disc)
                r[f"R{lev}"] = mean(q[j]/(1-q[j])*1000, disc)
        rows.append(r)
    return rows

def add_pi(df):
    """Potential intensity: the highest wind the ocean and air could support."""
    out = np.full((len(df), 3), np.nan)
    try:
        from tcpyPI import pi
        P = np.array(PLEV, dtype=float)
        for i, r in enumerate(df.to_dict("records")):
            T = np.array([r[f"T{l}"] for l in PLEV], float); R = np.array([r[f"R{l}"] for l in PLEV], float)
            if np.isfinite(r["sst_disc"]) and np.isfinite(r["msl"]) and np.isfinite(T).all() and np.isfinite(R).all():
                v, pmin, ifl, t_out, _ = pi(r["sst_disc"], r["msl"], P, T, R)
                out[i] = v*1.944, pmin, t_out
    except Exception as e:
        print("  potential intensity skipped (its inputs are still saved):", str(e)[:120])
    df[["pi_kt","pi_pmin","outflow_t"]] = out
    return df

ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
                  chunks=None, storage_options=dict(token="anon"))
lat, lon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
iy = np.where((lat >= 0) & (lat <= 70) & np.isclose(lat % 1, 0))[0]; iy = iy[np.argsort(lat[iy])]
ix = np.where((lon >= -120) & (lon <= 20) & np.isclose(lon % 1, 0))[0]; ix = ix[np.argsort(lon[ix])]
LATS, LONS = lat[iy], lon[ix]

def one_step(t, g):
    for attempt in range(3):
        try:
            when = np.datetime64(t, "ns"); x = {}
            for v in UP:
                x[v] = ds[v].sel(time=when).sel(level=PLEV).isel(latitude=iy, longitude=ix).transpose("level","latitude","longitude").values
            for v in SFC:
                x[v] = ds[v].sel(time=when).isel(latitude=iy, longitude=ix).transpose("latitude","longitude").values
            r = features(x, LATS, LONS, g.LAT.values, g.LON.values)
            return pd.concat([g[["SID","ISO_TIME"]].reset_index(drop=True), pd.DataFrame(r)], axis=1)
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", t, str(err)[:120]); return None

def saved(y):
    f = f"{OUT}/extra_{y}.csv.gz"
    return pd.read_csv(f, parse_dates=["ISO_TIME"]) if os.path.exists(f) else None

years = sorted(storms.ISO_TIME.dt.year.unique())
plan = {}
for y in years:
    g, old = storms[storms.ISO_TIME.dt.year == y], saved(y)
    if old is not None:
        g = g[~g.ISO_TIME.isin(old.ISO_TIME)]
    if len(g):
        plan[y] = list(g.groupby("ISO_TIME"))
total = sum(len(v) for v in plan.values())
done, T0 = 0, time.time()
print(f"Years {FIRST}-{LAST}, hours {HOURS}: {total} time steps to download", flush=True)
failed = 0
for y, groups in plan.items():
    parts = []
    with ThreadPoolExecutor(6) as ex:
        for i, f in enumerate(as_completed([ex.submit(one_step, t, g) for t, g in groups]), 1):
            parts.append(f.result()); done += 1
            if i % 20 == 0 or i == len(groups):
                used = (time.time()-T0)/60
                print(f"{y}: {i}/{len(groups)} | total {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
    failed += sum(p is None for p in parts)
    good = [p for p in parts if p is not None]
    if not good:
        continue
    df = pd.concat(good).reset_index(drop=True)
    need = [f"{a}{l}" for a in "TR" for l in PLEV] + ["sst_disc","msl"]
    df = add_pi(df.reindex(columns=list(dict.fromkeys(list(df.columns)+need))))
    old = saved(y)
    if old is not None:
        df = pd.concat([old, df])
    df.sort_values(["SID","ISO_TIME"]).round(4).to_csv(f"{OUT}/extra_{y}.csv.gz", index=False)
    print(f"{y}: saved", flush=True)

if failed:
    print(failed, "time steps failed. Run again to get them.")
else:
    allf = pd.concat([saved(y) for y in years])
    allf = allf[allf.ISO_TIME.dt.hour.isin(HOURS)]
    name = f"extra_{FIRST}_{LAST}.csv.gz"
    allf.to_csv("/content/"+name, index=False); allf.to_csv(f"{OUT}/{name}", index=False)
    print("ALL DONE:", len(allf), "rows,", allf.shape[1], "columns ->", name)
    print(allf.reindex(columns=["div200_disc","vort850_disc","pi_kt","sst_disc"]).describe().loc[["count","mean","min","max"]].round(2))
    files.download("/content/"+name)
