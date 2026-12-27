"""Forecast winds read a second time, along Version 1.8's OWN predicted path (path2.csv.gz), Step 68.
Kaggle or Colab:  %run get_pass2.py     Safe to stop and run again: finished years are skipped.
Where the predicted path is missing, it follows the forecast wind as get_follow.py does."""
import os, sys, time, types, subprocess, zipfile, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "zarr", "gcsfs", "xarray"])
import numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
code = urllib.request.urlopen(REPO + "get_weather.py").read().decode()
gw = types.ModuleType("gw")       # same formulas as the training data
exec(code[:code.index('if "ipykernel" in sys.modules')], gw.__dict__)

PATH = "gs://weatherbench2/datasets/hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr"
VARS = ["u_component_of_wind", "v_component_of_wind", "geopotential"]
AHEAD = [0, 12, 24, 36, 48, 60, 72]           # hours after the storm time
KEEP = [f"{v}{p}" for p in gw.LEVELS for v in "uv"] + ["steer_u", "steer_v", "z500_gh", "z500_dx", "z500_dy"]
OUT = "pass2_data"; os.makedirs(OUT, exist_ok=True)
YEARS = sorted({int(a) for a in sys.argv[1:]}) or list(range(2016, 2023))
NAME = "forecast_pass2.csv.gz"

print("Loading storm list...", flush=True)
s = pd.read_csv(REPO + "storms_NA_clean.csv.gz", usecols=["SID","ISO_TIME","LAT","LON","USA_WIND"], parse_dates=["ISO_TIME"])
s = s.drop_duplicates(["SID","ISO_TIME"])
before = s[["SID","ISO_TIME","LAT","LON"]].rename(columns={"LAT": "lat0", "LON": "lon0"})
before["ISO_TIME"] += pd.Timedelta(hours=12)
s = s.merge(before, on=["SID","ISO_TIME"], how="left")
s["dlat"] = (s.LAT - s.lat0).fillna(0)                        # movement in the last 12 h (past only)
s["dlon"] = ((s.LON - s.lon0 + 180) % 360 - 180).fillna(0)
s = s[s.ISO_TIME.dt.year.isin(YEARS) & s.ISO_TIME.dt.hour.isin([0,6,12,18]) & (s.ISO_TIME.dt.minute == 0)
      & s.USA_WIND.notna()].reset_index(drop=True)
p2 = pd.read_csv(REPO + "path2.csv.gz", parse_dates=["ISO_TIME"])
s = s.merge(p2, on=["SID","ISO_TIME"], how="left")
for k in ("lat", "lon"):                                     # 36 and 60 h: half way between
    for h, a, b in ((36, 24, 48), (60, 48, 72)):
        d = s[f"p_{k}_{b}"] - s[f"p_{k}_{a}"]
        if k == "lon": d = (d + 180) % 360 - 180
        s[f"p_{k}_{h}"] = s[f"p_{k}_{a}"] + d/2
s["init"] = (s.ISO_TIME - pd.Timedelta(hours=6)).dt.floor("12h")   # newest run at least 6 h old
print(f"{len(s)} storm points, {s.init.nunique()} forecast runs", flush=True)

print("Opening the forecast archive...", flush=True)
ds = xr.open_zarr(PATH, chunks=None, storage_options=dict(token="anon"), decode_timedelta=True)
lat, lon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
iy = np.where((lat >= -10) & (lat <= 80))[0]; iy = iy[np.argsort(lat[iy])]
ix = np.where((lon >= -130) & (lon <= 30))[0]; ix = ix[np.argsort(lon[ix])]
LATS, LONS = lat[iy], lon[ix]
td = ds.prediction_timedelta.values
HOURS = (td / np.timedelta64(1, "h") if np.issubdtype(td.dtype, np.timedelta64) else td.astype(float)).astype(int)

def one_run(init, g):
    for attempt in range(3):
        try:
            lead0 = ((g.ISO_TIME - init) / pd.Timedelta(hours=1)).astype(int).values    # 6 or 12
            need = sorted({l + h for l in lead0 for h in AHEAD})
            where = [int(np.where(HOURS == l)[0][0]) for l in need]
            x = {v: ds[v].sel(time=np.datetime64(init, "ns")).isel(prediction_timedelta=where)
                        .sel(level=gw.LEVELS).isel(latitude=iy, longitude=ix)
                        .transpose("prediction_timedelta","level","latitude","longitude").values for v in VARS}
            U, V, Z = (x[v] for v in VARS)
            R = np.full(U.shape, np.nan); blank = np.full((len(need), len(LATS), len(LONS)), np.nan)
            out = g[["SID","ISO_TIME"]].reset_index(drop=True)
            out["run_age_h"] = lead0
            la, lo = g.LAT.values.astype(float).copy(), g.LON.values.astype(float).copy()
            u, v = np.zeros(len(g)), np.zeros(len(g))
            for h in AHEAD:
                t_idx = np.array([need.index(l + h) for l in lead0])
                a = gw.compute_features(LATS, LONS, t_idx, la, lo, U, V, R, Z, blank, blank)
                col = lambda c: a[:, gw.FEATURE_NAMES.index(c)]
                if h:
                    out[f"fc_lat_follow{h}"], out[f"fc_lon_follow{h}"] = la, lo
                tag = f"follow{h}" if h else "here0"
                for c in KEEP:
                    out[f"fc_{c}_{tag}"] = col(c)
                nu = (col("u850") + col("u700") + col("u500")) / 3
                nv = (col("v850") + col("v700") + col("v500")) / 3
                u, v = np.where(np.isfinite(nu), nu, u), np.where(np.isfinite(nv), nv, v)   # off the map: keep the last wind
                new_la = np.clip(la + v*12*3.6/111.2, -5, 75)
                lo = lo + u*12*3.6/(111.2*np.cos(np.radians((la + new_la)/2)))
                la, lo = new_la, (lo + 180) % 360 - 180
                if h < 72:                                   # use the model's own path where it exists
                    pa, po = g[f"p_lat_{h+12}"].values, g[f"p_lon_{h+12}"].values
                    ok = np.isfinite(pa) & np.isfinite(po)
                    la, lo = np.where(ok, np.clip(pa, -5, 75), la), np.where(ok, (po + 180) % 360 - 180, lo)
            return out
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", init, str(err)[:150], flush=True); return None

# quick check on a few runs before the long download
print("Quick check on 8 runs...", flush=True)
some = [(i, g) for i, g in s[s.ISO_TIME.dt.month == 9].groupby("init")][:8]
test = [one_run(i, g) for i, g in some]
test = [t for t in test if t is not None]
if not test:
    raise SystemExit("Could not read the forecasts. Copy the lines above and send them.")
era = pd.read_csv(REPO + "arco_features_ALL.csv.gz", usecols=["SID","ISO_TIME","steer_u","steer_v","z500_gh"], parse_dates=["ISO_TIME"])
m = pd.concat(test).merge(era, on=["SID","ISO_TIME"]).dropna(subset=["fc_steer_u_here0","steer_u","fc_steer_v_here0","steer_v"])
diff = np.hypot(m.fc_steer_u_here0 - m.steer_u, m.fc_steer_v_here0 - m.steer_v).mean()
zdiff = (m.fc_z500_gh_here0 - m.z500_gh).abs().mean()
print(f"Check against real weather ({len(m)} points): steering wind differs {diff:.2f} m/s, height differs {zdiff:.0f} m", flush=True)
if not (len(m) >= 5 and diff < 2.0 and zdiff < 60):
    raise SystemExit("The check did not pass. Stop here and send me these lines.")
print("Check passed. Starting the full download.", flush=True)

years = [y for y in YEARS if not os.path.exists(f"{OUT}/follow_{y}.csv.gz")]
plan = {y: list(s[s.ISO_TIME.dt.year == y].groupby("init")) for y in years}
total, done, failed, T0 = sum(map(len, plan.values())), 0, 0, time.time()
for y, groups in plan.items():
    parts = []
    with ThreadPoolExecutor(4) as ex:
        for i, f in enumerate(as_completed([ex.submit(one_run, w, g) for w, g in groups]), 1):
            parts.append(f.result()); done += 1
            if i % 10 == 0 or i == len(groups):
                used = (time.time()-T0)/60
                print(f"{y}: {i}/{len(groups)} | total {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
    good = [p for p in parts if p is not None]
    failed += len(parts) - len(good)
    if len(good) == len(parts):                   # keep a year only when every run arrived
        pd.concat(good).sort_values(["SID","ISO_TIME"]).to_csv(f"{OUT}/follow_{y}.csv.gz", index=False)
        print(f"{y}: saved", flush=True)

if failed:
    print(failed, "runs failed. Run the cell again to get them.")
else:
    allf = pd.concat([pd.read_csv(f"{OUT}/follow_{y}.csv.gz") for y in YEARS])
    allf.to_csv(NAME, index=False)
    print("ALL DONE:", len(allf), "rows ->", NAME, "(download it and send it to me)")
