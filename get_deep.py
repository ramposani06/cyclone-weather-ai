"""Forecast winds higher in the sky, for CHANGELOG Step 50. ECMWF HRES 2016-2022 (WeatherBench 2, no account).
Kaggle or Colab:  %run get_deep.py
From the storm position at T it moves 12 h at a time with the average 850-300 hPa forecast wind, using a run
at least 6 h old (same rule as get_follow.py). Safe to run again: finished years are skipped."""
import os, sys, time, types, subprocess, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "zarr", "gcsfs", "xarray"])
import numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
code = urllib.request.urlopen(REPO + "get_weather.py").read().decode()
gw = types.ModuleType("gw")
exec(code[:code.index('if "ipykernel" in sys.modules')], gw.__dict__)

PATH = "gs://weatherbench2/datasets/hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr"
LEV = [850, 700, 500, 400, 300, 250]
AHEAD = [0, 12, 24, 36, 48, 60, 72]
OUT = "deep_data"; os.makedirs(OUT, exist_ok=True)

s = pd.read_csv(REPO + "storms_NA_clean.csv.gz", usecols=["SID","ISO_TIME","LAT","LON","USA_WIND"], parse_dates=["ISO_TIME"])
s = s.drop_duplicates(["SID","ISO_TIME"])
s = s[s.ISO_TIME.dt.year.between(2016, 2022) & s.ISO_TIME.dt.hour.isin([0,6,12,18]) & (s.ISO_TIME.dt.minute == 0)
      & s.USA_WIND.notna()].reset_index(drop=True)
s["init"] = (s.ISO_TIME - pd.Timedelta(hours=6)).dt.floor("12h")
print(f"{len(s)} storm points, {s.init.nunique()} forecast runs", flush=True)

ds = xr.open_zarr(PATH, chunks=None, storage_options=dict(token="anon"), decode_timedelta=True)
lat, lon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
iy = np.where((lat >= -10) & (lat <= 80))[0]; iy = iy[np.argsort(lat[iy])]
ix = np.where((lon >= -130) & (lon <= 30))[0]; ix = ix[np.argsort(lon[ix])]
LATS, LONS = lat[iy], lon[ix]
LAT2, LON2 = np.meshgrid(LATS, LONS, indexing="ij")
td = ds.prediction_timedelta.values
HOURS = (td / np.timedelta64(1, "h") if np.issubdtype(td.dtype, np.timedelta64) else td.astype(float)).astype(int)
M = gw.EDGE_MARGIN_DEG

def disc(U, V, la0, lo0):
    """Average wind within 500 km at each level (same rule as the training data)."""
    if (not np.isfinite(la0) or la0 > LATS.max() - M or la0 < LATS.min() + M
            or lo0 < LONS.min() + M or lo0 > LONS.max() - M):
        return np.full(len(LEV), np.nan), np.full(len(LEV), np.nan)
    near = gw.haversine_km(la0, lo0, LAT2, LON2) <= 500
    return (np.array([gw._nanmean(U[k][near]) for k in range(len(LEV))]),
            np.array([gw._nanmean(V[k][near]) for k in range(len(LEV))]))

def one_run(init, g):
    for attempt in range(3):
        try:
            lead0 = ((g.ISO_TIME - init) / pd.Timedelta(hours=1)).astype(int).values
            need = sorted({l + h for l in lead0 for h in AHEAD})
            where = [int(np.where(HOURS == l)[0][0]) for l in need]
            U, V = (ds[v].sel(time=np.datetime64(init, "ns")).isel(prediction_timedelta=where)
                      .sel(level=LEV).isel(latitude=iy, longitude=ix)
                      .transpose("prediction_timedelta","level","latitude","longitude").values
                    for v in ("u_component_of_wind", "v_component_of_wind"))
            rows = []
            for r, (_, p) in enumerate(g.iterrows()):
                row = {"SID": p.SID, "ISO_TIME": p.ISO_TIME}
                for kind, n in (("deep", 5), ("low", 3)):      # "low" repeats the old path, as a check
                    la, lo, u, v = float(p.LAT), float(p.LON), 0.0, 0.0
                    for h in AHEAD:
                        t = need.index(lead0[r] + h)
                        us, vs = disc(U[t], V[t], la, lo)
                        nu, nv = us[:n].mean(), vs[:n].mean()
                        if kind == "deep":
                            tag = f"follow{h}" if h else "here0"
                            for c in (400, 300, 250):
                                row[f"dp_u{c}_{tag}"], row[f"dp_v{c}_{tag}"] = us[LEV.index(c)], vs[LEV.index(c)]
                            row[f"dp_deep_u_{tag}"], row[f"dp_deep_v_{tag}"] = nu, nv
                        if h:
                            row[f"{'dp' if kind == 'deep' else 'low'}_lat_follow{h}"] = la
                            row[f"{'dp' if kind == 'deep' else 'low'}_lon_follow{h}"] = lo
                        if np.isfinite(nu) and np.isfinite(nv):
                            u, v = nu, nv
                        new_la = float(np.clip(la + v*12*3.6/111.2, -5, 75))
                        lo = lo + u*12*3.6/(111.2*np.cos(np.radians((la + new_la)/2)))
                        la, lo = new_la, (lo + 180) % 360 - 180
                rows.append(row)
            return pd.DataFrame(rows)
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", init, str(err)[:150], flush=True); return None

print("Quick check on 8 runs...", flush=True)
some = [(i, g) for i, g in s[s.ISO_TIME.dt.month == 9].groupby("init")][:8]
test = pd.concat([one_run(i, g) for i, g in some])
old = pd.read_csv(REPO + "forecast_follow.csv.gz", parse_dates=["ISO_TIME"])
m = test.merge(old, on=["SID","ISO_TIME"]).dropna(subset=["low_lat_follow24", "fc_lat_follow24"])
gap = (m.low_lat_follow24 - m.fc_lat_follow24).abs().mean() + (m.low_lon_follow24 - m.fc_lon_follow24).abs().mean()
print(f"Check against the old path ({len(m)} points): differs {gap:.3f} degrees", flush=True)
if not (len(m) >= 5 and gap < 0.05):
    raise SystemExit("The check did not pass. Stop here and send me these lines.")
print("Check passed. Starting the full download.", flush=True)

years = [y for y in range(2016, 2023) if not os.path.exists(f"{OUT}/deep_{y}.csv.gz")]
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
    if len(good) == len(parts):
        pd.concat(good).sort_values(["SID","ISO_TIME"]).to_csv(f"{OUT}/deep_{y}.csv.gz", index=False)
        print(f"{y}: saved", flush=True)

if failed:
    print(failed, "runs failed. Run the cell again to get them.")
else:
    allf = pd.concat([pd.read_csv(f"{OUT}/deep_{y}.csv.gz") for y in range(2016, 2023)])
    allf.to_csv("deep_follow.csv.gz", index=False)
    print("ALL DONE:", len(allf), "rows -> deep_follow.csv.gz (download it and send it to me)")
