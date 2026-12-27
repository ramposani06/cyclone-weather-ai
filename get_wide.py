"""Forecast maps far from the storm, for CHANGELOG Step 53. ECMWF HRES 2016-2022 (WeatherBench 2, no account).
Kaggle or Colab:  %run get_wide.py
500 hPa height and 200 hPa wind at points around the storm's position at T, from a run at least 6 h old.
Safe to run again: finished years are skipped."""
import os, sys, time, subprocess, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "zarr", "gcsfs", "xarray"])
import numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
PATH = "gs://weatherbench2/datasets/hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr"
AHEAD = [0, 24, 48, 72]
DLAT, DLON = [-10, 0, 10, 20], [-30, -20, -10, 0, 10, 20, 30]
OUT = "wide_data"; os.makedirs(OUT, exist_ok=True)

s = pd.read_csv(REPO + "storms_NA_clean.csv.gz", usecols=["SID","ISO_TIME","LAT","LON","USA_WIND"], parse_dates=["ISO_TIME"])
s = s.drop_duplicates(["SID","ISO_TIME"])
s = s[s.ISO_TIME.dt.year.between(2016, 2022) & s.ISO_TIME.dt.hour.isin([0,6,12,18]) & (s.ISO_TIME.dt.minute == 0)
      & s.USA_WIND.notna()].reset_index(drop=True)
s["init"] = (s.ISO_TIME - pd.Timedelta(hours=6)).dt.floor("12h")
print(f"{len(s)} storm points, {s.init.nunique()} forecast runs", flush=True)

ds = xr.open_zarr(PATH, chunks=None, storage_options=dict(token="anon"), decode_timedelta=True)
LATS, LONS = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
td = ds.prediction_timedelta.values
HOURS = (td / np.timedelta64(1, "h") if np.issubdtype(td.dtype, np.timedelta64) else td.astype(float)).astype(int)

def box(field, la, lo):
    """Average of the grid points within 3 degrees of (la, lo)."""
    i = np.where(np.abs(LATS - la) <= 3)[0]
    j = np.where(np.abs((LONS - lo + 180) % 360 - 180) <= 3)[0]
    return float(np.nanmean(field[np.ix_(i, j)])) if len(i) and len(j) else np.nan

def one_run(init, g):
    for attempt in range(3):
        try:
            lead0 = ((g.ISO_TIME - init) / pd.Timedelta(hours=1)).astype(int).values
            need = sorted({l + h for l in lead0 for h in AHEAD})
            where = [int(np.where(HOURS == l)[0][0]) for l in need]
            def get(name, level):
                return (ds[name].sel(time=np.datetime64(init, "ns"), level=level).isel(prediction_timedelta=where)
                          .transpose("prediction_timedelta", "latitude", "longitude").values)
            Z = get("geopotential", 500) / 9.80665
            U, V = get("u_component_of_wind", 200), get("v_component_of_wind", 200)
            rows = []
            for r, (_, p) in enumerate(g.iterrows()):
                row = {"SID": p.SID, "ISO_TIME": p.ISO_TIME}
                for h in AHEAD:
                    t = need.index(lead0[r] + h)
                    centre = box(Z[t], p.LAT, p.LON)
                    row[f"wz_centre_{h}"] = centre
                    for a in DLAT:
                        for b in DLON:
                            tag = f"{a}_{b}_{h}"
                            if a or b:
                                row[f"wz_{tag}"] = box(Z[t], p.LAT + a, p.LON + b) - centre
                            row[f"wu_{tag}"] = box(U[t], p.LAT + a, p.LON + b)
                            row[f"wv_{tag}"] = box(V[t], p.LAT + a, p.LON + b)
                rows.append(row)
            return pd.DataFrame(rows)
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", init, str(err)[:150], flush=True); return None

print("Quick check on 8 runs...", flush=True)
some = [(i, g) for i, g in s[s.ISO_TIME.dt.month == 9].groupby("init")][:8]
test = pd.concat([one_run(i, g) for i, g in some])
old = pd.read_csv(REPO + "forecast_follow.csv.gz", usecols=["SID","ISO_TIME","fc_z500_gh_here0"], parse_dates=["ISO_TIME"])
m = test.merge(old, on=["SID","ISO_TIME"]).dropna(subset=["wz_centre_0", "fc_z500_gh_here0"])
gap = (m.wz_centre_0 - m.fc_z500_gh_here0).abs().mean()
print(f"Check against the old height ({len(m)} points): differs {gap:.1f} m", flush=True)
if not (len(m) >= 5 and gap < 30):
    raise SystemExit("The check did not pass. Stop here and send me these lines.")
print("Check passed. Starting the full download.", flush=True)

years = [y for y in range(2016, 2023) if not os.path.exists(f"{OUT}/wide_{y}.csv.gz")]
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
        pd.concat(good).sort_values(["SID","ISO_TIME"]).round(2).to_csv(f"{OUT}/wide_{y}.csv.gz", index=False)
        print(f"{y}: saved", flush=True)

if failed:
    print(failed, "runs failed. Run the cell again to get them.")
else:
    allf = pd.concat([pd.read_csv(f"{OUT}/wide_{y}.csv.gz") for y in range(2016, 2023)])
    allf.to_csv("wide_maps.csv.gz", index=False)
    print("ALL DONE:", len(allf), "rows -> wide_maps.csv.gz (download it and send it to me)")
