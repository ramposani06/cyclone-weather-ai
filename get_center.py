"""Where do ECMWF's forecast maps put the storm later? For CHANGELOG Step 57.
Kaggle or Colab (internet on):  %run get_center.py
Follows the low-pressure centre in the 0.25 degree forecasts, 2016-2022 (WeatherBench 2, no account).
Safe to run again: finished years are skipped."""
import os, sys, time, subprocess, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "zarr", "gcsfs", "xarray", "scipy"])
import numpy as np, pandas as pd, xarray as xr
from scipy.ndimage import uniform_filter, minimum_filter
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
PATH = "gs://weatherbench2/datasets/hres/2016-2022-0012-1440x721.zarr"
OUT = "center_data"; os.makedirs(OUT, exist_ok=True)

s = pd.read_csv(REPO + "storms_NA_clean.csv.gz", usecols=["SID","ISO_TIME","LAT","LON","USA_WIND"], parse_dates=["ISO_TIME"])
s = s.drop_duplicates(["SID","ISO_TIME"])
truth = s.set_index(["SID","ISO_TIME"])[["LAT","LON"]]
before = s[["SID","ISO_TIME","LAT","LON"]].rename(columns={"LAT": "lat0", "LON": "lon0"})
before["ISO_TIME"] += pd.Timedelta(hours=6)
s = s.merge(before, on=["SID","ISO_TIME"], how="left")
s["dlat"] = (s.LAT - s.lat0).fillna(0)                        # movement in the last 6 h (past only)
s["dlon"] = ((s.LON - s.lon0 + 180) % 360 - 180).fillna(0)
s = s[s.ISO_TIME.dt.year.between(2016, 2022) & s.ISO_TIME.dt.hour.isin([0,6,12,18]) & (s.ISO_TIME.dt.minute == 0)
      & s.USA_WIND.notna()].reset_index(drop=True)
s["init"] = (s.ISO_TIME - pd.Timedelta(hours=6)).dt.floor("12h")
print(f"{len(s)} storm points, {s.init.nunique()} forecast runs", flush=True)

ds = xr.open_zarr(PATH, chunks=None, storage_options=dict(token="anon"), decode_timedelta=True)
lat, lon = ds.latitude.values, ds.longitude.values
iy = np.where((lat >= -10) & (lat <= 80))[0]; iy = iy[np.argsort(lat[iy])]
lon = ((lon + 180) % 360) - 180
ix = np.where((lon >= -130) & (lon <= 30))[0]; ix = ix[np.argsort(lon[ix])]
LATS, LONS = lat[iy], lon[ix]
td = ds.prediction_timedelta.values
HOURS = (td / np.timedelta64(1, "h") if np.issubdtype(td.dtype, np.timedelta64) else td.astype(float)).astype(int)

def km(la1, lo1, la2, lo2):
    q = (lo2 - lo1 + 180) % 360 - 180
    return np.hypot(q*111.2*np.cos(np.radians((la1+la2)/2)), (la2-la1)*111.2)

def find(P, low, la, lo, radius):
    """Nearest local low (of the lightly smoothed pressure) within `radius` degrees of the guess."""
    i = np.where(np.abs(LATS - la) <= radius)[0]
    j = np.where(np.abs(LONS - lo) <= radius / max(np.cos(np.radians(la)), 0.3))[0]
    if len(i) < 3 or len(j) < 3:
        return None
    a, b = np.nonzero(low[np.ix_(i, j)])
    if not len(a):
        return None
    d = km(la, lo, LATS[i][a], LONS[j][b])
    k = int(np.argmin(d))
    if d[k] > radius*111.2:
        return None
    y, x = i[a[k]], j[b[k]]
    return float(LATS[y]), float(LONS[x]), float(P[y, x]) / 100

def one_run(init, g):
    for attempt in range(3):
        try:
            lead0 = ((g.ISO_TIME - init) / pd.Timedelta(hours=1)).astype(int).values
            need = sorted({l + h for l in lead0 for h in range(0, 73, 6)})
            where = [int(np.where(HOURS == l)[0][0]) for l in need]
            F = (ds["mean_sea_level_pressure"].sel(time=np.datetime64(init, "ns")).isel(prediction_timedelta=where)
                   .transpose("prediction_timedelta", "latitude", "longitude").values)
            F = F[:, iy][:, :, ix].astype("float64")
            smooth = [uniform_filter(f, 3) for f in F]
            lows = [f == minimum_filter(f, 9) for f in smooth]      # lowest within about 1 degree
            rows = []
            for r, (_, p) in enumerate(g.iterrows()):
                row = {"SID": p.SID, "ISO_TIME": p.ISO_TIME}
                la, lo, dla, dlo = float(p.LAT), float(p.LON), float(p.dlat), float(p.dlon)
                for h in range(0, 73, 6):
                    t = need.index(lead0[r] + h)
                    got = find(smooth[t], lows[t], la + (dla if h else 0), lo + (dlo if h else 0), 3.0)
                    if got is None:
                        break
                    if h:
                        dla, dlo = got[0] - la, got[1] - lo
                    la, lo = got[0], got[1]
                    if h % 12 == 0:
                        row[f"ct_lat_{h}"], row[f"ct_lon_{h}"], row[f"ct_p_{h}"] = got
                rows.append(row)
            cols = ["SID", "ISO_TIME"] + [f"ct_{k}_{h}" for h in range(0, 73, 12) for k in ("lat", "lon", "p")]
            return pd.DataFrame(rows).reindex(columns=cols)
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", init, str(err)[:150], flush=True); return None

print("Quick check on 16 runs...", flush=True)
some = [(i, g) for i, g in s[(s.ISO_TIME.dt.month == 9) & (s.USA_WIND >= 50)].groupby("init")][::5][:16]
t0 = time.time()
with ThreadPoolExecutor(8) as ex:
    test = pd.concat([f for f in ex.map(lambda a: one_run(*a), some) if f is not None])
m = test.join(truth, on=["SID","ISO_TIME"])
start = km(m.LAT, m.LON, m.ct_lat_0, m.ct_lon_0)
later = truth.reindex(pd.MultiIndex.from_arrays([m.SID, m.ISO_TIME + pd.Timedelta(hours=24)]))
d24 = pd.Series(km(later.LAT.values, later.LON.values, m.ct_lat_24.values, m.ct_lon_24.values)).dropna()
print(f"Check ({len(m)} points, {time.time()-t0:.0f}s): storm found at start in {start.notna().mean()*100:.0f}%, "
      f"typical miss at start {start.median():.0f} km, at 24 h {d24.median():.0f} km", flush=True)
if not (len(m) >= 10 and start.notna().mean() > 0.7 and start.median() < 150 and d24.median() < 250):
    raise SystemExit("The check did not pass. Stop here and send me these lines.")
print("Check passed. Starting the full download.", flush=True)

years = [y for y in range(2016, 2023) if not os.path.exists(f"{OUT}/center_{y}.csv.gz")]
plan = {y: list(s[s.ISO_TIME.dt.year == y].groupby("init")) for y in years}
total, done, failed, T0 = sum(map(len, plan.values())), 0, 0, time.time()
for y, groups in plan.items():
    parts = []
    with ThreadPoolExecutor(8) as ex:
        for i, f in enumerate(as_completed([ex.submit(one_run, w, g) for w, g in groups]), 1):
            parts.append(f.result()); done += 1
            if i % 10 == 0 or i == len(groups):
                used = (time.time()-T0)/60
                print(f"{y}: {i}/{len(groups)} | total {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
    good = [p for p in parts if p is not None]
    failed += len(parts) - len(good)
    if len(good) == len(parts):
        pd.concat(good).sort_values(["SID","ISO_TIME"]).round(3).to_csv(f"{OUT}/center_{y}.csv.gz", index=False)
        print(f"{y}: saved", flush=True)

if failed:
    print(failed, "runs failed. Run the cell again to get them.")
else:
    allf = pd.concat([pd.read_csv(f"{OUT}/center_{y}.csv.gz") for y in range(2016, 2023)])
    allf.to_csv("storm_centers.csv.gz", index=False)
    print("ALL DONE:", len(allf), "rows -> storm_centers.csv.gz (download it and send it to me)")
