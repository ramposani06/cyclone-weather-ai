"""All oceans, 2016-2022: forecast winds along a follow-the-wind path (Step 75). Kaggle or Colab: %run get_global.py
Makes global_storms.csv.gz and global_follow.csv.gz. Safe to stop and run again: finished years are skipped.
South of the equator everything is mirrored north-south, so the model sees all storms the same way."""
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
VARS = ["u_component_of_wind", "v_component_of_wind", "geopotential"]
AHEAD = [0, 12, 24, 36, 48, 60, 72]
KEEP = [f"{v}{p}" for p in gw.LEVELS for v in "uv"] + ["steer_u", "steer_v", "z500_gh", "z500_dx", "z500_dy"]
OUT = "global_data"; os.makedirs(OUT, exist_ok=True)
YEARS = list(range(2016, 2023))

print("Loading storm records for all oceans (a few minutes)...", flush=True)
URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
       "v04r01/access/csv/ibtracs.since1980.list.v04r01.csv")
t = pd.read_csv(URL, skiprows=[1], low_memory=False, keep_default_na=False,        # "NA" is the Atlantic, not missing
                usecols=["SID","ISO_TIME","BASIN","LAT","LON","USA_WIND","USA_PRES","DIST2LAND"])
t["ISO_TIME"] = pd.to_datetime(t.ISO_TIME)
for c in ["LAT","LON","USA_WIND","USA_PRES","DIST2LAND"]:
    t[c] = pd.to_numeric(t[c], errors="coerce")
t["LON"] = (t.LON + 180) % 360 - 180
t = t.dropna(subset=["LAT","LON"]).drop_duplicates(["SID","ISO_TIME"])
t = t[t.ISO_TIME.dt.year.between(2015, 2023)]
t.to_csv("global_storms.csv.gz", index=False)

before = t[["SID","ISO_TIME","LAT","LON"]].rename(columns={"LAT": "lat0", "LON": "lon0"})
before["ISO_TIME"] += pd.Timedelta(hours=12)
s = t.merge(before, on=["SID","ISO_TIME"], how="left")
s = s[s.ISO_TIME.dt.year.isin(YEARS) & s.ISO_TIME.dt.hour.isin([0,6,12,18]) & (s.ISO_TIME.dt.minute == 0)
      & s.USA_WIND.notna()].reset_index(drop=True)
s["init"] = (s.ISO_TIME - pd.Timedelta(hours=6)).dt.floor("12h")        # newest run at least 6 h old
print(f"{len(s)} storm points, {s.init.nunique()} forecast runs", flush=True)

print("Opening the forecast archive...", flush=True)
ds = xr.open_zarr(PATH, chunks=None, storage_options=dict(token="anon"), decode_timedelta=True)
lat, lon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
iy = np.argsort(lat); ix = np.argsort(lon)
LATS = lat[iy]; L = lon[ix]
assert np.allclose(LATS, -LATS[::-1]), "latitude grid is not symmetric"
left, right = np.where(L >= 140)[0], np.where(L <= -140)[0]             # repeat 40 degrees across the date line
LONS = np.concatenate([L[left] - 360, L, L[right] + 360])
wrap = lambda a: np.concatenate([a[..., left], a, a[..., right]], axis=-1)
td = ds.prediction_timedelta.values
HOURS = (td / np.timedelta64(1, "h") if np.issubdtype(td.dtype, np.timedelta64) else td.astype(float)).astype(int)

have = np.isin(s.init.values.astype("datetime64[ns]"), ds.time.values.astype("datetime64[ns]"))
print((~have).sum(), "storm points have no forecast run in the archive and are left out", flush=True)
s = s[have].reset_index(drop=True)

def follow(g, lead0, need, U, V, Z, sign):
    """g: storms of one hemisphere. U, V, Z are already mirrored for the south (sign = -1)."""
    R = np.full(U.shape, np.nan); blank = np.full((len(need), len(LATS), len(LONS)), np.nan)
    out = g[["SID","ISO_TIME","BASIN"]].reset_index(drop=True)
    out["run_age_h"], out["south"] = lead0, int(sign < 0)
    la, lo = sign*g.LAT.values.astype(float), g.LON.values.astype(float).copy()
    u, v = np.zeros(len(g)), np.zeros(len(g))
    for h in AHEAD:
        t_idx = np.array([need.index(l + h) for l in lead0])
        a = gw.compute_features(LATS, LONS, t_idx, la, lo, U, V, R, Z, blank, blank)
        col = lambda c: a[:, gw.FEATURE_NAMES.index(c)]
        if h:
            out[f"fc_lat_follow{h}"], out[f"fc_lon_follow{h}"] = la, lo     # mirrored latitude for the south
        tag = f"follow{h}" if h else "here0"
        for c in KEEP:
            out[f"fc_{c}_{tag}"] = col(c)
        nu = (col("u850") + col("u700") + col("u500")) / 3
        nv = (col("v850") + col("v700") + col("v500")) / 3
        u, v = np.where(np.isfinite(nu), nu, u), np.where(np.isfinite(nv), nv, v)
        new_la = np.clip(la + v*12*3.6/111.2, -15, 75)
        lo = lo + u*12*3.6/(111.2*np.cos(np.radians((la + new_la)/2)))
        la, lo = new_la, (lo + 180) % 360 - 180
    return out

def one_run(init, g):
    for attempt in range(3):
        try:
            lead0 = ((g.ISO_TIME - init) / pd.Timedelta(hours=1)).astype(int).values
            need = sorted({l + h for l in lead0 for h in AHEAD})
            where = [int(np.where(HOURS == l)[0][0]) for l in need]
            x = {v: ds[v].sel(time=np.datetime64(init, "ns")).isel(prediction_timedelta=where)
                        .sel(level=gw.LEVELS).isel(latitude=iy, longitude=ix)
                        .transpose("prediction_timedelta","level","latitude","longitude").values for v in VARS}
            U, V, Z = (wrap(x[v]) for v in VARS)
            parts, north = [], (g.LAT >= 0).values
            if north.any():
                parts.append(follow(g[north], lead0[north], need, U, V, Z, 1))
            if (~north).any():
                flip = lambda a: a[:, :, ::-1, :]
                parts.append(follow(g[~north], lead0[~north], need, flip(U), -flip(V), flip(Z), -1))
            return pd.concat(parts)
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", init, str(err)[:150], flush=True); return None

print("Quick check on a few runs...", flush=True)
test = [one_run(i, g) for i, g in list(s[s.ISO_TIME.dt.month.isin([2, 9])].groupby("init"))[:8]]
test = [x for x in test if x is not None]
if not test or pd.concat(test)["fc_steer_u_here0"].notna().mean() < 0.9:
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
    if len(good) == len(parts):
        pd.concat(good).sort_values(["SID","ISO_TIME"]).to_csv(f"{OUT}/follow_{y}.csv.gz", index=False)
        print(f"{y}: saved", flush=True)

if failed:
    print(failed, "runs failed. Run the cell again to get them.")
else:
    a = pd.concat([pd.read_csv(f"{OUT}/follow_{y}.csv.gz", keep_default_na=False, na_values=[""]) for y in YEARS])
    a.to_csv("global_follow.csv.gz", index=False)
    print("ALL DONE:", len(a), "rows. Download global_follow.csv.gz and global_storms.csv.gz and send both to me.")
