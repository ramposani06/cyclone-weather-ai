"""All oceans, 1980-2015: ERA5 winds read a second time along predicted paths (Step 84). Kaggle or Colab: %run get_old_pass2.py
Makes six global_oldpass2_*.csv.gz files. Safe to stop and run again: finished years are skipped."""
import os, sys, time, types, subprocess, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "zarr", "gcsfs", "xarray"])
import numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
code = urllib.request.urlopen(REPO + "get_weather.py").read().decode()
gw = types.ModuleType("gw")
exec(code[:code.index('if "ipykernel" in sys.modules')], gw.__dict__)

PATH = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
VARS = ["u_component_of_wind", "v_component_of_wind", "geopotential"]
AHEAD = [0, 12, 24, 36, 48, 60, 72]
KEEP = [f"{v}{p}" for p in gw.LEVELS for v in "uv"] + ["steer_u", "steer_v", "z500_gh", "z500_dx", "z500_dy"]
OUT = "global_oldpass2_data"; os.makedirs(OUT, exist_ok=True)
FIRST, LAST = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (1980, 2015)   # %run get_global_old.py 2004 2015
YEARS = list(range(FIRST, LAST + 1))
PARTS = [(a, a + 5) for a in range(1980, 2016, 6) if a >= FIRST and a + 5 <= LAST]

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
t = t[t.ISO_TIME.dt.year.between(1979, 2016)]
s = t[t.ISO_TIME.dt.year.isin(YEARS) & t.ISO_TIME.dt.hour.isin([0,6,12,18]) & (t.ISO_TIME.dt.minute == 0)
      & t.USA_WIND.notna()].reset_index(drop=True)
p = pd.read_csv(REPO + "path_old.csv.gz", parse_dates=["ISO_TIME"])
s = s.merge(p, on=["SID","ISO_TIME"], how="inner")
for k in ("lat", "lon"):                                     # 36 and 60 h: half way between
    for h, a, b in ((36, 24, 48), (60, 48, 72)):
        d = s[f"p_{k}_{b}"] - s[f"p_{k}_{a}"]
        if k == "lon": d = (d + 180) % 360 - 180
        s[f"p_{k}_{h}"] = s[f"p_{k}_{a}"] + d/2
print(f"{len(s)} storm points, {s.SID.nunique()} storms", flush=True)

print("Opening the ERA5 archive...", flush=True)
ds = xr.open_zarr(PATH, chunks=None, storage_options=dict(token="anon"))
lat, lon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
iy = np.argsort(lat); ix = np.argsort(lon)
LATS = lat[iy]; L = lon[ix]
assert np.allclose(LATS, -LATS[::-1]), "latitude grid is not symmetric"
left, right = np.where(L >= 140)[0], np.where(L <= -140)[0]             # repeat 40 degrees across the date line
LONS = np.concatenate([L[left] - 360, L, L[right] + 360])
wrap = lambda a: np.concatenate([a[..., left], a, a[..., right]], axis=-1)
def follow(g, pos, U, V, Z, sign):
    """g: storms of one hemisphere. U, V, Z are already mirrored for the south (sign = -1)."""
    R = np.broadcast_to(np.nan, U.shape); blank = np.broadcast_to(np.nan, (len(U), len(LATS), len(LONS)))
    out = g[["SID","ISO_TIME","BASIN"]].reset_index(drop=True)
    out["run_age_h"], out["south"] = 0, int(sign < 0)        # 0 marks rebuilt past weather (ERA5)
    la, lo = sign*g.LAT.values.astype(float), g.LON.values.astype(float).copy()
    u, v = np.zeros(len(g)), np.zeros(len(g))
    for h in AHEAD:
        t_idx = np.array([pos[t + pd.Timedelta(hours=h)] for t in g.ISO_TIME])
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
        if h < 72:                                   # use the predicted path where it exists
            pa, po = g[f"p_lat_{h+12}"].values, g[f"p_lon_{h+12}"].values      # already mirrored for the south
            ok = np.isfinite(pa) & np.isfinite(po)
            la, lo = np.where(ok, np.clip(pa, -15, 75), la), np.where(ok, (po + 180) % 360 - 180, lo)
    return out

POOL = ThreadPoolExecutor(12)
def one_time(t):
    """Winds and height at one valid time."""
    for attempt in range(4):
        try:
            when = np.datetime64(t, "ns")
            return [wrap(ds[v].sel(time=when).sel(level=gw.LEVELS).isel(latitude=iy, longitude=ix)
                         .transpose("level","latitude","longitude").values.astype("float32")) for v in VARS]
        except Exception as e:
            err = e; time.sleep(5*(attempt+1))
    raise RuntimeError(f"could not read {t}: {str(err)[:200]}")

def one_month(g):
    need = sorted({t + pd.Timedelta(hours=h) for t in g.ISO_TIME for h in AHEAD})
    pos = {t: i for i, t in enumerate(need)}
    got = list(POOL.map(one_time, need))
    U, V, Z = (np.stack([x[k] for x in got]) for k in range(3))
    parts, north = [], (g.LAT >= 0).values
    if north.any():
        parts.append(follow(g[north], pos, U, V, Z, 1))
    if (~north).any():
        flip = lambda a: a[:, :, ::-1, :]
        parts.append(follow(g[~north], pos, flip(U), -flip(V), flip(Z), -1))
    return pd.concat(parts)

print("Quick check on a few storm times...", flush=True)
test = one_month(s[s.ISO_TIME.dt.year == YEARS[0]].head(12))
if test["fc_steer_u_here0"].notna().mean() < 0.9 or not 4800 < test["fc_z500_gh_here0"].mean() < 6100:
    raise SystemExit("The check did not pass. Stop here and send me these lines.")
print("Check passed. Starting the full download.", flush=True)

years = [y for y in YEARS if not os.path.exists(f"{OUT}/follow_{y}.csv.gz")]
plan = {y: [g for _, g in s[s.ISO_TIME.dt.year == y].groupby(s.ISO_TIME.dt.month)] for y in years}
total, done, T0 = sum(map(len, plan.values())), 0, time.time()
for y, months in plan.items():
    parts = []
    for i, g in enumerate(months, 1):
        parts.append(one_month(g)); done += 1
        used = (time.time()-T0)/60
        print(f"{y}: month {i}/{len(months)} | total {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
    pd.concat(parts).sort_values(["SID","ISO_TIME"]).to_csv(f"{OUT}/follow_{y}.csv.gz", index=False, float_format="%.3f")
    print(f"{y}: saved", flush=True)

names = []
for a, b in PARTS:
    part = pd.concat([pd.read_csv(f"{OUT}/follow_{y}.csv.gz", keep_default_na=False, na_values=[""]) for y in range(a, b + 1)])
    names.append(f"global_oldpass2_{a}_{b}.csv.gz")
    part.to_csv(names[-1], index=False, float_format="%.3f")
    print(names[-1], len(part), "rows", f"{os.path.getsize(names[-1])/1e6:.0f} MB", flush=True)
print("ALL DONE. Download these files and send them all to me:", *names)
