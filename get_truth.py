"""The REAL winds (ERA5) for the 2019-2022 storm points, read the same way as the forecast winds (Step 102). Kaggle, internet on:
  !wget -q -O get_truth.py https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/get_truth.py
  !python -u get_truth.py
Makes truth_first.csv.gz, truth_pass2.csv.gz and truth_sides.csv.gz. Safe to stop and run again: finished years are skipped."""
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
OUT = "truth_data"; os.makedirs(OUT, exist_ok=True)
YEARS = [2019, 2020, 2021, 2022]

print("Loading storm points and paths...", flush=True)
get = lambda name: pd.read_csv(REPO + name, parse_dates=["ISO_TIME"], keep_default_na=False, na_values=[""])   # "NA" is the Atlantic
s = get("global_follow.csv.gz")[["SID","ISO_TIME","BASIN","run_age_h"]]
s = s.merge(get("global_storms.csv.gz")[["SID","ISO_TIME","LAT","LON"]].drop_duplicates(["SID","ISO_TIME"]), on=["SID","ISO_TIME"], how="left")
s = s.merge(get("path_old.csv.gz"), on=["SID","ISO_TIME"], how="left")
s = s[s.ISO_TIME.dt.year.isin(YEARS) & s.LAT.notna()].reset_index(drop=True)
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
SIDES = ["north", "south", "east", "west"]
def sides(out, tag, t_idx, la, lo, U, V, Z):
    """Average wind and height 300-900 km to each side of the point (la, lo)."""
    st_u = np.mean(U[:, [gw.LEVELS.index(p) for p in (500, 700, 850)]], axis=1)
    st_v = np.mean(V[:, [gw.LEVELS.index(p) for p in (500, 700, 850)]], axis=1)
    k2, k5 = gw.LEVELS.index(200), gw.LEVELS.index(500)
    names = ["su", "sv", "u200", "v200", "z500"]
    a = np.full((len(la), 4, 5), np.nan)
    for r in range(len(la)):
        if not (np.isfinite(la[r]) and np.isfinite(lo[r])): continue
        yy = np.where(np.abs(LATS - la[r]) <= 9.0)[0]
        xx = np.where(np.abs(LONS - lo[r]) <= 9.0/max(np.cos(np.radians(min(abs(la[r]) + 9, 80))), .17))[0]
        if not len(yy) or not len(xx): continue
        gy, gx = np.meshgrid(LATS[yy], LONS[xx], indexing="ij")
        d = gw.haversine_km(la[r], lo[r], gy, gx)
        ring = (d >= 300) & (d <= 900)
        north, east = (gy - la[r])*111.2, (gx - lo[r])*111.2*np.cos(np.radians(la[r]))
        ns = np.abs(north) >= np.abs(east)
        t, w = int(t_idx[r]), np.ix_(yy, xx)
        fields = (st_u[t][w], st_v[t][w], U[t, k2][w], V[t, k2][w], Z[t, k5][w]/9.80665)
        for i, m in enumerate((ring & ns & (north > 0), ring & ns & (north < 0), ring & ~ns & (east > 0), ring & ~ns & (east < 0))):
            if m.any():
                a[r, i] = [np.nanmean(f[m]) for f in fields]
    for i, side in enumerate(SIDES):
        for j, n in enumerate(names):
            out[f"sd_{side}_{n}_{tag}"] = a[:, i, j]

def follow(g, pos, U, V, Z, sign, kind):
    """kind: first = follow the wind; pass2 / sides = read along the predicted path (winds at the point / to its sides)."""
    R = np.broadcast_to(np.nan, U.shape); blank = np.broadcast_to(np.nan, (len(U), len(LATS), len(LONS)))
    out = g[["SID","ISO_TIME","BASIN"]].reset_index(drop=True)
    out["run_age_h"], out["south"] = g.run_age_h.values, int(sign < 0)
    la, lo = sign*g.LAT.values.astype(float), g.LON.values.astype(float).copy()
    u, v = np.zeros(len(g)), np.zeros(len(g))
    for h in AHEAD:
        t_idx = np.array([pos[t + pd.Timedelta(hours=h)] for t in g.ISO_TIME])
        a = gw.compute_features(LATS, LONS, t_idx, la, lo, U, V, R, Z, blank, blank)
        col = lambda c: a[:, gw.FEATURE_NAMES.index(c)]
        if h:
            out[f"fc_lat_follow{h}"], out[f"fc_lon_follow{h}"] = la, lo     # mirrored latitude for the south
        tag = f"follow{h}" if h else "here0"
        if kind == "sides":
            sides(out, tag, t_idx, la, lo, U, V, Z)
        else:
            for c in KEEP:
                out[f"fc_{c}_{tag}"] = col(c)
        nu = (col("u850") + col("u700") + col("u500")) / 3
        nv = (col("v850") + col("v700") + col("v500")) / 3
        u, v = np.where(np.isfinite(nu), nu, u), np.where(np.isfinite(nv), nv, v)
        new_la = np.clip(la + v*12*3.6/111.2, -15, 75)
        lo = lo + u*12*3.6/(111.2*np.cos(np.radians((la + new_la)/2)))
        la, lo = new_la, (lo + 180) % 360 - 180
        if kind != "first" and h < 72:
            pa, po = g[f"p_lat_{h+12}"].values, g[f"p_lon_{h+12}"].values     # already mirrored for the south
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

KINDS = ["first", "pass2", "sides"]
def one_month(g):
    need = sorted({t + pd.Timedelta(hours=h) for t in g.ISO_TIME for h in AHEAD})
    pos = {t: i for i, t in enumerate(need)}
    got = list(POOL.map(one_time, need))
    U, V, Z = (np.stack([x[k] for x in got]) for k in range(3))
    north = (g.LAT >= 0).values
    flip = lambda a: a[:, :, ::-1, :]
    south = (flip(U), -flip(V), flip(Z))
    result = {}
    for kind in KINDS:
        parts = []
        if north.any(): parts.append(follow(g[north], pos, U, V, Z, 1, kind))
        if (~north).any(): parts.append(follow(g[~north], pos, *south, -1, kind))
        result[kind] = pd.concat(parts)
    return result

print("Quick check on a few storm times...", flush=True)
test = one_month(s[s.ISO_TIME.dt.month == 9].head(40))
ref = get("global_follow.csv.gz")[["SID","ISO_TIME","fc_steer_u_here0"]]
m = test["first"].merge(ref, on=["SID","ISO_TIME"], suffixes=("", "_fc"))
match = np.corrcoef(m.fc_steer_u_here0, m.fc_steer_u_here0_fc)[0, 1]
z, seen = test["first"].fc_z500_gh_here0.mean(), test["sides"].sd_north_su_here0.notna().mean()
print(f"real vs forecast wind match {match:.2f}, height {z:.0f}, side values present {seen:.0%}", flush=True)
if not (match > 0.9 and 4800 < z < 6100 and seen > 0.9):
    raise SystemExit("The check did not pass. Stop here and send me these lines.")
print("Check passed. Starting the full download.", flush=True)

file = lambda kind, y: f"{OUT}/{kind}_{y}.csv.gz"
plan = {y: [g for _, g in s[s.ISO_TIME.dt.year == y].groupby(s.ISO_TIME.dt.month)]
        for y in YEARS if not all(os.path.exists(file(k, y)) for k in KINDS)}
total, done, T0 = sum(map(len, plan.values())), 0, time.time()
for y, months in plan.items():
    parts = []
    for i, g in enumerate(months, 1):
        parts.append(one_month(g)); done += 1
        used = (time.time()-T0)/60
        print(f"{y}: month {i}/{len(months)} | total {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
    for k in KINDS:
        pd.concat([p[k] for p in parts]).sort_values(["SID","ISO_TIME"]).to_csv(file(k, y), index=False, float_format="%.3f")
    print(f"{y}: saved", flush=True)

for k in KINDS:
    a = pd.concat([pd.read_csv(file(k, y), keep_default_na=False, na_values=[""]) for y in YEARS])
    a.to_csv(f"truth_{k}.csv.gz", index=False, float_format="%.3f")
    print(f"truth_{k}.csv.gz", len(a), "rows", f"{os.path.getsize(f'truth_{k}.csv.gz')/1e6:.0f} MB", flush=True)
print("ALL DONE. Download truth_first.csv.gz, truth_pass2.csv.gz and truth_sides.csv.gz and send all three to me.")
