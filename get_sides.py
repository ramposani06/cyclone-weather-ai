"""Side winds along the predicted paths, 2016-2022, all oceans (Step 92). Colab or Kaggle: !python -u get_sides.py
Makes global_sides.csv.gz. Safe to stop and run again: finished years are skipped."""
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
OUT = "sides_data"; os.makedirs(OUT, exist_ok=True)
YEARS = list(range(2016, 2023))

print("Loading storm list and predicted paths...", flush=True)
get = lambda name: pd.read_csv(REPO + name, parse_dates=["ISO_TIME"], keep_default_na=False, na_values=[""])   # "NA" is the Atlantic
s = get("global_follow.csv.gz")[["SID","ISO_TIME","BASIN"]]
s = s.merge(get("global_storms.csv.gz")[["SID","ISO_TIME","LAT","LON"]], on=["SID","ISO_TIME"], how="left")
p = get("path_old.csv.gz")
p = p.rename(columns={c: "pB_" + c[2:] for c in p.columns if c.startswith("p_")})
s = s.merge(p, on=["SID","ISO_TIME"], how="left")
for n in "B":                                                 # 36 and 60 h: half way between
    for k in ("lat", "lon"):
        for h, a, b in ((36, 24, 48), (60, 48, 72)):
            d = s[f"p{n}_{k}_{b}"] - s[f"p{n}_{k}_{a}"]
            if k == "lon": d = (d + 180) % 360 - 180
            s[f"p{n}_{k}_{h}"] = s[f"p{n}_{k}_{a}"] + d/2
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

def follow(g, lead0, need, U, V, Z, sign, path):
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
        sides(out, tag, t_idx, la, lo, U, V, Z)
        nu = (col("u850") + col("u700") + col("u500")) / 3
        nv = (col("v850") + col("v700") + col("v500")) / 3
        u, v = np.where(np.isfinite(nu), nu, u), np.where(np.isfinite(nv), nv, v)
        new_la = np.clip(la + v*12*3.6/111.2, -15, 75)
        lo = lo + u*12*3.6/(111.2*np.cos(np.radians((la + new_la)/2)))
        la, lo = new_la, (lo + 180) % 360 - 180
        if h < 72:                                   # use the predicted path where it exists
            pa, po = g[f"p{path}_lat_{h+12}"].values, g[f"p{path}_lon_{h+12}"].values     # already mirrored for the south
            ok = np.isfinite(pa) & np.isfinite(po)
            la, lo = np.where(ok, np.clip(pa, -15, 75), la), np.where(ok, (po + 180) % 360 - 180, lo)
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
            north = (g.LAT >= 0).values
            flip = lambda a: a[:, :, ::-1, :]
            south = (flip(U), -flip(V), flip(Z)) if (~north).any() else None
            result = []
            for path in "B":                                        # same weather, two paths
                parts = []
                if north.any():
                    parts.append(follow(g[north], lead0[north], need, U, V, Z, 1, path))
                if south:
                    parts.append(follow(g[~north], lead0[~north], need, *south, -1, path))
                result.append(pd.concat(parts).assign(PATH=path))
            return pd.concat(result)
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", init, str(err)[:150], flush=True); return None

print("Quick check on a few runs...", flush=True)
test = [one_run(i, g) for i, g in list(s[s.ISO_TIME.dt.month.isin([2, 9])].groupby("init"))[:8]]
test = [x for x in test if x is not None]
m = pd.concat(test).merge(get("global_pass2_all.csv.gz")[["SID","ISO_TIME","fc_lat_follow72","fc_lon_follow72"]], on=["SID","ISO_TIME"], suffixes=("", "_old")) if test else None
if m is None or len(m) < 5:
    raise SystemExit("The check could not run. Stop here and send me these lines.")
gap = (m.fc_lat_follow72 - m.fc_lat_follow72_old).abs().mean() + (m.fc_lon_follow72 - m.fc_lon_follow72_old).abs().mean()
seen = m.sd_north_su_here0.notna().mean()
print(f"{len(m)} points: path differs {gap:.3f} degrees, side values present {seen:.0%}", flush=True)
if not (gap < 0.05 and seen > 0.9):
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
    a.drop(columns="PATH").to_csv("global_sides.csv.gz", index=False, float_format="%.3f")
    print("ALL DONE:", len(a), "rows. Download global_sides.csv.gz and send it to me.")
