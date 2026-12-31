"""ECMWF ensemble (50 forecasts) wind-following paths for 2018-2022 storms, all oceans (Step 97). Kaggle, internet on:
  !pip install -q zarr gcsfs xarray
  !wget -q -O get_ens.py https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/get_ens.py
  !python -u get_ens.py
Makes ens_2018.csv.gz ... ens_2022.csv.gz, one after each year. Stops by itself after 11 hours and keeps the finished years."""
import os, sys, time, resource, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
PATH = "gs://weatherbench2/datasets/ifs_ens/2018-2022-240x121_equiangular_with_poles_conservative.zarr"
READ = dict(keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])     # "NA" is the Atlantic, not missing
LEVELS, AHEAD = [500, 700, 850], [12, 24, 36, 48, 60, 72]
HOURS = np.arange(6, 73, 6)
YEARS = [int(a) for a in sys.argv[1:]] or [2022, 2021, 2020, 2019, 2018]
START = time.time()

print("Loading the storm points...", flush=True)
s = pd.read_csv(REPO + "global_follow.csv.gz", usecols=["SID","ISO_TIME","BASIN","run_age_h","south","fc_lat_follow24","fc_lon_follow24"], **READ)
pos = pd.read_csv(REPO + "global_storms.csv.gz", usecols=["SID","ISO_TIME","LAT","LON"], **READ).drop_duplicates(["SID","ISO_TIME"])
s = s.merge(pos, on=["SID","ISO_TIME"], how="inner")
s = s[s.ISO_TIME.dt.year.isin(YEARS)].reset_index(drop=True)
s["init"] = s.ISO_TIME - pd.to_timedelta(s.run_age_h, unit="h")
print(f"{len(s)} storm points, {s.init.nunique()} forecast runs", flush=True)

print("Opening the ensemble archive...", flush=True)
ds = xr.open_zarr(PATH, chunks=None, storage_options=dict(token="anon"))
member = [d for d in ds["u_component_of_wind"].dims if d in ("number", "realization", "member")][0]
lat, lon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
iy, ix = np.argsort(lat), np.argsort(lon)
LATS, LONS = lat[iy], lon[ix]
assert np.allclose(LATS, -LATS[::-1]), "latitude grid is not symmetric"
have = set(ds.time.values.astype("datetime64[ns]"))
ok = np.array([np.datetime64(i, "ns") in have for i in s.init])
print(f"{(~ok).sum()} storm points have no run in the archive and are left out", flush=True)
s = s[ok].reset_index(drop=True)

def read(init):
    """Mean 500-850 hPa wind: arrays (member, hours, lat, lon), sorted south to north and -180 to 180."""
    out = []
    for name in ("u_component_of_wind", "v_component_of_wind"):
        a = ds[name].sel(time=np.datetime64(init, "ns"), level=LEVELS,
                         prediction_timedelta=HOURS.astype("timedelta64[h]").astype("timedelta64[ns]"))
        a = a.transpose(member, "prediction_timedelta", "level", "latitude", "longitude").values
        out.append(a.mean(axis=2)[..., iy, :][..., ix].astype("float32"))
    return out

def haversine(la1, lo1, la2, lo2):
    p1, p2 = np.radians(la1), np.radians(la2)
    h = np.sin((p2-p1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lo2-lo1)/2)**2
    return 12742*np.arcsin(np.sqrt(np.clip(h, 0, 1)))

def disc(F, t, la, lo):
    """For each member: average of F[member, t] within 500 km of that member's point."""
    n = len(la)
    yy = np.where((LATS >= la.min() - 4.6) & (LATS <= la.max() + 4.6))[0]
    mid = (lo[0] + ((lo - lo[0] + 180) % 360 - 180).mean() + 180) % 360 - 180
    reach = np.abs((lo - mid + 180) % 360 - 180).max() + 4.6/np.cos(np.radians(min(np.abs(la).max() + 4.6, 82)))
    xx = np.where(np.abs((LONS - mid + 180) % 360 - 180) <= reach)[0]
    d = haversine(la[:, None, None], lo[:, None, None], LATS[yy][None, :, None], LONS[xx][None, None, :])
    f = F[:, t][:, yy][:, :, xx]
    m = (d <= 500) & np.isfinite(f)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m, f, 0).reshape(n, -1).sum(1) / m.reshape(n, -1).sum(1)

def follow(row, U, V):
    sign = -1.0 if row.south else 1.0
    if sign < 0:                                     # mirror the southern half, as in the other data
        U, V = U[:, :, ::-1, :], -V[:, :, ::-1, :]
    M = len(U)
    la0, lo0 = sign*row.LAT, (row.LON + 180) % 360 - 180
    la, lo = np.full(M, la0), np.full(M, lo0)
    u, v = np.zeros(M), np.zeros(M)
    out = dict(SID=row.SID, ISO_TIME=row.ISO_TIME, BASIN=row.BASIN, members=M)
    for h in AHEAD:
        t = int(np.searchsorted(HOURS, int(row.run_age_h) + h - 12))
        nu, nv = disc(U, t, la, lo), disc(V, t, la, lo)
        u, v = np.where(np.isfinite(nu), nu, u), np.where(np.isfinite(nv), nv, v)
        new_la = np.clip(la + v*12*3.6/111.2, -15, 75)
        lo = lo + u*12*3.6/(111.2*np.cos(np.radians((la + new_la)/2)))
        la, lo = new_la, (lo + 180) % 360 - 180
        east = ((lo - lo0 + 180) % 360 - 180)*111.2*np.cos(np.radians((la0 + la)/2))
        north = (la - la0)*111.2
        out.update({f"en_e{h}": east.mean(), f"en_n{h}": north.mean(), f"en_sde{h}": east.std(), f"en_sdn{h}": north.std(),
                    f"en_cov{h}": ((east - east.mean())*(north - north.mean())).mean(),
                    f"en_mede{h}": np.median(east), f"en_medn{h}": np.median(north)})
    return out

def one_run(item):
    init, g = item
    for attempt in range(3):
        try:
            U, V = read(init)
            return [follow(r, U, V) for r in g.itertuples()]
        except Exception as e:
            err = e; time.sleep(5*(attempt+1))
    print("  failed:", init, str(err)[:200], flush=True); return None

def free_gb():
    try:
        return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1])/1e6
    except (OSError, StopIteration):
        return 16.0
peak_gb = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
print("How the archive is stored:", ds["u_component_of_wind"].encoding.get("chunks"), ds["u_component_of_wind"].dims, flush=True)
print("Quick check on 3 runs...", flush=True)
free, before = free_gb(), peak_gb()
some = list(s.groupby("init"))
some = [some[0], some[len(some)//2], some[-1]]
t0 = time.time()
rows = [r for item in some for r in (one_run(item) or [])]
secs = (time.time() - t0)/3
if not rows:
    raise SystemExit("Could not read the ensemble. Stop here and send me these lines.")
c = pd.DataFrame(rows).merge(s, on=["SID","ISO_TIME","BASIN"])
sign = np.where(c.south == 1, -1, 1)
east = ((c.fc_lon_follow24 - c.LON + 180) % 360 - 180)*111.2*np.cos(np.radians((sign*c.LAT + c.fc_lat_follow24)/2))
north = (c.fc_lat_follow24 - sign*c.LAT)*111.2
gap = np.median(np.hypot(c.en_e24 - east, c.en_n24 - north))
spread = np.median(np.hypot(c.en_sde24, c.en_sdn24))
print(f"{len(c)} points, {int(c.members.iloc[0])} members: 24 h ensemble mean is {gap:.0f} km from the old single path, spread {spread:.0f} km", flush=True)
if not (gap < 200 and spread > 1):
    raise SystemExit("The check did not pass. Stop here and send me these lines.")
runs = s.init.nunique()
need = max(peak_gb() - before, 1.0)                       # memory one run needed
WORKERS = int(np.clip(free*0.6/need, 1, 4))              # read only as many at once as fit
print(f"Memory: {free:.0f} GB free, one run used {need:.1f} GB, so {WORKERS} at a time.", flush=True)
print(f"Check passed. One run takes {secs:.0f} s on its own; {runs} runs: at most about {runs*secs/WORKERS/3600:.1f} hours.", flush=True)

T0, done, total, failed = time.time(), 0, runs, []
for year in YEARS:
    items = list(s[s.ISO_TIME.dt.year == year].groupby("init"))
    if not items or os.path.exists(f"ens_{year}.csv.gz"): continue
    got = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for a in range(0, len(items), 4*WORKERS):
            if time.time() - START > 11*3600:
                print(f"11 hours used. Stopping before {year} is finished; finished years are saved. Send me those files.", flush=True)
                sys.exit(0)
            part = list(pool.map(one_run, items[a:a+4*WORKERS]))
            got += [r for p in part if p for r in p]
            failed += [items[a+i][0] for i, p in enumerate(part) if p is None]
            done += len(part)
            used = (time.time() - T0)/60
            print(f"{year} | run {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
    pd.DataFrame(got).sort_values(["SID","ISO_TIME"]).to_csv(f"ens_{year}.csv.gz", index=False, float_format="%.1f")
    print(f"{year}: saved ens_{year}.csv.gz ({len(got)} rows)", flush=True)
print(f"ALL DONE. {len(failed)} runs failed. Download the ens_*.csv.gz files and send them to me.")
