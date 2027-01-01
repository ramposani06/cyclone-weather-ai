"""How the subtropical high and the mid-latitude troughs change in the forecast, 2016-2022, all oceans (Step 103). Kaggle, internet on:
  !wget -q -O get_ridge.py https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/get_ridge.py
  !python -u get_ridge.py
Makes ridge.csv.gz. Safe to stop and run again: finished years are skipped."""
import os, sys, time, subprocess, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "zarr", "gcsfs", "xarray"])
import numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
PATH = "gs://weatherbench2/datasets/hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr"
AHEAD = [0, 24, 48, 72]                       # forecast times, hours after the storm time
OUT = "ridge_data"; os.makedirs(OUT, exist_ok=True)
YEARS = list(range(2016, 2023))

print("Loading storm points...", flush=True)
get = lambda name: pd.read_csv(REPO + name, parse_dates=["ISO_TIME"], keep_default_na=False, na_values=[""])   # "NA" is the Atlantic
s = get("global_follow.csv.gz")[["SID","ISO_TIME","BASIN"]]
s = s.merge(get("global_storms.csv.gz")[["SID","ISO_TIME","LAT","LON"]].drop_duplicates(["SID","ISO_TIME"]), on=["SID","ISO_TIME"], how="left")
s = s[s.LAT.notna()].reset_index(drop=True)
s["init"] = (s.ISO_TIME - pd.Timedelta(hours=6)).dt.floor("12h")        # newest run at least 6 h old
print(f"{len(s)} storm points, {s.init.nunique()} forecast runs", flush=True)
print("Opening the forecast archive...", flush=True)
ds = xr.open_zarr(PATH, chunks=None, storage_options=dict(token="anon"), decode_timedelta=True)
lat, lon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
iy = np.argsort(lat); ix = np.argsort(lon)
LATS = lat[iy]; L = lon[ix]
assert np.allclose(LATS, -LATS[::-1]), "latitude grid is not symmetric"
td = ds.prediction_timedelta.values
HOURS = (td / np.timedelta64(1, "h") if np.issubdtype(td.dtype, np.timedelta64) else td.astype(float)).astype(int)

have = np.isin(s.init.values.astype("datetime64[ns]"), ds.time.values.astype("datetime64[ns]"))
print((~have).sum(), "storm points have no forecast run in the archive and are left out", flush=True)
s = s[have].reset_index(drop=True)


# The windows stay where the storm STARTED, so a change over time is a change in the weather, not storm movement.
def window(field, i, j, dlat, dlon):
    """field (lat, lon) south to north; i, j: the storm's grid row and column; dlat, dlon: ranges in degrees."""
    rows = np.arange(i + int(round(dlat[0]/1.5)), i + int(round(dlat[1]/1.5)) + 1)
    rows = np.unique(np.clip(rows, 0, len(LATS) - 2))
    cols = (j + np.arange(int(round(dlon[0]/1.5)), int(round(dlon[1]/1.5)) + 1)) % len(L)
    return field[np.ix_(rows, cols)], rows, cols

def measure(z, u200, i, j):
    m = {}
    for name, dlat, dlon in (("r_north", (5, 20), (-15, 15)), ("r_nw", (5, 20), (-45, -15)), ("r_ne", (5, 20), (15, 45)),
                             ("t_mid", (20, 35), (-15, 15)), ("t_west", (15, 35), (-51, -15))):
        m[name] = float(window(z, i, j, dlat, dlon)[0].mean())
    m["t_jet"] = float(window(u200, i, j, (15, 35), (-30, 30))[0].mean())
    # the high: centre of the highest heights around and on the pole side of the storm
    a, rows, cols = window(z, i, j, (-6, 30), (-60, 60))
    top = a >= np.quantile(a, 0.95)
    yy, xx = np.nonzero(top)
    m["r_high_dlat"] = float((rows[yy] - i).mean()*1.5)
    m["r_high_dlon"] = float((xx.mean() - (a.shape[1] - 1)/2)*1.5)
    m["r_high_z"] = float(a[top].mean())
    # the trough: where the mid-latitude band dips lowest, compared with the band around it
    wide = window(z, i, j, (10, 30), (-90, 90))[0].mean(axis=0)
    dip = wide - wide.mean()
    lons = np.arange(-60, 61)*1.5
    part = dip[30:91]                          # -45 to +45 degrees from the storm
    k = int(np.argmin(part))
    m["t_dip_dlon"], m["t_dip_depth"] = float(-45 + 1.5*k), float(part[k])
    return m

def one_run(init, g):
    for attempt in range(3):
        try:
            lead0 = ((g.ISO_TIME - init) / pd.Timedelta(hours=1)).astype(int).values
            need = sorted({int(l) + h for l in lead0 for h in AHEAD})
            where = [int(np.where(HOURS == l)[0][0]) for l in need]
            def grab(v, level):
                return (ds[v].sel(time=np.datetime64(init, "ns")).isel(prediction_timedelta=where).sel(level=level)
                          .isel(latitude=iy, longitude=ix).transpose("prediction_timedelta","latitude","longitude").values)
            Z, U = grab("geopotential", 500)/9.80665, grab("u_component_of_wind", 200)
            rows = []
            for r, l0 in zip(g.itertuples(), lead0):
                south = r.LAT < 0
                la = abs(r.LAT)
                i, j = int(np.argmin(np.abs(LATS - la))), int(np.argmin(np.abs((L - r.LON + 180) % 360 - 180)))
                row = {"SID": r.SID, "ISO_TIME": r.ISO_TIME, "BASIN": r.BASIN}
                for h in AHEAD:
                    t = need.index(int(l0) + h)
                    z, u = (Z[t][::-1], U[t][::-1]) if south else (Z[t], U[t])      # south of the equator is mirrored
                    row.update({f"{k}_{h}": v for k, v in measure(z, u, i, j).items()})
                rows.append(row)
            return pd.DataFrame(rows)
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", init, str(err)[:150], flush=True); return None

print("Quick check on a few runs...", flush=True)
test = [one_run(i, g) for i, g in list(s[s.ISO_TIME.dt.month.isin([2, 9])].groupby("init"))[:8]]
test = [x for x in test if x is not None]
if not test:
    raise SystemExit("The check could not run. Stop here and send me these lines.")
t = pd.concat(test)
print(f"height north of storm {t.r_north_0.mean():.0f}, high centre {t.r_high_z_0.mean():.0f}, jet {t.t_jet_0.mean():.1f} m/s, dip {t.t_dip_depth_0.mean():.0f} m", flush=True)
if not (5200 < t.r_north_0.mean() < 6100 and t.t_dip_depth_0.mean() < 0 and t.isna().sum().sum() == 0):
    raise SystemExit("The check did not pass. Stop here and send me these lines.")
print("Check passed. Starting the full download.", flush=True)

years = [y for y in YEARS if not os.path.exists(f"{OUT}/ridge_{y}.csv.gz")]
plan = {y: list(s[s.ISO_TIME.dt.year == y].groupby("init")) for y in years}
total, done, failed, T0 = sum(map(len, plan.values())), 0, 0, time.time()
for y, groups in plan.items():
    parts = []
    with ThreadPoolExecutor(4) as ex:
        for i, f in enumerate(as_completed([ex.submit(one_run, w, g) for w, g in groups]), 1):
            parts.append(f.result()); done += 1
            if i % 20 == 0 or i == len(groups):
                used = (time.time()-T0)/60
                print(f"{y}: {i}/{len(groups)} | total {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
    good = [p for p in parts if p is not None]
    failed += len(parts) - len(good)
    if len(good) == len(parts):
        pd.concat(good).sort_values(["SID","ISO_TIME"]).to_csv(f"{OUT}/ridge_{y}.csv.gz", index=False, float_format="%.2f")
        print(f"{y}: saved", flush=True)

if failed:
    print(failed, "runs failed. Run the cell again to get them.")
else:
    a = pd.concat([pd.read_csv(f"{OUT}/ridge_{y}.csv.gz", keep_default_na=False, na_values=[""]) for y in YEARS])
    a.to_csv("ridge.csv.gz", index=False, float_format="%.2f")
    print("ALL DONE:", len(a), "rows. Download ridge.csv.gz and send it to me.")
