"""Weather factors for another ocean, to test the Atlantic model there.
Colab:  %run get_region.py NI 2019 2025      (NI = North Indian, EP = East Pacific, WP = West Pacific,
        SI = South Indian, SP = South Pacific)
Safe to stop and run again: finished years are skipped. Each region uses storm points from its own hemisphere."""
import os, sys, time, types, subprocess, zipfile, urllib.request
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "zarr", "gcsfs", "xarray"])
import numpy as np, pandas as pd, xarray as xr
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
code = urllib.request.urlopen(REPO + "get_weather.py").read().decode()
gw = types.ModuleType("gw")       # same formulas as the Atlantic data
exec(code[:code.index('if "ipykernel" in sys.modules')], gw.__dict__)   # leave out its auto-start
src = urllib.request.urlopen(REPO + "get_wind.py").read().decode()
W = {"np": np}                    # take only the wind formulas, not its download part
exec(src[src.index("PLEV = ["):src.index('COLS = [f"')], W)

BOXES = {"NI": (-10, 50, 30, 120), "EP": (-10, 60, -180, -60), "WP": (-10, 60, 90, 200),
         "SI": (-60, 10, 20, 135), "SP": (-60, 10, 135, 240)}   # past 180 = longitude counted 0-360   # south, north, west, east
args = sys.argv[1:]
REGION = args[0].upper() if args else "NI"
FIRST, LAST = (int(args[1]), int(args[2])) if len(args) >= 3 else (2019, 2025)
south, north, west, east = BOXES[REGION]

from google.colab import drive, files
drive.mount("/content/drive")
OUT = f"/content/drive/MyDrive/weather_ai/region_{REGION}"; os.makedirs(OUT, exist_ok=True)

print("Downloading storm list from NOAA...", flush=True)
url = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
       f"v04r01/access/csv/ibtracs.{REGION}.list.v04r01.csv")
tracks = pd.read_csv(url, skiprows=[1], low_memory=False,
                     usecols=["SID","NAME","ISO_TIME","LAT","LON","USA_WIND","USA_PRES","DIST2LAND"])
tracks["ISO_TIME"] = pd.to_datetime(tracks["ISO_TIME"])
for c in ["LAT","LON","USA_WIND","USA_PRES","DIST2LAND"]:
    tracks[c] = pd.to_numeric(tracks[c], errors="coerce")
tracks = tracks.drop_duplicates(["SID","ISO_TIME"])
tracks.to_csv(f"{OUT}/tracks_{REGION}.csv.gz", index=False)

t = tracks.ISO_TIME
s = tracks[t.dt.year.between(FIRST, LAST) & t.dt.hour.isin([0,6,12,18]) & (t.dt.minute == 0)
           & ((tracks.LAT <= 0) if REGION in ("SI","SP") else (tracks.LAT >= 0)) & tracks.USA_WIND.notna()].reset_index(drop=True)
if east > 180:
    s["LON"] = s.LON % 360        # so storms can cross the date line
else:
    s["LON"] = (s.LON + 180) % 360 - 180   # some storm records use 0-360
print(f"{REGION} {FIRST}-{LAST}: {len(s)} storm points, {s.ISO_TIME.nunique()} time steps", flush=True)

ds = xr.open_zarr(gw.ARCO_PATH, chunks=None, storage_options=dict(token="anon"))
lat, lon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
if east > 180:
    lon = ds.longitude.values % 360
iy = np.where((lat >= south) & (lat <= north) & np.isclose(lat % 1, 0))[0]; iy = iy[np.argsort(lat[iy])]
ix = np.where((lon >= west) & (lon <= east) & np.isclose(lon % 1, 0))[0]; ix = ix[np.argsort(lon[ix])]
LATS, LONS = lat[iy], lon[ix]
WCOLS = [f"{n}_{z}" for n in ["vort850","vort700","w700","w500","w300","shear_mid"] for z in ("disc","ring")]

def one_step(when, g):
    for attempt in range(3):
        try:
            U, V, R, Z, SST, MSL = gw.read_step(ds, iy, ix, when)
            a = gw.compute_features(LATS, LONS, np.zeros(len(g), dtype=int), g.LAT.values, g.LON.values,
                                    U[None], V[None], R[None], Z[None], SST[None], MSL[None])
            x = {v: ds[v].sel(time=np.datetime64(when, "ns")).sel(level=W["PLEV"]).isel(latitude=iy, longitude=ix)
                        .transpose("level","latitude","longitude").values for v in W["UP"]}
            b = pd.DataFrame(W["features"](x, LATS, LONS, g.LAT.values, g.LON.values))
            key = g[["SID","ISO_TIME"]].reset_index(drop=True)
            return pd.concat([key, pd.DataFrame(a, columns=gw.FEATURE_NAMES), b.reindex(columns=WCOLS)], axis=1)
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", when, str(err)[:120]); return None

def saved(y):
    f = f"{OUT}/features_{y}.csv.gz"
    return pd.read_csv(f, parse_dates=["ISO_TIME"]) if os.path.exists(f) else None

plan = {}
for y in range(FIRST, LAST+1):
    g, old = s[s.ISO_TIME.dt.year == y], saved(y)
    if old is not None:
        g = g[~g.ISO_TIME.isin(old.ISO_TIME)]
    if len(g):
        plan[y] = list(g.groupby("ISO_TIME"))
total, done, failed, T0 = sum(map(len, plan.values())), 0, 0, time.time()
for y, groups in plan.items():
    parts = []
    with ThreadPoolExecutor(6) as ex:
        for i, f in enumerate(as_completed([ex.submit(one_step, w, g) for w, g in groups]), 1):
            parts.append(f.result()); done += 1
            if i % 20 == 0 or i == len(groups):
                used = (time.time()-T0)/60
                print(f"{y}: {i}/{len(groups)} | total {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
    good = [p for p in parts if p is not None]
    failed += len(parts) - len(good)
    if good:
        df = pd.concat(good + ([saved(y)] if saved(y) is not None else []))
        df.sort_values(["SID","ISO_TIME"]).to_csv(f"{OUT}/features_{y}.csv.gz", index=False)
        print(f"{y}: saved", flush=True)

if failed:
    print(failed, "time steps failed. Run again to get them.")
else:
    allf = pd.concat([saved(y) for y in range(FIRST, LAST+1) if saved(y) is not None])
    name = f"region_{REGION}_{FIRST}_{LAST}.zip"
    allf.to_csv("features.csv.gz", index=False)
    with zipfile.ZipFile(name, "w") as z:
        z.write("features.csv.gz"); z.write(f"{OUT}/tracks_{REGION}.csv.gz", "tracks.csv.gz")
    print("ALL DONE:", len(allf), "rows ->", name)
    files.download(name)
