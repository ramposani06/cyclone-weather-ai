"""2024-2025 forecast factors for Atlantic storms: straight path (as 1.7) and follow-the-wind (as 1.8/1.9).
These storms were never used by the forecast versions. Nothing in any model is changed by this.
Source: ECMWF IFS control forecast (member 0) from dynamical.org, averaged from 0.25 to 1.5 degrees.
Kaggle:  !pip install -q "dynamical-catalog>=1.0.0" "zarr>=3.2" "icechunk>=2.0" "gribberish>=1.7"
         %run get_new.py
Makes new_straight.csv.gz and new_follow.csv.gz. Safe to run again: downloaded forecast runs are kept."""
import os, sys, shutil, time, urllib.request
import numpy as np
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"

# replaces the old archive: same grid (1.5 degrees), same names of things
ADAPTER = '''
import dynamical_catalog
_ds = dynamical_catalog.open("ecmwf-ifs-ens-forecast-15-day-0-25-degree-virtual", group="pressure_level", chunks=None)
_slat, _slon = _ds.latitude.values, ((_ds.longitude.values + 180) % 360) - 180
LATS = np.arange(-9.0, 80.0, 1.5); LONS = np.arange(-129.0, 30.1, 1.5)
def _weights(target, source):          # average of the fine points inside each 1.5 degree cell
    gap = np.abs(source[None, :] - target[:, None])
    use = np.where(gap <= 0.75 + 1e-6)
    cols = np.unique(use[1]); gap = gap[:, cols]
    W = np.where(gap < 0.75 - 1e-6, 1.0, np.where(gap <= 0.75 + 1e-6, 0.5, 0.0))
    return cols, W / W.sum(1, keepdims=True)
_iy, _WY = _weights(LATS, _slat); _ix, _WX = _weights(LONS, _slon)
HOURS = np.arange(6, 85, 6)
_inits = _ds.init_time.values.astype("datetime64[ns]")
os.makedirs("new_cache", exist_ok=True)
def _fetch(init):
    path = f"new_cache/{init:%Y%m%d%H}.npz"
    if not os.path.exists(path):
        out = {}
        for key, name, k in (("U","wind_u",1.0), ("V","wind_v",1.0), ("Z","geopotential_height",9.80665)):
            a = _ds[name].sel(init_time=np.datetime64(init, "ns"), ensemble_member=0,
                              lead_time=HOURS.astype("timedelta64[h]").astype("timedelta64[ns]"),
                              pressure_level=gw.LEVELS).isel(latitude=_iy, longitude=_ix)
            a = a.transpose("lead_time","pressure_level","latitude","longitude").values
            out[key] = ((_WY @ a @ _WX.T) * k).astype("float32")
        np.savez(path + ".part.npz", **out); os.replace(path + ".part.npz", path)
    return np.load(path)
have = s.init.values.astype("datetime64[ns]")
ok = np.isin(have, _inits)
print(f"{(~ok).sum()} storm points have no forecast run in the archive and are left out", flush=True)
s = s[ok].reset_index(drop=True)
'''

def build(script):
    code = urllib.request.urlopen(REPO + script).read().decode()
    a, b = code.index("ds = xr.open_zarr"), code.index("def one_run")
    code = code[:a] + ADAPTER + "\n" + code[b:]
    a, b = code.index("            x = {v: ds[v]"), code.index("            U, V, Z = (x[v] for v in VARS)")
    code = code[:a] + ('            where = [int(np.where(HOURS == l)[0][0]) for l in need]\n'
                       '            f = _fetch(init)\n'
                       '            x = {v: f[k][where] for v, k in zip(VARS, "UVZ")}\n') + code[b:]
    lines = [l for l in code.split("\n") if not ("subprocess.run" in l and "pip" in l)
             and "where = [int(np.where(HOURS == l)[0][0]) for l in need]\n" not in l]
    code = "\n".join(lines)
    for old, new in (("between(2016, 2022)", "between(2024, 2025)"), ("range(2016, 2023)", "range(2024, 2026)"),
                     ('OUT = "forecast_data"', 'OUT = "new_straight_data"'), ('OUT = "follow_data"', 'OUT = "new_follow_data"'),
                     ("import numpy as np, pandas as pd, xarray as xr", "import numpy as np, pandas as pd")):
        code = code.replace(old, new)
    return code

def run(script, made, final):
    sys.argv = [script, "2024", "2025"]
    exec(compile(build(script), script, "exec"), {"__name__": "__main__"})
    shutil.copy(made, final)

print("PART 1 of 2: straight path (this part does the downloading)", flush=True)
run("get_forecast.py", "forecast_features.csv.gz", "new_straight.csv.gz")
print("\nPART 2 of 2: follow the wind (uses what part 1 downloaded)", flush=True)
run("get_follow.py", "forecast_follow_2024_2025.csv.gz", "new_follow.csv.gz")
print("\nBOTH DONE. Download new_straight.csv.gz and new_follow.csv.gz and send them to me.")
