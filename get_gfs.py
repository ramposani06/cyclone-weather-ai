"""2024-2025 Atlantic forecast factors from the US model (GFS), made exactly like get_new.py makes the ECMWF ones.
Kaggle (internet on):  !pip install -q "dynamical-catalog>=1.0.0" "zarr>=3.2" "icechunk>=2.0" "gribberish>=1.7"
                       %run get_gfs.py
Makes gfs_straight.csv.gz and gfs_follow.csv.gz. Safe to run again: downloaded forecast runs are kept."""
import urllib.request
import dynamical_catalog
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
NAME = "noaa-gfs-forecast-virtual"

d = dynamical_catalog.open(NAME, group="pressure_level", chunks=None)
need = ["wind_u", "wind_v", "geopotential_height"]
missing = [v for v in need if v not in d.data_vars]
if missing:
    raise SystemExit(f"Missing {missing}. Send me this list: {list(d.data_vars)}")
print("GFS archive has the variables. Levels:", d.pressure_level.values, flush=True)

code = urllib.request.urlopen(REPO + "get_new.py").read().decode()
for old, new in [
    ('"ecmwf-ifs-ens-forecast-15-day-0-25-degree-virtual"', f'"{NAME}"'),
    ("ensemble_member=0,", ""),
    ("new_cache", "gfs_cache"), ("new_straight", "gfs_straight"), ("new_follow", "gfs_follow"),
]:
    assert old in code, old
    code = code.replace(old, new)
exec(compile(code, "get_gfs", "exec"), {"__name__": "__main__"})
