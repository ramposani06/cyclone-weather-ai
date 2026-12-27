"""2024-2025 inputs from real-time storm positions, for CHANGELOG Step 65.
Kaggle (internet on):
  !pip install -q "dynamical-catalog>=1.0.0" "zarr>=3.2" "icechunk>=2.0" "gribberish>=1.7"
  !wget -q -O get_2024.py https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/get_2024.py
  %run get_2024.py
ECMWF IFS control forecast from dynamical.org. Makes rt_straight, rt_follow and rt_centers (.csv.gz)."""
import os, sys, shutil, urllib.request
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
get = lambda f: urllib.request.urlopen(REPO + f).read().decode()
RT = 'pd.read_csv(REPO + "rt_storms_2024_2025.csv.gz"'
BEST = 'pd.read_csv(REPO + "storms_NA_clean.csv.gz"'

def run(name, code):
    sys.argv = [name, "2024", "2025"]
    exec(compile(code, name, "exec"), {"__name__": "__main__"})

def winds():
    g = {"__name__": "getnew"}
    src = get("get_new.py")
    exec(src[:src.index('print("PART 1 of 2')], g)
    g["REPO"] = REPO
    for n, (script, made, final) in enumerate((("get_forecast.py", "forecast_features.csv.gz", "rt_straight.csv.gz"),
                                               ("get_follow.py", "forecast_follow_2024_2025.csv.gz", "rt_follow.csv.gz")), 1):
        print(f"\nPART {n} of 3", flush=True)
        code = g["build"](script)
        assert BEST in code
        code = code.replace(BEST, RT).replace('"new_straight_data"', '"rt_straight_data"').replace('"new_follow_data"', '"rt_follow_data"')
        run(script, code)
        shutil.copy(made, final)

SURFACE = '''import dynamical_catalog
ds = dynamical_catalog.open("ecmwf-ifs-ens-forecast-15-day-0-25-degree-virtual", chunks=None)
names = [v for v in ds.data_vars if "sea_level" in v]
if not names:
    raise SystemExit("No sea-level pressure found. Send me this list: " + str(list(ds.data_vars)))
PNAME = names[0]
print("Pressure field:", PNAME, flush=True)
lat, lon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
iy = np.where((lat >= -10) & (lat <= 80))[0]; iy = iy[np.argsort(lat[iy])]
ix = np.where((lon >= -130) & (lon <= 30))[0]; ix = ix[np.argsort(lon[ix])]
LATS, LONS = lat[iy], lon[ix]
HOURS = np.arange(0, 85, 6)
_inits = ds.init_time.values.astype("datetime64[ns]")
s = s[np.isin(s.init.values.astype("datetime64[ns]"), _inits)].reset_index(drop=True)

'''
READ = '''            F = ds[PNAME].sel(init_time=np.datetime64(init, "ns"), ensemble_member=0,
                              lead_time=np.array(need).astype("timedelta64[h]").astype("timedelta64[ns]"))
            F = F.isel(latitude=iy, longitude=ix).transpose("lead_time", "latitude", "longitude").values.astype("float64")
            if np.nanmedian(F) < 2000:
                F = F * 100
'''

def centers():
    print("\nPART 3 of 3: finding each storm in the pressure maps", flush=True)
    code = get("get_center.py")
    code = code.replace('s = ' + BEST, 's = ' + RT)
    code = code.replace('truth = s.set_index(["SID","ISO_TIME"])[["LAT","LON"]]',
                        'truth = ' + BEST + ', usecols=["SID","ISO_TIME","LAT","LON"], parse_dates=["ISO_TIME"]).drop_duplicates(["SID","ISO_TIME"]).set_index(["SID","ISO_TIME"])')
    code = code.replace("between(2016, 2022)", "between(2024, 2025)").replace("range(2016, 2023)", "range(2024, 2026)")
    code = code.replace('OUT = "center_data"', 'OUT = "rt_center_data"').replace('"storm_centers.csv.gz"', '"rt_centers.csv.gz"')
    code = code.replace("storm_centers.csv.gz (download", "rt_centers.csv.gz (download")
    a, b = code.index("ds = xr.open_zarr"), code.index("def km")
    code = code[:a] + SURFACE + code[b:]
    a, b = code.index('            F = (ds["mean_sea_level_pressure"]'), code.index("            smooth = [uniform_filter")
    code = code[:a] + READ + code[b:]
    code = "\n".join(l for l in code.split("\n") if not ("subprocess.run" in l and "pip" in l))
    run("get_center.py", code)

if __name__ == "__main__":
    winds()
    centers()
    print("\nALL THREE DONE. Send me rt_straight.csv.gz, rt_follow.csv.gz and rt_centers.csv.gz")
