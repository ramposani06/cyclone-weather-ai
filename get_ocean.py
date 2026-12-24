"""Ocean heat around each Atlantic storm point, from Copernicus Marine GLORYS12 (1993 onward).
Needs a free account at marine.copernicus.eu. Kaggle or Colab:  %run get_ocean.py
Uses the ocean on the day BEFORE each storm time, so nothing comes from the future.
Safe to stop and run again."""
import os, sys, time, glob, shutil, subprocess, getpass
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "copernicusmarine"])
import numpy as np, pandas as pd, copernicusmarine
from concurrent.futures import ThreadPoolExecutor, as_completed

DATASET = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
COLS = ["ocean_sst", "ocean_t100", "ocean_d26", "ocean_heat"]

def profile_numbers(temp, depth, lats, lons, lat0, lon0):
    """temp: (depth, lat, lon) in C. Average of everything within 200 km of the storm."""
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    km = np.hypot((la - lat0)*111.2, (lo - lon0)*111.2*np.cos(np.radians(lat0)))
    sea = (km <= 200) & np.isfinite(temp[0])
    if sea.sum() < 20:
        return None
    col = temp[:, sea]                                   # depth x sea points
    top = np.concatenate([[0], (depth[1:] + depth[:-1]) / 2])
    bottom = np.concatenate([(depth[1:] + depth[:-1]) / 2, [depth[-1]]])
    dz = (bottom - top)[:, None]                         # thickness of each layer, m
    warm = np.cumprod(np.nan_to_num(col, nan=0) >= 26, axis=0)      # warm water from the top down
    d26 = (warm * dz).sum(axis=0)
    heat = (np.where(warm > 0, col - 26, 0) * dz).sum(axis=0) * 1025 * 3985 / 1e7   # kJ per cm2
    d100 = np.clip(np.minimum(bottom, 100) - top, 0, None)[:, None] * np.isfinite(col)
    t100 = np.nansum(col * d100, axis=0) / d100.sum(axis=0)
    return dict(zip(COLS, [col[0].mean(), t100.mean(), d26.mean(), heat.mean()]))

def main():
    args = sys.argv[1:]
    first, last = (int(args[0]), int(args[1])) if len(args) >= 2 else (1993, 2025)
    kaggle = os.path.exists("/kaggle/working")
    if kaggle:
        out_dir = "/kaggle/working"
        for f in glob.glob("/kaggle/input/**/ocean_*.csv.gz", recursive=True):
            shutil.copy(f, out_dir)
    else:
        from google.colab import drive, files
        drive.mount("/content/drive")
        out_dir = "/content/drive/MyDrive/weather_ai/ocean"
    os.makedirs(out_dir, exist_ok=True)

    s = pd.read_csv(REPO + "storms_NA_clean.csv.gz", usecols=["SID","ISO_TIME","LAT","LON"], parse_dates=["ISO_TIME"])
    s = s[s.ISO_TIME.dt.year.between(max(first, 1993), last) & s.ISO_TIME.dt.hour.isin([0,6,12,18]) & (s.ISO_TIME.dt.minute == 0)]

    user = password = None
    try:   # Colab Secrets (key icon), so a queued cell does not wait for typing
        from google.colab import userdata
        user, password = userdata.get("COPERNICUS_USER").strip(), userdata.get("COPERNICUS_PASSWORD")
        print("Using the login saved in Colab Secrets", flush=True)
    except Exception:
        print("Log in to Copernicus Marine (typing stays hidden):", flush=True)
        user = input("Username: ").strip()
        password = getpass.getpass("Password: ")
    ds = copernicusmarine.open_dataset(dataset_id=DATASET, variables=["thetao"], maximum_depth=320,
                                       chunk_size_limit=0,   # no dask: its task lists ran a Kaggle notebook out of memory
                                       username=user, password=password)
    t = ds["thetao"]
    end = pd.Timestamp(ds["time"].values.max())
    print("Login worked. Ocean data goes up to", end.date(), flush=True)

    def one(r):
        day = r.ISO_TIME.normalize() - pd.Timedelta(days=1)
        if day > end:
            return {"SID": r.SID, "ISO_TIME": r.ISO_TIME}, None
        half = 2.0 / np.cos(np.radians(r.LAT))
        for attempt in range(3):
            try:
                box = t.sel(time=np.datetime64(day, "ns"), method="nearest").sel(
                    latitude=slice(r.LAT - 2, r.LAT + 2), longitude=slice(r.LON - half, r.LON + half))
                n = profile_numbers(np.asarray(box.values), np.asarray(box["depth"].values),
                                    np.asarray(box["latitude"].values), np.asarray(box["longitude"].values), r.LAT, r.LON)
                return {"SID": r.SID, "ISO_TIME": r.ISO_TIME, **(n or {})}, None
            except Exception as e:
                err = e; time.sleep(3*(attempt+1))
        return None, str(err)[:150]

    def saved(y):
        f = f"{out_dir}/ocean_{y}.csv.gz"
        return pd.read_csv(f, parse_dates=["ISO_TIME"]) if os.path.exists(f) else None

    plan = {}
    for y in sorted(s.ISO_TIME.dt.year.unique(), reverse=True):
        g, old = s[s.ISO_TIME.dt.year == y], saved(y)
        if old is not None:
            have = pd.MultiIndex.from_frame(old[["SID","ISO_TIME"]])
            g = g[~pd.MultiIndex.from_frame(g[["SID","ISO_TIME"]]).isin(have)]
        if len(g):
            plan[y] = g
    total, done, failed, T0, shown = sum(map(len, plan.values())), 0, 0, time.time(), False
    print(f"{total} storm points to read (first time update after 5 points)", flush=True)
    with ThreadPoolExecutor(3) as ex:
        for y, g in plan.items():
            rows = []
            for f in as_completed([ex.submit(one, r) for r in g.itertuples()]):
                row, err = f.result(); done += 1
                if row is None:
                    failed += 1
                    if failed <= 5: print("  failed:", err, flush=True)
                    if failed >= 20 and not shown:
                        raise SystemExit("Nothing is downloading. Stop here and send this output.")
                else:
                    rows.append(row)
                    if not shown and "ocean_heat" in row:
                        shown = True
                        print("First result, to check it looks right:", {k: round(float(row[k]), 1) for k in COLS}, flush=True)
                if done in (5, 20, 50) or done % 100 == 0 or done == total:
                    used = (time.time()-T0)/60
                    print(f"{y} | {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
            if rows:
                df, old = pd.DataFrame(rows).reindex(columns=["SID","ISO_TIME"] + COLS), saved(y)
                if old is not None:
                    df = pd.concat([old, df])
                df.sort_values(["SID","ISO_TIME"]).to_csv(f"{out_dir}/ocean_{y}.csv.gz", index=False)
                print(f"{y}: saved", flush=True)
    parts = [p for p in (saved(y) for y in range(first, last+1)) if p is not None]
    if failed:
        print(failed, "points failed. Run again to get them.")
    name = f"ocean_{max(first,1993)}_{last}.csv.gz"
    path = os.path.join(out_dir, name) if kaggle else name
    allf = pd.concat(parts); allf.to_csv(path, index=False)
    print("ALL DONE:" if not failed else "PARTLY DONE:", len(allf), "rows ->", name)
    if not kaggle:
        files.download(path)

if __name__ == "__main__":
    main()
