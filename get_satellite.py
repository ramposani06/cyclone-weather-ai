"""Satellite (infrared cloud-top temperature) factors around each Atlantic storm point.
Source: NOAA GridSat-B1 on AWS (free, no account), 1980 to now.
Kaggle or Colab:  %run get_satellite.py             (all years, newest first; safe to stop and run again)
        %run get_satellite.py 2019 2025   (only some years)"""
import os, sys, time, socket, subprocess, tempfile, urllib.request
socket.setdefaulttimeout(120)      # never hang on one download
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "netCDF4"])
import glob, shutil
import numpy as np, pandas as pd, netCDF4
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = "https://noaa-cdr-gridsat-b1-pds.s3.amazonaws.com/data/{y}/GRIDSAT-B1.{t:%Y.%m.%d.%H}.v02r01.nc"
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"

def features(img, lats, lons, lat0, lon0):
    """img: brightness temperature (K), rows = lats, cols = lons. Returns numbers and a small picture."""
    iy = np.where(np.abs(lats - lat0) <= 5)[0]
    dlon = (lons - lon0 + 180) % 360 - 180
    ix = np.where(np.abs(dlon) <= 5/np.cos(np.radians(lat0)))[0]
    ix = ix[np.argsort(dlon[ix])]
    a = img[np.ix_(iy, ix)]
    y = (lats[iy] - lat0)[:, None] * 111.2
    x = dlon[ix][None, :] * 111.2 * np.cos(np.radians(lat0))
    y, x = np.broadcast_arrays(y, x)
    km, angle = np.hypot(x, y), np.degrees(np.arctan2(x, y)) % 360
    out = {}
    for name, lo, hi in (("centre", 0, 50), ("core", 0, 100), ("inner", 100, 200), ("outer", 200, 500)):
        v = a[(km >= lo) & (km < hi)]; v = v[np.isfinite(v)]
        if v.size < 5:
            continue
        out[f"ir_mean_{name}"] = v.mean()
        out[f"ir_min_{name}"] = v.min()
        out[f"ir_std_{name}"] = v.std()
        out[f"cold50_{name}"] = (v < 223.15).mean()   # share of cloud tops colder than -50 C
        out[f"cold70_{name}"] = (v < 203.15).mean()   # very tall storm clouds, colder than -70 C
    sect = [a[(km < 200) & (angle >= s) & (angle < s + 45) & np.isfinite(a)] for s in range(0, 360, 45)]
    if all(s.size for s in sect):                      # 0 = same all round (well organised)
        out["ir_lopsided"] = np.std([s.mean() for s in sect])
    # small picture of the storm, 64 x 64, saved for later
    ry = np.linspace(0, a.shape[0]-1, 64).astype(int); rx = np.linspace(0, a.shape[1]-1, 64).astype(int)
    pic = np.nan_to_num(a[np.ix_(ry, rx)], nan=310.0)
    return out, np.clip((pic - 170) * 255 / 140, 0, 255).astype("uint8")

def download(when, folder):
    path = os.path.join(folder, f"{when:%Y%m%d%H}.nc")
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(URL.format(y=when.year, t=when), path)
            return when, path, None
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    return when, None, str(err)[:120]

def read(path):
    """Unpack the numbers ourselves: the automatic masking can blank out the whole picture."""
    with netCDF4.Dataset(path) as ds:
        v = ds["irwin_cdr"]
        v.set_auto_maskandscale(False)
        raw = np.asarray(v[0])
        att = {k: v.getncattr(k) for k in v.ncattrs()}
        img = raw.astype("float32") * np.float32(att.get("scale_factor", 1)) + np.float32(att.get("add_offset", 0))
        for k in ("_FillValue", "missing_value"):
            if k in att:
                img[raw == att[k]] = np.nan
        img[(img < 140) | (img > 375)] = np.nan          # not a real temperature
        if not np.isfinite(img).any():
            raise ValueError(f"empty picture; file says {att}")
        return img, np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:])

def main():
    args = sys.argv[1:]
    first, last = (int(args[0]), int(args[1])) if len(args) >= 2 else (1980, 2025)
    kaggle = os.path.exists("/kaggle/working")
    if kaggle:
        out_dir, limit = "/kaggle/working", 11.3*3600      # stop before Kaggle's 12-hour limit
        for f in glob.glob("/kaggle/input/**/sat_*.csv.gz", recursive=True):   # years from an earlier run
            shutil.copy(f, out_dir)
    else:
        from google.colab import drive, files
        drive.mount("/content/drive")
        out_dir, limit = "/content/drive/MyDrive/weather_ai/satellite", float("inf")
    os.makedirs(out_dir, exist_ok=True)
    s = pd.read_csv(REPO + "storms_NA_clean.csv.gz", usecols=["SID","ISO_TIME","LAT","LON"], parse_dates=["ISO_TIME"])
    s = s[s.ISO_TIME.dt.year.between(first, last) & s.ISO_TIME.dt.hour.isin([0,6,12,18]) & (s.ISO_TIME.dt.minute == 0)]
    def saved(y):
        f = f"{out_dir}/sat_{y}.csv.gz"
        if not os.path.exists(f):
            return None
        d = pd.read_csv(f, parse_dates=["ISO_TIME"])
        d = d.dropna(subset=["ir_mean_outer"]) if "ir_mean_outer" in d else d.iloc[:0]   # redo empty rows
        return d if len(d) else None
    plan = {}
    for y in range(last, first-1, -1):
        g, old = s[s.ISO_TIME.dt.year == y], saved(y)
        if old is not None:
            g = g[~g.ISO_TIME.isin(old.ISO_TIME)]
        if len(g):
            plan[y] = dict(list(g.groupby("ISO_TIME")))
    years = sorted(s.ISO_TIME.dt.year.unique())
    total, done, failed, T0, shown = sum(map(len, plan.values())), 0, 0, time.time(), False
    year_start, longest = 0, 0
    print(f"{total} satellite pictures to read ({first}-{last})", flush=True)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as ex:
        for y, groups in plan.items():
            longest = max(longest, time.time()-year_start) if year_start else 0
            if time.time()-T0 + longest*1.2 > limit:
                print("Time limit is near. Saved years are safe; run again for the rest.", flush=True)
                break
            year_start = time.time()
            rows, pics, keys = [], [], []
            times = list(groups)
            for start in range(0, len(times), 12):        # small batches, so the disk never fills
                for f in as_completed([ex.submit(download, t, tmp) for t in times[start:start+12]]):
                    when, path, err = f.result(); done += 1
                    if path is None:
                        failed += 1; print("  missing:", when, err, flush=True)
                    else:
                        try:
                            img, lats, lons = read(path)
                            for r in groups[when].itertuples():
                                feats, pic = features(img, lats, lons, r.LAT, r.LON)
                                rows.append({"SID": r.SID, "ISO_TIME": when, **feats})
                                pics.append(pic); keys.append(f"{r.SID}|{when:%Y%m%d%H}")
                        except Exception as e:
                            failed += 1; print("  could not read:", when, str(e)[:120], flush=True)
                        os.remove(path)
                    if done % 24 == 0 or done == total:
                        used = (time.time()-T0)/60
                        print(f"{y} | {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
                    if not shown and rows:
                        shown = True
                        if "ir_mean_outer" not in rows[0]:
                            raise SystemExit("The first picture gave no numbers. Stop here and send this output.")
                        print("First result, to check it looks right:", {k: round(float(v), 2) for k, v in rows[0].items() if k.startswith("ir_")}, flush=True)
                if not rows and failed >= 12:
                    raise SystemExit("Every picture failed. Stop here and send this output.")
            if rows:
                old = saved(y)
                df = pd.DataFrame(rows)
                if old is not None:
                    df = pd.concat([old, df])
                df.sort_values(["SID","ISO_TIME"]).to_csv(f"{out_dir}/sat_{y}.csv.gz", index=False)
                np.savez_compressed(f"{out_dir}/pics_{y}_{int(time.time())}.npz", pics=np.stack(pics), keys=np.array(keys))
                print(f"{y}: saved", flush=True)
    parts = [saved(y) for y in range(first, last+1) if saved(y) is not None]
    if failed:
        print(failed, "pictures failed. Run again to try them once more.")
    if parts:
        name = f"satellite_{first}_{last}.csv.gz"
        path = os.path.join(out_dir, name) if kaggle else name
        pd.concat(parts).to_csv(path, index=False)
        print("ALL DONE:" if len(parts) == len(years) else "PARTLY DONE:", sum(map(len, parts)), "rows ->", name)
        if not kaggle:
            files.download(path)

if __name__ == "__main__":
    main()
