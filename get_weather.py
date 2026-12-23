"""
Step 4 (fast route): weather around each storm, from the public Google copy of ERA5 (ARCO-ERA5).
No Copernicus queue and no account needed. Reads only the North Atlantic box, only the times we need,
and several time steps at once.

For every storm point (6-hourly, 1980-2025) it works out the same features as before:
steering winds, wind shear, ring humidity, 500 hPa height slope, sea temperature, sea-level pressure.
Humidity is worked out from temperature + specific humidity (this copy has no ready-made humidity).

Saves one small file per year, so you can stop and restart: finished years are skipped.
Every number uses ERA5 at the SAME time as the storm point (past/present only, no future).
Storms closer than 8 degrees to the edge of the box (0-70N, 120W-20E) get empty features.

Run:    python get_weather.py            (all years, takes many hours; needs storms_NA_clean.csv.gz)
Colab:  paste this whole file into ONE cell, set COLAB_MODE below, run.
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# ---------- SETTINGS FOR COLAB (change only this line) ----------
# "oneday" = 4 time steps (Hurricane Dorian, 2 Sep 2019): the quick check
# "test"   = September 2019
# "full"   = all years 1980-2025
COLAB_MODE = "full"
WORKERS = 8                 # how many time steps are read at the same time (try 16 if it runs fine)
# ----------------------------------------------------------------

for _pkg in ("gcsfs", "zarr", "xarray"):
    try:
        __import__(_pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", _pkg], check=False)

ARCO_PATH = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
PL_VARS = ["u_component_of_wind", "v_component_of_wind", "geopotential", "temperature", "specific_humidity"]
SL_VARS = ["sea_surface_temperature", "mean_sea_level_pressure"]

LEVELS = [200, 500, 700, 850]            # hPa
AREA = [70, -120, 0, 20]                 # north, west, south, east
GRID = [1.0, 1.0]
TIMES = ["00:00", "06:00", "12:00", "18:00"]
KM_PER_DEG = 111.195
EDGE_MARGIN_DEG = 8.0

FEATURE_NAMES = [
    "u850", "v850", "u700", "v700", "u500", "v500", "u200", "v200",
    "steer_u", "steer_v", "shear_u", "shear_v", "shear_mag",
    "rh700_ring", "rh500_ring",
    "z500_gh", "z500_dx", "z500_dy",
    "sst_c", "sst_c_mean200", "msl_hpa",
]


# ======================================================================================
# 1. Pure-numpy core (this part is unit-tested on made-up fields)
# ======================================================================================
def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _nanmean(a):
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else np.nan


def compute_features(lats, lons, t_idx, row_lat, row_lon, U, V, R, Z, SST, MSL):
    """
    lats, lons : 1-D grid axes (any order)
    t_idx      : for each storm row, the time index into the weather arrays
    U, V, R, Z : arrays (time, level, lat, lon), levels in the order of LEVELS
    SST, MSL   : arrays (time, lat, lon)
    Returns an array (rows, len(FEATURE_NAMES)).
    """
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    north, south = max(lats), min(lats)
    west, east = min(lons), max(lons)
    out = np.full((len(t_idx), len(FEATURE_NAMES)), np.nan)
    ix = {n: i for i, n in enumerate(FEATURE_NAMES)}
    lv = {p: i for i, p in enumerate(LEVELS)}

    for r in range(len(t_idx)):
        la0, lo0, t = row_lat[r], row_lon[r], int(t_idx[r])
        if t < 0 or not np.isfinite(la0) or not np.isfinite(lo0):
            continue
        # too close to the edge of the box: leave empty
        if (la0 > north - EDGE_MARGIN_DEG or la0 < south + EDGE_MARGIN_DEG
                or lo0 < west + EDGE_MARGIN_DEG or lo0 > east - EDGE_MARGIN_DEG):
            continue

        d = haversine_km(la0, lo0, lat2d, lon2d)
        disc500 = d <= 500
        ring = (d >= 200) & (d <= 800)
        disc200 = d <= 200
        disc800 = d <= 800

        # steering winds: average over a 500 km disc, at four levels, then average the levels
        for p in LEVELS:
            out[r, ix[f"u{p}"]] = _nanmean(U[t, lv[p]][disc500])
            out[r, ix[f"v{p}"]] = _nanmean(V[t, lv[p]][disc500])
        out[r, ix["steer_u"]] = np.nanmean([out[r, ix[f"u{p}"]] for p in LEVELS])
        out[r, ix["steer_v"]] = np.nanmean([out[r, ix[f"v{p}"]] for p in LEVELS])

        # wind shear: ring average of (200 hPa wind minus 850 hPa wind)
        su = _nanmean(U[t, lv[200]][ring]) - _nanmean(U[t, lv[850]][ring])
        sv = _nanmean(V[t, lv[200]][ring]) - _nanmean(V[t, lv[850]][ring])
        out[r, ix["shear_u"]], out[r, ix["shear_v"]] = su, sv
        out[r, ix["shear_mag"]] = float(np.hypot(su, sv))

        # humidity in the ring (dry air nearby)
        out[r, ix["rh700_ring"]] = _nanmean(R[t, lv[700]][ring])
        out[r, ix["rh500_ring"]] = _nanmean(R[t, lv[500]][ring])

        # 500 hPa height: mean in 500 km disc, and a flat-plane slope over an 800 km disc
        z = Z[t, lv[500]] / 9.80665
        out[r, ix["z500_gh"]] = _nanmean(z[disc500])
        m = disc800 & np.isfinite(z)
        if m.sum() >= 20:
            x = (lon2d[m] - lo0) * KM_PER_DEG * np.cos(np.radians(la0))
            y = (lat2d[m] - la0) * KM_PER_DEG
            A = np.column_stack([np.ones(m.sum()), x, y])
            coef, *_ = np.linalg.lstsq(A, z[m], rcond=None)
            out[r, ix["z500_dx"]], out[r, ix["z500_dy"]] = coef[1], coef[2]   # metres per km

        # sea surface temperature and pressure at the centre
        j = np.unravel_index(np.argmin(d), d.shape)
        sst = SST[t]
        out[r, ix["sst_c"]] = float(sst[j]) - 273.15 if np.isfinite(sst[j]) else np.nan
        sm = _nanmean(sst[disc200])
        out[r, ix["sst_c_mean200"]] = sm - 273.15 if np.isfinite(sm) else np.nan
        msl = float(MSL[t][j])
        out[r, ix["msl_hpa"]] = msl / 100.0 if np.isfinite(msl) else np.nan
    return out




# ======================================================================================
# 2. Humidity, reading from the Google copy, and the main loop
# ======================================================================================
def rh_percent(T_K, q, p_hpa):
    """Relative humidity (%) from temperature (K), specific humidity (kg/kg) and pressure (hPa).
    Saturation over water above 0 C, over ice below -23 C, mixed between (as in the ECMWF model)."""
    p = np.asarray(p_hpa, dtype="float64") * 100.0
    T = np.asarray(T_K, dtype="float64")
    q = np.asarray(q, dtype="float64")
    e = q * p / (0.622 + 0.378 * q)
    T0, Ti = 273.16, 250.16
    es_w = 611.21 * np.exp(17.502 * (T - T0) / (T - 32.19))
    es_i = 611.21 * np.exp(22.587 * (T - T0) / (T + 0.7))
    alpha = np.clip((T - Ti) / (T0 - Ti), 0.0, 1.0) ** 2
    esat = alpha * es_w + (1.0 - alpha) * es_i
    return np.clip(100.0 * e / esat, 0.0, 100.0)


def open_arco():
    import xarray as xr
    ds = xr.open_zarr(ARCO_PATH, chunks=None, storage_options=dict(token="anon"))
    lat, lon = ds.latitude.values, ds.longitude.values
    lat_idx = np.where((lat >= 0) & (lat <= 70) & np.isclose(lat % 1, 0))[0]       # whole degrees only (1 degree grid)
    lat_idx = lat_idx[np.argsort(lat[lat_idx])]
    lon_c = ((lon + 180.0) % 360.0) - 180.0                                        # -180..180
    lon_idx = np.where((lon_c >= -120) & (lon_c <= 20) & np.isclose(lon_c % 1, 0))[0]
    lon_idx = lon_idx[np.argsort(lon_c[lon_idx])]
    return ds, lat_idx, lon_idx, lat[lat_idx], lon_c[lon_idx]


def read_step(ds, lat_idx, lon_idx, t):
    """Read the arrays for one time step. Returns U, V, R, Z (4,lat,lon) and SST, MSL (lat,lon)."""
    t = np.datetime64(pd.Timestamp(t), "ns")
    lev = (ds[PL_VARS].sel(time=t).sel(level=LEVELS)
           .isel(latitude=lat_idx, longitude=lon_idx)
           .transpose("level", "latitude", "longitude").load())
    sfc = (ds[SL_VARS].sel(time=t).isel(latitude=lat_idx, longitude=lon_idx)
           .transpose("latitude", "longitude").load())
    p = np.array(LEVELS, dtype="float64").reshape(-1, 1, 1)
    R = rh_percent(lev["temperature"].values, lev["specific_humidity"].values, p)
    return (lev["u_component_of_wind"].values.astype("float32"), lev["v_component_of_wind"].values.astype("float32"),
            R.astype("float32"), lev["geopotential"].values.astype("float32"),
            sfc["sea_surface_temperature"].values.astype("float32"), sfc["mean_sea_level_pressure"].values.astype("float32"))


def features_for_time(reader, lats, lons, t, rows_lat, rows_lon, tries=3):
    last = None
    for k in range(tries):
        try:
            U, V, R, Z, SST, MSL = reader(t)
            return compute_features(lats, lons, np.zeros(len(rows_lat), dtype=int), rows_lat, rows_lon,
                                    U[None], V[None], R[None], Z[None], SST[None], MSL[None]), None
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (k + 1))
    return np.full((len(rows_lat), len(FEATURE_NAMES)), np.nan), str(last)[:200]


def _get_tqdm():
    try:
        from tqdm.auto import tqdm
        return tqdm
    except Exception:  # noqa: BLE001
        class tqdm:  # noqa: N801
            def __init__(self, *a, **k): pass
            def update(self, n=1): pass
            def close(self): pass
        return tqdm


def process_year(rows, reader, lats, lons, workers):
    """rows: DataFrame with ISO_TIME, LAT, LON for one year. Returns the feature array in row order."""
    out = np.full((len(rows), len(FEATURE_NAMES)), np.nan)
    groups = {t: g.index.values for t, g in rows.groupby("ISO_TIME")}
    errors = []
    tqdm = _get_tqdm()
    bar = tqdm(total=len(groups), desc="  time steps", unit="step",
               bar_format="{desc}: {n_fmt}/{total_fmt} {bar} time taken {elapsed}, time left about {remaining}")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(features_for_time, reader, lats, lons, t, rows.loc[idx, "LAT"].values,
                          rows.loc[idx, "LON"].values): idx for t, idx in groups.items()}
        for f in as_completed(futs):
            idx = futs[f]
            feats, err = f.result()
            out[idx] = feats
            if err:
                errors.append(err)
            bar.update(1)
    bar.close()
    if errors:
        print(f"  warning: {len(errors)} time steps failed after retries. Example: {errors[0]}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--storms", default=None)
    ap.add_argument("--years", default="1980-2025")
    ap.add_argument("--month", type=int, default=None, help="only this month (for tests)")
    ap.add_argument("--day", default=None, help="one day, like 2019-09-02")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--dry-run", action="store_true")
    args, _ = ap.parse_known_args(argv)

    base = Path.cwd()
    sp = Path(args.storms) if args.storms else next((c for c in (base / "storms_NA_clean.csv.gz",
                                                                  base / "data/processed/storms_NA_clean.csv.gz") if c.exists()), None)
    if sp is None or not sp.exists():
        sys.exit("Cannot find storms_NA_clean.csv.gz. Upload it, or pass --storms path.")
    out_dir = Path(args.out) if args.out else base / "era5_features_arco"
    out_dir.mkdir(parents=True, exist_ok=True)

    storms = pd.read_csv(sp, usecols=["SID", "ISO_TIME", "LAT", "LON"], parse_dates=["ISO_TIME"])
    a, _, b = args.years.partition("-")
    a_i, b_i = int(a), int(b or a)
    years = list(range(a_i, b_i + 1)) if a_i <= b_i else list(range(a_i, b_i - 1, -1))   # 2025-1980 = newest first
    one_day = pd.Timestamp(args.day) if args.day else None
    if one_day is not None:
        years = [one_day.year]
    test = bool(args.day or args.month)
    storms = storms[storms.ISO_TIME.dt.year.isin(years)]
    if one_day is not None:
        storms = storms[storms.ISO_TIME.dt.normalize() == one_day]
    if args.month:
        storms = storms[storms.ISO_TIME.dt.month == args.month]

    n_steps = storms.ISO_TIME.nunique()
    est_lo, est_hi = n_steps * 2.0 / 3600, n_steps * 2.6 / 3600   # measured: about 2.2 s per step
    print(f"Plan: {len(storms)} storm points, {n_steps} time steps, {args.workers} read at once.", flush=True)
    print(f"ESTIMATE: about {est_lo:.1f} to {est_hi:.1f} hours "
          f"(measured: about 2.2 s per step). The bar below shows real time left.", flush=True)
    if args.dry_run:
        return

    ds, lat_idx, lon_idx, lats, lons = open_arco()
    reader = lambda t: read_step(ds, lat_idx, lon_idx, t)
    t_start = time.time()
    done = 0
    for yi, year in enumerate(years):
        f_out = out_dir / (f"TEST_arco_features_{year}.csv.gz" if test else f"arco_features_{year}.csv.gz")
        if f_out.exists() and not test:
            print(f"{year}: already done, skipping", flush=True)
            continue
        rows = storms[storms.year == year] if "year" in storms else storms[storms.ISO_TIME.dt.year == year]
        rows = rows.reset_index(drop=True)
        if len(rows) == 0:
            continue
        print(f"{year}: {len(rows)} storm points   [year {yi + 1} of {len(years)}, {(time.time() - t_start) / 60:.0f} min elapsed]", flush=True)
        feats = process_year(rows, reader, lats, lons, args.workers)
        res = pd.concat([rows[["SID", "ISO_TIME"]], pd.DataFrame(feats, columns=FEATURE_NAMES)], axis=1)
        res.to_csv(f_out, index=False)
        ok = res[FEATURE_NAMES].notna().all(axis=1).mean() * 100
        done += 1
        el = (time.time() - t_start) / 60
        print(f"  saved {f_out.name}. rows with all features filled: {ok:.1f}%", flush=True)
        print(f"  {year} finished. {el:.0f} min so far. About {el / done * (len(years) - yi - 1):.0f} min left (rough guess).", flush=True)
        if test:
            print(res.round(2).to_string(max_rows=12, max_cols=14))

    if not test:
        parts = sorted(out_dir.glob("arco_features_[0-9]*.csv.gz"))
        if parts:
            allf = pd.concat([pd.read_csv(p, parse_dates=["ISO_TIME"]) for p in parts])
            allf.to_csv(out_dir / "arco_features_ALL.csv.gz", index=False)
            print(f"Combined {len(parts)} years -> arco_features_ALL.csv.gz ({len(allf)} rows)", flush=True)


if "ipykernel" in sys.modules:          # pasted into a Colab cell: run straight away
    if COLAB_MODE == "full":
        from google.colab import drive
        drive.mount("/content/drive")          # saves results to your Google Drive, so a disconnect loses nothing
        main(["--years", "2025-1980", "--out", "/content/drive/MyDrive/weather_ai/era5_features_arco"])
    elif COLAB_MODE == "test":
        main(["--years", "2019", "--month", "9"])
    else:
        main(["--day", "2019-09-02"])
elif __name__ == "__main__":
    main()
