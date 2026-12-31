"""Side winds for 2024-2025 storms, all six oceans, along Version 3.1's paths (Step 95). Kaggle, internet on:
  !pip install -q "dynamical-catalog>=1.0.0" "zarr>=3.2" "icechunk>=2.0" "gribberish>=1.7"
  !wget -q -O get_sides_2024.py https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/get_sides_2024.py
  !python -u get_sides_2024.py
Makes sides_2024.csv.gz. Safe to stop and run again: finished months are skipped."""
import os, sys, time, types, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
import dynamical_catalog
warnings.filterwarnings("ignore")

REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
code = urllib.request.urlopen(REPO + "get_weather.py").read().decode()
gw = types.ModuleType("gw")       # same formulas as the training data
exec(code[:code.index('if "ipykernel" in sys.modules')], gw.__dict__)

AHEAD = [0, 12, 24, 36, 48, 60, 72]
HOURS = np.arange(6, 85, 6)
OUT = "sides_2024_data"; CACHE = "/tmp/other_cache"; os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
READ = dict(keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])     # "NA" is the Atlantic, not missing
get = lambda name, **k: pd.read_csv(REPO + name, **{**READ, **k})

print("Loading the storm points and paths...", flush=True)
parts = []
for seen, storms, path, atlantic in (("next_pass2.csv.gz", "storms_NA_clean.csv.gz", "path_next_2024.csv.gz", True),
                                     ("other_pass2_next.csv.gz", "other_storms.csv.gz", "path_other_next.csv.gz", False)):
    a = get(seen)
    pos = get(storms, usecols=["SID","ISO_TIME","LAT","LON"]).drop_duplicates(["SID","ISO_TIME"])
    p = get(path)
    for k in ("lat", "lon"):                                      # 36 and 60 h: half way between
        for h, x, y in ((36, 24, 48), (60, 48, 72)):
            d = p[f"p_{k}_{y}"] - p[f"p_{k}_{x}"]
            if k == "lon": d = (d + 180) % 360 - 180
            p[f"p_{k}_{h}"] = p[f"p_{k}_{x}"] + d/2
    if atlantic: a["BASIN"] = "NA"
    a = a[["SID","ISO_TIME","BASIN","fc_lat_follow72","fc_lon_follow72"]].merge(pos, on=["SID","ISO_TIME"], how="left")
    parts.append(a.merge(p, on=["SID","ISO_TIME"], how="left"))
s = pd.concat(parts).dropna(subset=["LAT","LON"]).reset_index(drop=True)
s["init"] = (s.ISO_TIME - pd.Timedelta(hours=6)).dt.floor("12h")        # newest run at least 6 h old
print(f"{len(s)} storm points, {s.SID.nunique()} storms, {s.init.nunique()} forecast runs", flush=True)

print("Opening the forecast archive...", flush=True)
ds = dynamical_catalog.open("ecmwf-ifs-ens-forecast-15-day-0-25-degree-virtual", group="pressure_level", chunks=None)
slat, slon = ds.latitude.values, ((ds.longitude.values + 180) % 360) - 180
oy, ox = np.argsort(slat), np.argsort(slon)
assert len(slat) == 721 and len(slon) == 1440, f"unexpected grid {len(slat)} x {len(slon)}"
LATS = np.arange(-90.0, 90.1, 1.5); L = np.arange(-180.0, 179.9, 1.5)    # the training grid
def coarse(a):
    """0.25 degree (sorted) to 1.5 degree: average of the fine points in each cell, edge points count half."""
    w = np.array([.5, 1, 1, 1, 1, 1, .5], "float32")
    x = sum(wk * np.take(a, (6*np.arange(240) + k) % 1440, axis=-1) for k, wk in zip(range(-3, 4), w)) / 6
    idx = 6*np.arange(121)[:, None] + np.arange(-3, 4)[None, :]
    W = np.where((idx >= 0) & (idx <= 720), w, 0); W = W / W.sum(1, keepdims=True)
    idx = idx.clip(0, 720)
    return sum(np.take(x, idx[:, k], axis=-2) * W[:, k].astype("float32")[:, None] for k in range(7))

left, right = np.where(L >= 140)[0], np.where(L <= -140)[0]             # repeat 40 degrees across the date line
LONS = np.concatenate([L[left] - 360, L, L[right] + 360])
wrap = lambda a: np.concatenate([a[..., left], a, a[..., right]], axis=-1)
Z500 = gw.LEVELS.index(500)

def weather(init):
    """U, V (hours, levels, lat, lon) and 500 hPa geopotential for one forecast run, kept in /tmp."""
    f = f"{CACHE}/{init:%Y%m%d%H}.npz"
    if not os.path.exists(f):
        out = {}
        for key, name, k in (("U","wind_u",1.0), ("V","wind_v",1.0), ("Z","geopotential_height",9.80665)):
            a = ds[name].sel(init_time=np.datetime64(init, "ns"), ensemble_member=0,
                             lead_time=HOURS.astype("timedelta64[h]").astype("timedelta64[ns]"),
                             pressure_level=[500] if key == "Z" else gw.LEVELS)
            a = a.transpose("lead_time","pressure_level","latitude","longitude").values
            out[key] = (coarse(a[..., oy, :][..., ox]) * k).astype("float32")
        try:
            np.savez(f + ".part.npz", U=out["U"].astype("float16"), V=out["V"].astype("float16"), Z=(out["Z"] - 55000).astype("float16"))
            os.replace(f + ".part.npz", f)
        except OSError:
            pass                                                      # disk full: just do not keep it
    else:
        x = np.load(f)
        out = {"U": x["U"].astype("float32"), "V": x["V"].astype("float32"), "Z": x["Z"].astype("float32") + 55000}
    Z = np.full(out["U"].shape, np.nan, "float32"); Z[:, Z500] = out["Z"][:, 0]
    return out["U"], out["V"], Z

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

def follow(g, lead0, U, V, Z, sign):
    """g: storms of one hemisphere. U, V, Z are already mirrored for the south (sign = -1)."""
    R = np.broadcast_to(np.nan, U.shape); blank = np.broadcast_to(np.nan, (len(U), len(LATS), len(LONS)))
    out = g[["SID","ISO_TIME","BASIN"]].reset_index(drop=True)
    la, lo = sign*g.LAT.values.astype(float), g.LON.values.astype(float).copy()
    u, v = np.zeros(len(g)), np.zeros(len(g))
    for h in AHEAD:
        t_idx = np.searchsorted(HOURS, lead0 + h)
        a = gw.compute_features(LATS, LONS, t_idx, la, lo, U, V, R, Z, blank, blank)
        col = lambda c: a[:, gw.FEATURE_NAMES.index(c)]
        if h:
            out[f"fc_lat_follow{h}"], out[f"fc_lon_follow{h}"] = la, lo
        sides(out, f"follow{h}" if h else "here0", t_idx, la, lo, U, V, Z)
        nu = (col("u850") + col("u700") + col("u500")) / 3
        nv = (col("v850") + col("v700") + col("v500")) / 3
        u, v = np.where(np.isfinite(nu), nu, u), np.where(np.isfinite(nv), nv, v)
        new_la = np.clip(la + v*12*3.6/111.2, -15, 75)
        lo = lo + u*12*3.6/(111.2*np.cos(np.radians((la + new_la)/2)))
        la, lo = new_la, (lo + 180) % 360 - 180
        if h < 72:                                   # use the predicted path where it exists
            pa, po = g[f"p_lat_{h+12}"].values, g[f"p_lon_{h+12}"].values      # already mirrored for the south
            ok = np.isfinite(pa) & np.isfinite(po)
            la, lo = np.where(ok, np.clip(pa, -15, 75), la), np.where(ok, (po + 180) % 360 - 180, lo)
    return out

def one_run(init, g):
    for attempt in range(3):
        try:
            U, V, Z = (wrap(a) for a in weather(init))
            lead0 = ((g.ISO_TIME - init) / pd.Timedelta(hours=1)).astype(int).values
            north = (g.LAT >= 0).values
            flip = lambda a: a[:, :, ::-1, :]
            done = []
            if north.any():
                done.append(follow(g[north], lead0[north], U, V, Z, 1))
            if (~north).any():
                done.append(follow(g[~north], lead0[~north], flip(U), -flip(V), flip(Z), -1))
            return pd.concat(done)
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", init, str(err)[:200], flush=True); return None

have = set(ds.init_time.values.astype("datetime64[ns]"))
ok = np.array([np.datetime64(i, "ns") in have for i in s.init])
print(f"{(~ok).sum()} storm points have no forecast run in the archive and are left out", flush=True)
s = s[ok].reset_index(drop=True)

def gap_to_earlier(x):
    m = x.merge(s[["SID","ISO_TIME","fc_lat_follow72","fc_lon_follow72"]], on=["SID","ISO_TIME"], suffixes=("", "_old"))
    lon = (m.fc_lon_follow72 - m.fc_lon_follow72_old + 180) % 360 - 180
    return (m.fc_lat_follow72 - m.fc_lat_follow72_old).abs().median() + lon.abs().median(), len(m)

print("Quick check on a few runs...", flush=True)
some = [(i, g) for basin in ("NA", "SI") for i, g in list(s[(s.BASIN == basin) & s.ISO_TIME.dt.month.isin([2, 9])].groupby("init"))[:4]]
test = [one_run(i, g) for i, g in some]
test = [x for x in test if x is not None]
if not test:
    raise SystemExit("Could not read the forecasts. Stop here and send me these lines.")
t = pd.concat(test)
gap, n = gap_to_earlier(t)
seen = t.sd_north_su_here0.notna().mean()
print(f"{n} points: path differs {gap:.3f} degrees, side values present {seen:.0%}", flush=True)
if not (n >= 5 and gap < 0.1 and seen > 0.9):
    raise SystemExit("The check did not pass. Stop here and send me these lines.")
print("Check passed. Starting the full download.", flush=True)

months = sorted(s.ISO_TIME.dt.strftime("%Y-%m").unique())
plan = {mo: list(s[s.ISO_TIME.dt.strftime("%Y-%m") == mo].groupby("init")) for mo in months
        if not os.path.exists(f"{OUT}/{mo}.csv.gz")}
total, done, failed, T0 = sum(map(len, plan.values())), 0, 0, time.time()
for mo, groups in plan.items():
    got = []
    with ThreadPoolExecutor(3) as ex:
        for i, f in enumerate(as_completed([ex.submit(one_run, w, g) for w, g in groups]), 1):
            got.append(f.result()); done += 1
            if i % 5 == 0 or i == len(groups):
                used = (time.time()-T0)/60
                print(f"{mo}: {i}/{len(groups)} | total {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
    good = [p for p in got if p is not None]
    failed += len(got) - len(good)
    if len(good) == len(got):                   # keep a month only when every run arrived
        pd.concat(good).sort_values(["SID","ISO_TIME"]).to_csv(f"{OUT}/{mo}.csv.gz", index=False)

if failed:
    print(failed, "runs failed. Run the cell again to get them.")
else:
    a = pd.concat([pd.read_csv(f"{OUT}/{mo}.csv.gz", keep_default_na=False, na_values=[""]) for mo in months])
    a.to_csv("sides_2024.csv.gz", index=False, float_format="%.3f")
    print("ALL DONE:", len(a), "rows. Download sides_2024.csv.gz and send it to me.")
