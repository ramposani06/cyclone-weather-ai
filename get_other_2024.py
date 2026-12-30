"""Forecast winds for 2024-2025 storms in the other five oceans (Step 90). Kaggle, internet on:
  !pip install -q "dynamical-catalog>=1.0.0" "zarr>=3.2" "icechunk>=2.0" "gribberish>=1.7"
  !wget -q -O get_other_2024.py https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/get_other_2024.py
  !python -u get_other_2024.py 1      first reading  -> other_storms.csv.gz, other_follow.csv.gz
  !python -u get_other_2024.py 1 back the same, newest month first (a second computer)
  !python -u get_other_2024.py 2      second reading -> other_pass2_30.csv.gz, other_pass2_next.csv.gz (later)
Safe to stop and run again: finished months are skipped."""
import os, sys, time, types, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
import dynamical_catalog
warnings.filterwarnings("ignore")

STEP = sys.argv[1]; assert STEP in ("1", "2"), "give 1 or 2"
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
code = urllib.request.urlopen(REPO + "get_weather.py").read().decode()
gw = types.ModuleType("gw")       # same formulas as the training data
exec(code[:code.index('if "ipykernel" in sys.modules')], gw.__dict__)

AHEAD = [0, 12, 24, 36, 48, 60, 72]
KEEP = [f"{v}{p}" for p in gw.LEVELS for v in "uv"] + ["steer_u", "steer_v", "z500_gh", "z500_dx", "z500_dy"]
HOURS = np.arange(6, 85, 6)
MODELS = ["30", "next"]
OUT = "other_data"; CACHE = "/tmp/other_cache"; os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
READ = dict(keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])     # "NA" is the Atlantic, not missing

if STEP == "1":
    print("Loading storm records for all oceans (a few minutes)...", flush=True)
    URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
           "v04r01/access/csv/ibtracs.since1980.list.v04r01.csv")
    t = pd.read_csv(URL, skiprows=[1], low_memory=False, keep_default_na=False,
                    usecols=["SID","ISO_TIME","BASIN","LAT","LON","USA_WIND","USA_PRES","DIST2LAND"])
    t["ISO_TIME"] = pd.to_datetime(t.ISO_TIME)
    for c in ["LAT","LON","USA_WIND","USA_PRES","DIST2LAND"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["LON"] = (t.LON + 180) % 360 - 180
    t = t.dropna(subset=["LAT","LON"]).drop_duplicates(["SID","ISO_TIME"])
    t = t[(t.ISO_TIME >= "2023-12-28") & (t.ISO_TIME.dt.year <= 2025)]        # late 2023: past movement only
    t.to_csv("other_storms.csv.gz", index=False)
else:
    path = "other_storms.csv.gz"
    t = pd.read_csv(path if os.path.exists(path) else REPO + path, **READ)

before = t[["SID","ISO_TIME","LAT","LON"]].rename(columns={"LAT": "lat0", "LON": "lon0"})
before["ISO_TIME"] += pd.Timedelta(hours=12)
s = t.merge(before, on=["SID","ISO_TIME"], how="left")
s = s[s.ISO_TIME.dt.year.isin([2024, 2025]) & s.ISO_TIME.dt.hour.isin([0,6,12,18]) & (s.ISO_TIME.dt.minute == 0)
      & s.USA_WIND.notna()].reset_index(drop=True)
s["init"] = (s.ISO_TIME - pd.Timedelta(hours=6)).dt.floor("12h")        # newest run at least 6 h old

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

def follow(g, lead0, U, V, Z, sign, model):
    """g: storms of one hemisphere. U, V, Z are already mirrored for the south (sign = -1)."""
    R = np.broadcast_to(np.nan, U.shape); blank = np.broadcast_to(np.nan, (len(U), len(LATS), len(LONS)))
    out = g[["SID","ISO_TIME","BASIN"]].reset_index(drop=True)
    out["run_age_h"], out["south"] = lead0, int(sign < 0)
    la, lo = sign*g.LAT.values.astype(float), g.LON.values.astype(float).copy()
    u, v = np.zeros(len(g)), np.zeros(len(g))
    for h in AHEAD:
        t_idx = np.searchsorted(HOURS, lead0 + h)
        a = gw.compute_features(LATS, LONS, t_idx, la, lo, U, V, R, Z, blank, blank)
        col = lambda c: a[:, gw.FEATURE_NAMES.index(c)]
        if h:
            out[f"fc_lat_follow{h}"], out[f"fc_lon_follow{h}"] = la, lo     # mirrored latitude for the south
        tag = f"follow{h}" if h else "here0"
        for c in KEEP:
            out[f"fc_{c}_{tag}"] = col(c)
        nu = (col("u850") + col("u700") + col("u500")) / 3
        nv = (col("v850") + col("v700") + col("v500")) / 3
        u, v = np.where(np.isfinite(nu), nu, u), np.where(np.isfinite(nv), nv, v)
        new_la = np.clip(la + v*12*3.6/111.2, -15, 75)
        lo = lo + u*12*3.6/(111.2*np.cos(np.radians((la + new_la)/2)))
        la, lo = new_la, (lo + 180) % 360 - 180
        if model and h < 72:                          # second reading: use the model's own path where it exists
            pa, po = g[f"p{model}_lat_{h+12}"].values, g[f"p{model}_lon_{h+12}"].values      # already mirrored for the south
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
            south = (flip(U), -flip(V), flip(Z)) if (~north).any() else None
            result = []
            for model in ([None] if STEP == "1" else MODELS):
                parts = []
                if north.any():
                    parts.append(follow(g[north], lead0[north], U, V, Z, 1, model))
                if south:
                    parts.append(follow(g[~north], lead0[~north], *south, -1, model))
                result.append(pd.concat(parts).assign(MODEL=model or ""))
            return pd.concat(result)
        except Exception as e:
            err = e; time.sleep(3*(attempt+1))
    print("  failed:", init, str(err)[:200], flush=True); return None

have = set(ds.init_time.values.astype("datetime64[ns]"))
ok = np.array([np.datetime64(i, "ns") in have for i in s.init])
print(f"{(~ok).sum()} storm points have no forecast run in the archive and are left out", flush=True)
s = s[ok].reset_index(drop=True)

if STEP == "1":
    print("Quick check: Atlantic winds must match the ones downloaded earlier...", flush=True)
    old = pd.read_csv(REPO + "new_follow.csv.gz", **READ)[["SID","ISO_TIME","fc_steer_u_here0","fc_z500_gh_here0"]]
    na = s[(s.BASIN == "NA") & s.ISO_TIME.isin(old.ISO_TIME) & (s.ISO_TIME.dt.year == 2024) & (s.ISO_TIME.dt.month == 9)]
    test = [one_run(i, g) for i, g in list(na.groupby("init"))[:4]]
    test = [x for x in test if x is not None]
    m = pd.concat(test).merge(old, on=["SID","ISO_TIME"], suffixes=("", "_old")) if test else None
    if m is None or len(m) < 3:
        raise SystemExit("The check could not run. Stop here and send me these lines.")
    du = (m.fc_steer_u_here0 - m.fc_steer_u_here0_old).abs().mean()
    dz = (m.fc_z500_gh_here0 - m.fc_z500_gh_here0_old).abs().mean()
    print(f"{len(m)} points: wind differs {du:.3f} m/s, height differs {dz:.1f} m", flush=True)
    if not (du < 0.2 and dz < 5):
        raise SystemExit("The check did not pass. Stop here and send me these lines.")
    print("Check passed.", flush=True)

s = s[s.BASIN.isin(["EP","WP","NI","SI","SP"])].reset_index(drop=True)
if STEP == "2":
    for model in MODELS:
        p = pd.read_csv(REPO + f"path_other_{model}.csv.gz", **READ)
        for k in ("lat", "lon"):                                      # 36 and 60 h: half way between
            for h, a, b in ((36, 24, 48), (60, 48, 72)):
                d = p[f"p_{k}_{b}"] - p[f"p_{k}_{a}"]
                if k == "lon": d = (d + 180) % 360 - 180
                p[f"p_{k}_{h}"] = p[f"p_{k}_{a}"] + d/2
        p = p.rename(columns={c: f"p{model}_{c[2:]}" for c in p.columns if c.startswith("p_")})
        s = s.merge(p, on=["SID","ISO_TIME"], how="left")
print(f"{len(s)} storm points, {s.SID.nunique()} storms, {s.init.nunique()} forecast runs", flush=True)

months = sorted(s.ISO_TIME.dt.strftime("%Y-%m").unique())
order = months[::-1] if "back" in sys.argv[2:] else months      # back: newest month first, to share the work
plan = {mo: list(s[s.ISO_TIME.dt.strftime("%Y-%m") == mo].groupby("init")) for mo in order
        if not os.path.exists(f"{OUT}/step{STEP}_{mo}.csv.gz")}
total, done, failed, T0 = sum(map(len, plan.values())), 0, 0, time.time()
for mo, groups in plan.items():
    parts = []
    with ThreadPoolExecutor(3) as ex:
        for i, f in enumerate(as_completed([ex.submit(one_run, w, g) for w, g in groups]), 1):
            parts.append(f.result()); done += 1
            if i % 5 == 0 or i == len(groups):
                used = (time.time()-T0)/60
                print(f"{mo}: {i}/{len(groups)} | total {done}/{total} | {used:.0f} min used, about {used/done*(total-done):.0f} min left", flush=True)
    good = [p for p in parts if p is not None]
    failed += len(parts) - len(good)
    if len(good) == len(parts):                   # keep a month only when every run arrived
        pd.concat(good).sort_values(["SID","ISO_TIME"]).to_csv(f"{OUT}/step{STEP}_{mo}.csv.gz", index=False)

if failed:
    print(failed, "runs failed. Run the cell again to get them.")
else:
    a = pd.concat([pd.read_csv(f"{OUT}/step{STEP}_{mo}.csv.gz", keep_default_na=False, na_values=[""]) for mo in months])
    if STEP == "1":
        a.drop(columns="MODEL").to_csv("other_follow.csv.gz", index=False, float_format="%.3f")
        print("ALL DONE:", len(a), "rows. Download other_follow.csv.gz and other_storms.csv.gz and send both to me.")
    else:
        for model in MODELS:
            a[a.MODEL.astype(str) == model].drop(columns="MODEL").to_csv(f"other_pass2_{model}.csv.gz", index=False, float_format="%.3f")
        print("ALL DONE. Download other_pass2_30.csv.gz and other_pass2_next.csv.gz and send both to me.")
