import sys, os, time, numpy as np, pandas as pd, joblib
from extras import add_history
T0 = time.time()
def log(m): print(f"[{time.time()-T0:4.0f}s] {m}", flush=True)
HOME = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1].upper() if len(sys.argv) > 1 else "DORIAN"
when = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2019-09-01 00:00")

log("loading models and weather")
for model_file in ("cyclone_models_v1_4.joblib", "cyclone_models_v1_3.joblib", "cyclone_models_v1_2.joblib", "cyclone_models_v1_1.joblib", "cyclone_models_v1.joblib"):
    path = os.path.join(HOME, model_file)   # newest model you have
    if os.path.exists(path):
        break
box = joblib.load(path)
wx = pd.read_csv(os.path.join(HOME, "arco_features_ALL.csv.gz"), parse_dates=["ISO_TIME"])

cache = os.path.join(HOME, "tracks.csv")
if not os.path.exists(cache) or "USA_PRES" not in pd.read_csv(cache, nrows=0).columns:
    log("downloading storm tracks from NOAA (first time only, may take a few minutes)")
    url = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
           "v04r01/access/csv/ibtracs.NA.list.v04r01.csv")
    pd.read_csv(url, skiprows=[1], usecols=["SID","NAME","ISO_TIME","LAT","LON","USA_WIND","USA_PRES"],
                low_memory=False).to_csv(cache, index=False)
tr = pd.read_csv(cache, parse_dates=["ISO_TIME"], low_memory=False)
for c in ["LAT","LON","USA_WIND","USA_PRES"]:
    tr[c] = pd.to_numeric(tr[c], errors="coerce")

hit = tr[(tr.NAME == name) & (tr.ISO_TIME == when)]
if hit.empty:
    sys.exit(f"No record for {name} at {when}. Use 00:00, 06:00, 12:00 or 18:00.")
sid = hit.SID.iloc[0]
storm = tr[tr.SID == sid].drop_duplicates("ISO_TIME").set_index("ISO_TIME")
def at(h):
    t = when + pd.Timedelta(hours=h)
    return storm.loc[t] if t in storm.index else None
now, m6, m12, p24 = at(0), at(-6), at(-12), at(24)
m18, m24 = at(-18), at(-24)
if m12 is None:
    sys.exit("Need 12 hours of history. Pick a later time.")
w = wx[(wx.SID == sid) & (wx.ISO_TIME == when)]
if w.empty:
    sys.exit("No weather saved for that time.")

def move(la1, lo1, la2, lo2):
    dlo = (lo2 - lo1 + 180) % 360 - 180
    return dlo*111.2*np.cos(np.radians((la1+la2)/2)), (la2-la1)*111.2

f = w.iloc[0].drop(["SID","ISO_TIME"]).to_dict()
f["LAT"], f["LON"], f["USA_WIND"] = now.LAT, now.LON, now.USA_WIND
f["e12"], f["n12"] = move(m12.LAT, m12.LON, now.LAT, now.LON)
f["e6"], f["n6"] = move(m6.LAT, m6.LON, now.LAT, now.LON) if m6 is not None else (np.nan, np.nan)
f["wind_change"] = now.USA_WIND - m12.USA_WIND
f["wind_change6"] = now.USA_WIND - m6.USA_WIND if m6 is not None else np.nan
f["sin_day"] = np.sin(2*np.pi*when.dayofyear/365)
f["cos_day"] = np.cos(2*np.pi*when.dayofyear/365)
f["sst_missing"] = int(pd.isna(f["sst_c"]))
f["room"] = (28.2 + 55.8*np.exp(0.1813*(f["sst_c_mean200"] - 30)))*1.944 - now.USA_WIND
f["USA_PRES"] = now.USA_PRES
for key, row, col in (("wind_l18", m18, "USA_WIND"), ("wind_l24", m24, "USA_WIND"),
                      ("pres_l12", m12, "USA_PRES"), ("pres_l24", m24, "USA_PRES")):
    f[key] = row[col] if row is not None else np.nan
X = add_history(pd.DataFrame([f]).astype(float))

extra = os.path.join(HOME, "wind_factors.csv.gz")
if os.path.exists(extra):   # Version 1.3 factors
    z = pd.read_csv(extra, parse_dates=["ISO_TIME"])
    z = z[(z.SID == sid) & (z.ISO_TIME == when)].drop(columns=["SID","ISO_TIME"]).reset_index(drop=True)
    X = pd.concat([X, z.reindex([0])], axis=1)
log(f"predicting with {os.path.basename(path)}")
east, north = [m.predict(X[box["track_cols"]])[0] for m in box["track"]]
old_east, old_north = east, north
v16_file, v16 = os.path.join(HOME, "cyclone_track_v1_6.joblib"), None
if os.path.exists(v16_file):   # Version 1.6: better 24 h track, using how the steering winds changed
    import steering
    v16 = joblib.load(v16_file)
    s = steering.factors(wx[(wx.SID == sid) & (wx.ISO_TIME <= when)])
    s = s[s.ISO_TIME == when].drop(columns=["SID","ISO_TIME"]).reset_index(drop=True)
    X = pd.concat([X, s], axis=1)
    east, north = [m.predict(X[v16["track_cols"]])[0] for m in v16["track"]]
    log("24 h track from cyclone_track_v1_6.joblib")
if "land" in box:   # is the forecast path heading to land?
    import land
    le, ln = ([m.predict(X[box["track_land_cols"]])[0] for m in box["track_land"]]
              if "track_land" in box else (old_east, old_north))
    X = pd.concat([X, land.features(box["land"], [now.LAT], [now.LON], [le], [ln])], axis=1)
lat = now.LAT + north/111.2
lon = now.LON + east/(111.2*np.cos(np.radians((now.LAT + lat)/2)))
wind = now.USA_WIND + box["strength"].predict(X[box["strength_cols"]])[0]
ri = box["ri"].predict_proba(X[box["ri_cols"]])[0, 1]

print(f"\n{name}  {when} UTC")
print(f"Now           : lat {now.LAT:.1f}, lon {now.LON:.1f}, wind {now.USA_WIND:.0f} kt")
print(f"Forecast +24h : lat {lat:.1f}, lon {lon:.1f}, wind {wind:.0f} kt")
print(f"Rapid intensification chance: {ri*100:.0f}%  ({'ALERT' if ri >= box['ri_alert'] - 1e-9 else 'no alert'})")
if p24 is not None:
    e, n = move(now.LAT, now.LON, p24.LAT, p24.LON)
    print(f"What happened : lat {p24.LAT:.1f}, lon {p24.LON:.1f}, wind {p24.USA_WIND:.0f} kt")
    print(f"Track error {np.hypot(east-e, north-n):.0f} km, wind error {abs(wind-p24.USA_WIND):.0f} kt")

extra_file = os.path.join(HOME, "cyclone_extra_v1_5.joblib")
if os.path.exists(extra_file):   # Version 1.5
    x = joblib.load(extra_file)
    Q = X.assign(fe=east, fn=north, fw=wind - now.USA_WIND)
    r = x["radius"].predict(Q[x["radius_cols"]])[0]
    if v16 is not None:
        r = v16["radius"].predict(Q[v16["radius_cols"]])[0]
    lo, hi = (max(wind + x[k].predict(Q[x["spread_cols"]])[0], 0) for k in ("low", "high"))
    weak = x["weak"].predict_proba(X[x["weak_cols"]])[0, 1]
    print(f"\nRanges (24h)  : 9 in 10 chance within {r:.0f} km of the forecast point; wind 8 in 10 chance {lo:.0f} to {hi:.0f} kt")
    print(f"Rapid weakening chance: {weak*100:.0f}%  ({'ALERT' if weak >= x['weak_alert'] - 1e-9 else 'no alert'})")
    for h, m in sorted(x["ahead"].items()):
        e, n = (k.predict(X[x["ahead_track_cols"]])[0] for k in m["track"])
        if v16 is not None and h in v16.get("ahead", {}):
            e, n = (k.predict(X[v16["track_cols"]])[0] for k in v16["ahead"][h])
        la = now.LAT + n/111.2
        lo2 = now.LON + e/(111.2*np.cos(np.radians((now.LAT + la)/2)))
        w2 = max(now.USA_WIND + m["wind"].predict(X[x["ahead_wind_cols"]])[0], 0)
        real = at(h)
        after = "" if real is None else f"   (real: lat {real.LAT:.1f}, lon {real.LON:.1f}, wind {real.USA_WIND:.0f})"
        print(f"Forecast +{h}h : lat {la:.1f}, lon {lo2:.1f}, wind {w2:.0f} kt{after}")
