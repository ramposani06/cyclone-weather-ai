"""Version 1.6: a better 24-hour track model, using recent changes in the steering winds.
It does not change train.py or its model files. Run:  python train_v1_6.py
Compares 1.6 with 1.4/1.5 on the same cases, then saves cyclone_track_v1_6.joblib."""
import os, time, warnings, numpy as np, pandas as pd, joblib, sklearn
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as Reg
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import steering, land
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
from extras import Blend, NeuralNet, add_history, HISTORY

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
def log(msg): print(f"[{time.time()-T0:4.0f}s] {msg}", flush=True)

log("1/4 loading data (NOAA download may take a few minutes)")
wx = pd.read_csv(os.path.join(HERE, "arco_features_ALL.csv.gz"), parse_dates=["ISO_TIME"])
WX = [c for c in wx.columns if c not in ("SID", "ISO_TIME")]
URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
       "v04r01/access/csv/ibtracs.NA.list.v04r01.csv")
tr = pd.read_csv(URL, skiprows=[1], usecols=["SID","ISO_TIME","LAT","LON","USA_WIND","USA_PRES","DIST2LAND"], low_memory=False)
tr["ISO_TIME"] = pd.to_datetime(tr["ISO_TIME"])
for c in ["LAT","LON","USA_WIND","USA_PRES"]:
    tr[c] = pd.to_numeric(tr[c], errors="coerce")
tr = tr.drop_duplicates(["SID","ISO_TIME"])
knn = land.lookup(tr)
pressure = tr[["SID","ISO_TIME","USA_PRES"]]
tr = tr.drop(columns=["DIST2LAND","USA_PRES"])

d = wx.merge(tr, on=["SID","ISO_TIME"])
for h, n in [(-12, "m12"), (-6, "m6"), (24, "p24")]:
    s = tr.copy()
    s["ISO_TIME"] -= pd.Timedelta(hours=h)
    d = d.merge(s.rename(columns={"LAT": f"lat_{n}", "LON": f"lon_{n}", "USA_WIND": f"wind_{n}"}),
                on=["SID","ISO_TIME"], how="left")
d = d.merge(pressure, on=["SID","ISO_TIME"], how="left")
for h in (12, 18, 24):   # earlier wind and pressure
    s = tr[["SID","ISO_TIME","USA_WIND"]].merge(pressure, on=["SID","ISO_TIME"])
    s["ISO_TIME"] += pd.Timedelta(hours=h)
    d = d.merge(s.rename(columns={"USA_WIND": f"wind_l{h}", "USA_PRES": f"pres_l{h}"}), on=["SID","ISO_TIME"], how="left")
d = d.dropna(subset=["LAT","LON","lat_m12","lon_m12","lat_p24","lon_p24"]).reset_index(drop=True)

def move(la1, lo1, la2, lo2):   # km east, km north
    dlo = (lo2 - lo1 + 180) % 360 - 180
    return dlo*111.2*np.cos(np.radians((la1+la2)/2)), (la2-la1)*111.2

d["e12"], d["n12"] = move(d.lat_m12, d.lon_m12, d.LAT, d.LON)
d["e6"], d["n6"] = move(d.lat_m6, d.lon_m6, d.LAT, d.LON)
d["te"], d["tn"] = move(d.LAT, d.LON, d.lat_p24, d.lon_p24)
d["wind_change"] = d.USA_WIND - d.wind_m12
d["wind_change6"] = d.USA_WIND - d.wind_m6
d["dw"] = d.wind_p24 - d.USA_WIND
d = add_history(d)
wind = pd.read_csv(os.path.join(HERE, "wind_factors.csv.gz"), parse_dates=["ISO_TIME"])   # made by get_wind.py
NEW = [c for c in wind.columns if c not in ("SID", "ISO_TIME")]
d = d.merge(wind, on=["SID","ISO_TIME"], how="left")
doy = d.ISO_TIME.dt.dayofyear
d["sin_day"], d["cos_day"] = np.sin(2*np.pi*doy/365), np.cos(2*np.pi*doy/365)
d["sst_missing"] = d.sst_c.isna().astype(int)
d["room"] = (28.2 + 55.8*np.exp(0.1813*(d.sst_c_mean200 - 30)))*1.944 - d.USA_WIND

BASE = ["LAT","LON","e12","n12","e6","n6","USA_WIND","wind_change","sin_day","cos_day"]
steer = [c for c in WX if c[:2] in ("u2","u5","u7","u8","v2","v5","v7","v8") or c.startswith("steer")]
TRACK = BASE + steer + [c for c in WX if c.startswith("z500")]
SB = BASE + ["wind_change6"]
STRENGTH = SB + WX + ["sst_missing"]
RI = STRENGTH + ["room"]
TRACK2 = TRACK + [c for c in WX if c not in TRACK] + HISTORY

steer = [c for c in WX if c[:2] in ("u2","u5","u7","u8","v2","v5","v7","v8") or c.startswith("steer")]
BASE = ["LAT","LON","e12","n12","e6","n6","USA_WIND","wind_change","sin_day","cos_day"]
TRACK = BASE + steer + [c for c in WX if c.startswith("z500")]
OLD = list(dict.fromkeys(TRACK + [c for c in WX if c not in TRACK] + HISTORY + NEW))
extra = steering.factors(wx)
ADDED = [c for c in extra.columns if c not in ("SID","ISO_TIME")]
NEWCOLS = OLD + ADDED
d = d.merge(extra, on=["SID","ISO_TIME"], how="left")
# only used to split the results into groups afterwards, never as a model input
later = wx[["SID","ISO_TIME","steer_u","steer_v"]].rename(columns={"steer_u": "later_u", "steer_v": "later_v"})
later["ISO_TIME"] -= pd.Timedelta(hours=24)
d = d.merge(later, on=["SID","ISO_TIME"], how="left")

kw = dict(l2_regularization=1.0, early_stopping=False, random_state=0)
def fit(x, cols):   # same recipe as Version 1.4, one model east-west and one north-south
    return [Blend([Blend([Reg(max_leaf_nodes=31, learning_rate=0.02, max_iter=1500, min_samples_leaf=60, **kw).fit(x[cols], x[t]),
                          make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=10)).fit(x[cols], x[t])], [0.75, 0.25]),
                   NeuralNet().fit(x[cols], x[t])], [0.5, 0.5]) for t in ("te","tn")]
def run(train, test, cols):
    m = fit(train, cols)
    e, n = (k.predict(test[cols]) for k in m)
    return m, e, n, np.hypot(e - test.te, n - test.tn)

y = d.ISO_TIME.dt.year
log("2/4 comparing on 2001-2018, each block trained on earlier years only (about 3 minutes)")
past = []
for a, b in ((2001, 2006), (2007, 2012), (2013, 2018)):
    train, test = d[y < a], d[y.between(a, b)]
    old = run(train, test, OLD)[3]
    _, e, n, new = run(train, test, NEWCOLS)
    past.append(test.assign(old=old, new=new, fe=e, fn=n, miss=new))
    log(f"      {a}-{b}: {old.mean():.1f} -> {new.mean():.1f} km")
P = pd.concat(past)
change = np.hypot(P.later_u - P.steer_u, P.later_v - P.steer_v)
turn = np.degrees(np.abs(np.angle(np.exp(1j*(np.arctan2(P.te, P.tn) - np.arctan2(P.e12, P.n12))))))
lines = ["", "2001-2018 track error, km          cases    1.5    1.6"]
for name, k in (("all storms", P.LAT > -99), ("north of 40N", P.LAT > 40), ("steering winds change a lot", change >= change.quantile(0.75)),
                ("sharp turn", turn > 45), ("first 24 h of record (blanks)", P[f"steer_u_d24"].isna())):
    lines.append(f"  {name:32s} {int(k.sum()):5d}  {P.old[k].mean():5.1f}  {P.new[k].mean():5.1f}")

log("3/4 final model (1980-2018) and test on 2019-2025")
train, test = d[y.between(1980, 2018)], d[y.between(2019, 2025)]
old = run(train, test, OLD)[3]
models, e, n, new = run(train, test, NEWCOLS)
lines.append(f"2019-2025 (already seen), {len(test)} cases:  1.5 {old.mean():.1f} km  ->  1.6 {new.mean():.1f} km")

log("4/4 range circle for the new forecast, then saving")
radius_cols = NEWCOLS + ["fe","fn"]
radius = Reg(loss="quantile", quantile=0.9, max_leaf_nodes=7, learning_rate=0.02, max_iter=400,
             min_samples_leaf=80, **kw).fit(P[radius_cols], P.miss)
inside = np.mean(new <= radius.predict(test.assign(fe=e, fn=n)[radius_cols]))
lines.append(f"Range circle: storm inside {inside*100:.0f}% of the time (aim 90%)")
log("      12, 48 and 72 hour track (about 3 more minutes)")
ahead = {}
for h in (12, 48, 72):
    f = tr[["SID","ISO_TIME","LAT","LON"]].rename(columns={"LAT": "lat_h", "LON": "lon_h"})
    f["ISO_TIME"] = f["ISO_TIME"] - pd.Timedelta(hours=h)
    x = d.drop(columns=["te","tn"]).merge(f, on=["SID","ISO_TIME"])
    x["te"], x["tn"] = move(x.LAT, x.LON, x.lat_h, x.lon_h)
    x = x.dropna(subset=["te","tn"])
    yy = x.ISO_TIME.dt.year
    ahead[h], _, _, miss = run(x[yy.between(1980, 2018)], x[yy.between(2019, 2025)], NEWCOLS)
    lines.append(f"2019-2025, {h} h ahead: 1.6 {miss.mean():.0f} km")
    log(f"      {h} h done: {miss.mean():.0f} km")
joblib.dump({"ahead": ahead, "track": models, "track_cols": NEWCOLS, "radius": radius, "radius_cols": radius_cols,
             "added": ADDED, "train_years": "1980-2018", "compared_on": "2001-2018 and 2019-2025",
             "results": lines, "sklearn": sklearn.__version__},
            os.path.join(HERE, "cyclone_track_v1_6.joblib"), compress=3)
print("\n".join(lines))
log("done -> cyclone_track_v1_6.joblib")
