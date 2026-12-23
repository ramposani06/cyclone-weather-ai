"""Train and test the three Version 1 models (settings were chosen on 2013-2018)."""
import os, time, numpy as np, pandas as pd, joblib, sklearn
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as Reg, HistGradientBoostingClassifier as Clf
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
def log(msg): print(f"[{time.time()-T0:4.0f}s] {msg}", flush=True)

log("1/5 loading data (NOAA download may take a few minutes)")
wx = pd.read_csv(os.path.join(HERE, "arco_features_ALL.csv.gz"), parse_dates=["ISO_TIME"])
WX = [c for c in wx.columns if c not in ("SID", "ISO_TIME")]
URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
       "v04r01/access/csv/ibtracs.NA.list.v04r01.csv")
tr = pd.read_csv(URL, skiprows=[1], usecols=["SID","ISO_TIME","LAT","LON","USA_WIND"], low_memory=False)
tr["ISO_TIME"] = pd.to_datetime(tr["ISO_TIME"])
for c in ["LAT","LON","USA_WIND"]:
    tr[c] = pd.to_numeric(tr[c], errors="coerce")
tr = tr.drop_duplicates(["SID","ISO_TIME"])

d = wx.merge(tr, on=["SID","ISO_TIME"])
for h, n in [(-12, "m12"), (-6, "m6"), (24, "p24")]:
    s = tr.copy()
    s["ISO_TIME"] -= pd.Timedelta(hours=h)
    d = d.merge(s.rename(columns={"LAT": f"lat_{n}", "LON": f"lon_{n}", "USA_WIND": f"wind_{n}"}),
                on=["SID","ISO_TIME"], how="left")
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

def split(x):
    y = x.ISO_TIME.dt.year
    return x[y <= 2012], x[y.between(2013, 2018)], x[y.between(1980, 2018)], x[y.between(2019, 2025)]

kw = dict(l2_regularization=1.0, early_stopping=False, random_state=0)
def track_model(): return Reg(max_leaf_nodes=31, learning_rate=0.03, max_iter=600, min_samples_leaf=40, **kw)
def wind_model():  return Reg(loss="absolute_error", max_leaf_nodes=31, learning_rate=0.02, max_iter=600, min_samples_leaf=40, **kw)
def ri_model():    return Clf(max_leaf_nodes=7, learning_rate=0.02, max_iter=300, min_samples_leaf=60, **kw)

log("2/5 track")
_, _, full, test = split(d)
track = [track_model().fit(full[TRACK], full[t]) for t in ("te","tn")]
def km(p): return np.hypot(p[0]-test.te.values, p[1]-test.tn.values).mean()
med = full[BASE].median()
lin = [make_pipeline(StandardScaler(), Ridge(alpha=0.1)).fit(full[BASE].fillna(med), full[t])
       .predict(test[BASE].fillna(med)) for t in ("te","tn")]
res = [f"TRACK ({len(test)} cases)  persistence {km((2*test.e12.values, 2*test.n12.values)):.1f} km | "
       f"no weather {km(lin):.1f} | with weather {km([m.predict(test[TRACK]) for m in track]):.1f}"]

log("3/5 strength")
s = d.dropna(subset=["USA_WIND","wind_p24"])
tr12, va, sfull, stest = split(s)
mae = {}
for cols in (SB, STRENGTH):
    m = wind_model().fit(sfull[cols], sfull.dw)
    mae[len(cols)] = np.abs(m.predict(stest[cols]) - stest.dw.values).mean()
strength = m
res.append(f"STRENGTH  no change {stest.dw.abs().mean():.2f} kt | no weather {mae[len(SB)]:.2f} | with weather {mae[len(STRENGTH)]:.2f}")

log("4/5 rapid intensification")
yva = (va.dw >= 30).values
pv = ri_model().fit(tr12[RI], tr12.dw >= 30).predict_proba(va[RI])[:,1]
def csi(t):
    f = pv >= t
    return (f & yva).sum() / max((f | yva).sum(), 1)
alert = float(max(np.arange(0.03, 0.61, 0.01), key=csi))   # chosen on validation only
ri = ri_model().fit(sfull[RI], sfull.dw >= 30)
p = ri.predict_proba(stest[RI])[:,1]
y, f = (stest.dw >= 30).values, p >= alert
res.append(f"RAPID  alert at {alert*100:.0f}% | caught {(f&y).sum()} of {y.sum()} | false alarms {(f&~y).sum()} | "
           f"AP {average_precision_score(y, p):.3f}")

log("5/5 saving")
joblib.dump({"track": track, "track_cols": TRACK, "strength": strength, "strength_cols": STRENGTH,
             "ri": ri, "ri_cols": RI, "ri_alert": alert, "sklearn": sklearn.__version__},
            os.path.join(HERE, "cyclone_models_v1_retrained.joblib"))
print("\nTEST 2019-2025\n" + "\n".join(res))
log("done")
