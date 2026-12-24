"""Train and test the three models, Version 1.5 (adds longer forecasts, ranges and weakening alerts)."""
import os, time, numpy as np, pandas as pd, joblib, sklearn
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as Reg, HistGradientBoostingClassifier as Clf
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
import land
from extras import Blend, NeuralNet, add_history, HISTORY, PRESSURE

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
def log(msg): print(f"[{time.time()-T0:4.0f}s] {msg}", flush=True)

log("1/5 loading data (NOAA download may take a few minutes)")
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
def blend_track(t):   # 75% boosting with more factors + 25% linear
    boost = Reg(max_leaf_nodes=31, learning_rate=0.02, max_iter=1500, min_samples_leaf=60, **kw).fit(full[TRACK2], full[t])
    line = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=10)).fit(full[TRACK2], full[t])
    return Blend([boost, line], [0.75, 0.25])
track2 = [blend_track(t) for t in ("te","tn")]
km12 = km([m.predict(test[TRACK2]) for m in track2])
TRACK3 = TRACK2 + NEW
TRACK2, TRACK12 = TRACK3, TRACK2
track3 = [blend_track(t) for t in ("te","tn")]
log("    adding the neural network to track")
track4 = [Blend([m, NeuralNet().fit(full[TRACK3], full[t])], [0.5, 0.5]) for m, t in zip(track3, ("te","tn"))]
res = [f"TRACK ({len(test)} cases)  persistence {km((2*test.e12.values, 2*test.n12.values)):.1f} km | "
       f"no weather {km(lin):.1f} | Version 1 {km([m.predict(test[TRACK]) for m in track]):.1f} | "
       f"Version 1.2 {km12:.1f} | Version 1.3 {km([m.predict(test[TRACK3]) for m in track3]):.1f} | "
       f"Version 1.4 {km([m.predict(test[TRACK3]) for m in track4]):.1f}"]

log("3/5 land factor (uses the track model's own forecasts)")
def add_land(fit, other):
    """Forecast paths for training rows come from models that did not see that storm."""
    east, north = pd.Series(0.0, index=fit.index), pd.Series(0.0, index=fit.index)
    oe, on = np.zeros(len(other)), np.zeros(len(other))
    for target, mine, theirs in (("te", east, oe), ("tn", north, on)):
        for a, b in GroupKFold(5).split(fit, groups=fit.SID):
            mine.iloc[b] = track_model().fit(fit[TRACK].iloc[a], fit[target].iloc[a]).predict(fit[TRACK].iloc[b])
        theirs[:] = track_model().fit(fit[TRACK], fit[target]).predict(other[TRACK])
    join = lambda x, e, n: pd.concat([x.reset_index(drop=True),
                                      land.features(knn, x.LAT, x.LON, e, n)], axis=1)
    return join(fit, east, north), join(other, oe, on)

tr12, va = add_land(*split(d)[:2])
sfull, stest = add_land(full, test)
def wind_rows(x): return x.dropna(subset=["USA_WIND","wind_p24"])
tr12, va, sfull, stest = map(wind_rows, (tr12, va, sfull, stest))

log("4/5 strength and rapid intensification")
mae = {}
for name, cols in (("none", SB), ("v11", STRENGTH + land.NAMES), ("v12", STRENGTH + land.NAMES + PRESSURE), ("v13", STRENGTH + land.NAMES + PRESSURE + NEW)):
    m = wind_model().fit(sfull[cols], sfull.dw)
    mae[name] = np.abs(m.predict(stest[cols]) - stest.dw.values).mean()
strength_cols = cols
log("    adding the neural network to wind strength")
strength = Blend([m, NeuralNet().fit(sfull[cols], sfull.dw)], [0.7, 0.3])
mae["v14"] = np.abs(strength.predict(stest[cols]) - stest.dw.values).mean()
res.append(f"STRENGTH  no change {stest.dw.abs().mean():.2f} kt | no weather {mae['none']:.2f} | "
           f"Version 1.1 {mae['v11']:.2f} | Version 1.2 {mae['v12']:.2f} | Version 1.3 {mae['v13']:.2f} | Version 1.4 {mae['v14']:.2f}")

def forest():
    return make_pipeline(SimpleImputer(), ExtraTreesClassifier(n_estimators=400, min_samples_leaf=10,
                                                               max_features=0.4, n_jobs=-1, random_state=0))
def fit_ri(x, cols, version):
    y = x.dw >= 30
    boost = ri_model().fit(x[cols], y)
    return boost if version == "1.1" else Blend([boost, forest().fit(x[cols], y)], [0.5, 0.5])

yva, y = (va.dw >= 30).values, (stest.dw >= 30).values
for version, cols in (("1.1", RI + land.NAMES), ("1.2", RI + land.NAMES + PRESSURE)):
    pv = fit_ri(tr12, cols, version).predict_proba(va[cols])[:,1]
    def csi(t):
        f = pv >= t
        return (f & yva).sum() / max((f | yva).sum(), 1)
    alert = float(max(np.arange(0.03, 0.61, 0.01), key=csi))   # chosen on 2013-2018 only
    ri, ri_cols = fit_ri(sfull, cols, version), cols
    p = ri.predict_proba(stest[cols])[:,1]
    f = p >= alert
    res.append(f"RAPID Version {version}  alert at {alert*100:.0f}% | caught {(f&y).sum()} of {y.sum()} | "
               f"false alarms {(f&~y).sum()} | AP {average_precision_score(y, p):.3f}")

# ---------- Version 1.5: longer forecasts, ranges, rapid weakening ----------
log("    Version 1.5 part 1 of 3: 12, 48 and 72 hour forecasts (about 2 more minutes)")
cols_t = list(dict.fromkeys(TRACK3))
cols_a = [c for c in dict.fromkeys(strength_cols) if c not in land.NAMES]
def track14(x, out):   # the 24 h track recipe, for any target and training years
    return [Blend([Blend([Reg(max_leaf_nodes=31, learning_rate=0.02, max_iter=1500, min_samples_leaf=60, **kw).fit(x[cols_t], x[t]),
                          make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=10)).fit(x[cols_t], x[t])], [0.75, 0.25]),
                   NeuralNet().fit(x[cols_t], x[t])], [0.5, 0.5]) for t in out]
def wind14(x, cols):
    return Blend([wind_model().fit(x[cols], x.dw), NeuralNet().fit(x[cols], x.dw)], [0.7, 0.3])
ahead, extra_res = {}, []
for h in (12, 48, 72):
    s = tr[["SID","ISO_TIME","LAT","LON","USA_WIND"]].rename(columns={"LAT": "lat_h", "LON": "lon_h", "USA_WIND": "wind_h"})
    s["ISO_TIME"] = s["ISO_TIME"] - pd.Timedelta(hours=h)
    x = d.drop(columns=["te","tn","dw"]).merge(s, on=["SID","ISO_TIME"])
    x["te"], x["tn"] = move(x.LAT, x.LON, x.lat_h, x.lon_h)
    x["dw"] = x.wind_h - x.USA_WIND
    x = x.dropna(subset=["te","tn"])
    a, b = x[x.ISO_TIME.dt.year <= 2018], x[x.ISO_TIME.dt.year >= 2019]
    mt = track14(a, ("te","tn"))
    a2, b2 = a.dropna(subset=["dw","USA_WIND"]), b.dropna(subset=["dw","USA_WIND"])
    mw = wind14(a2, cols_a)
    ahead[h] = {"track": mt, "wind": mw}
    err = np.hypot(mt[0].predict(b[cols_t]) - b.te, mt[1].predict(b[cols_t]) - b.tn).mean()
    kt = np.abs(mw.predict(b2[cols_a]) - b2.dw).mean()
    extra_res.append(f"AHEAD {h}h  track {err:.0f} km (simple guess {np.hypot(h/12*b.e12-b.te, h/12*b.n12-b.tn).mean():.0f}) | wind {kt:.2f} kt (no change {b2.dw.abs().mean():.2f})")

log("    Version 1.5 part 2 of 3: ranges, learned from forecasts on unseen years (about 3 more minutes)")
track_rows, wind_past = [], []
for a, b in ((2001, 2006), (2007, 2012), (2013, 2018)):
    past, later = d[d.ISO_TIME.dt.year < a], d[d.ISO_TIME.dt.year.between(a, b)]
    mt = track14(past, ("te","tn"))
    e, n = (m.predict(later[cols_t]) for m in mt)
    track_rows.append(later.assign(fe=e, fn=n, miss=np.hypot(e - later.te, n - later.tn)))
    p2, l2 = map(wind_rows, add_land(past, later))
    f = wind14(p2, strength_cols).predict(l2[strength_cols])
    wind_past.append(l2.assign(fw=f, left=l2.dw - f))
    log(f"      years {a}-{b} done")
A, C = pd.concat(track_rows), pd.concat(wind_past)
def quantile(q, x, cols, target):
    return Reg(loss="quantile", quantile=q, max_leaf_nodes=7, learning_rate=0.02, max_iter=400, min_samples_leaf=80, **kw).fit(x[cols], x[target])
radius_cols, spread_cols = cols_t + ["fe","fn"], list(dict.fromkeys(strength_cols)) + ["fw"]
radius = quantile(0.9, A, radius_cols, "miss")
low, high = quantile(0.1, C, spread_cols, "left"), quantile(0.9, C, spread_cols, "left")
T = test.assign(fe=track4[0].predict(test[TRACK3]), fn=track4[1].predict(test[TRACK3]))
miss = np.hypot(T.fe - T.te, T.fn - T.tn)
extra_res.append(f"RANGE track: storm inside the circle {np.mean(miss <= radius.predict(T[radius_cols]))*100:.0f}% of the time (aim 90%)")
W = stest.assign(fw=strength.predict(stest[strength_cols]))
left = W.dw - W.fw
inside = (left >= low.predict(W[spread_cols])) & (left <= high.predict(W[spread_cols]))
extra_res.append(f"RANGE wind: real wind inside {inside.mean()*100:.0f}% of the time (aim 80%), only {inside[W.dw >= 30].mean()*100:.0f}% during rapid strengthening")

log("    Version 1.5 part 3 of 3: rapid weakening")
wcols = RI + land.NAMES + PRESSURE
def fit_weak(x):
    y = x.dw <= -30
    return Blend([ri_model().fit(x[wcols], y), forest().fit(x[wcols], y)], [0.5, 0.5])
pv, yw = fit_weak(tr12).predict_proba(va[wcols])[:,1], (va.dw <= -30).values
weak_alert = float(max(np.arange(0.03, 0.61, 0.01), key=lambda t: ((pv >= t) & yw).sum() / max(((pv >= t) | yw).sum(), 1)))
weak = fit_weak(sfull)
f, y = weak.predict_proba(stest[wcols])[:,1] >= weak_alert, (stest.dw <= -30).values
extra_res.append(f"WEAKENING alert at {weak_alert*100:.0f}% | caught {(f&y).sum()} of {y.sum()} | false alarms {(f&~y).sum()}")
extra = {"ahead": ahead, "ahead_track_cols": cols_t, "ahead_wind_cols": cols_a,
         "radius": radius, "radius_cols": radius_cols, "low": low, "high": high, "spread_cols": spread_cols,
         "weak": weak, "weak_cols": wcols, "weak_alert": weak_alert}

log("5/5 saving")
joblib.dump(extra, os.path.join(HERE, "cyclone_extra_v1_5.joblib"), compress=3)   # separate file: GitHub web uploads stop at 25 MB
joblib.dump({"track": track4, "track_cols": TRACK3, "track_land": track, "track_land_cols": TRACK,
             "strength": strength, "strength_cols": strength_cols, "ri": ri, "ri_cols": ri_cols,
             "ri_alert": alert, "land": knn, "sklearn": sklearn.__version__},
            os.path.join(HERE, "cyclone_models_v1_4.joblib"), compress=3)
print("\nTEST 2019-2025 (these years were already seen)\n" + "\n".join(res + extra_res))
log("done")
