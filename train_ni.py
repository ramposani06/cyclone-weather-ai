"""North Indian Ocean: compare training on Atlantic data, Indian Ocean data, and both.
Settings were chosen on 2013-2018 (trained to 2012). The test is 2019-2025 (trained to 2018)."""
import os, time, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as Reg, HistGradientBoostingClassifier as Clf, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
import land
from extras import Blend, add_history, HISTORY, PRESSURE

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
def log(m): print(f"[{time.time()-T0:4.0f}s] {m}", flush=True)
def read(f): return pd.read_csv(os.path.join(HERE, f), parse_dates=["ISO_TIME"], low_memory=False)

def move(la1, lo1, la2, lo2):   # km east, km north
    dlo = (lo2 - lo1 + 180) % 360 - 180
    return dlo*111.2*np.cos(np.radians((la1+la2)/2)), (la2-la1)*111.2

def build(wx, tk):
    """Weather factors + storm records -> one table with inputs and answers."""
    c = tk[["SID","ISO_TIME","LAT","LON","USA_WIND"]]; pr = tk[["SID","ISO_TIME","USA_PRES"]]
    x = wx.merge(c, on=["SID","ISO_TIME"])
    for h, n in [(-12,"m12"), (-6,"m6"), (24,"p24")]:
        s = c.copy(); s["ISO_TIME"] -= pd.Timedelta(hours=h)
        x = x.merge(s.rename(columns={"LAT": f"lat_{n}", "LON": f"lon_{n}", "USA_WIND": f"wind_{n}"}), on=["SID","ISO_TIME"], how="left")
    x = x.merge(pr, on=["SID","ISO_TIME"], how="left")
    for h in (12, 18, 24):
        s = c[["SID","ISO_TIME","USA_WIND"]].merge(pr, on=["SID","ISO_TIME"]); s["ISO_TIME"] += pd.Timedelta(hours=h)
        x = x.merge(s.rename(columns={"USA_WIND": f"wind_l{h}", "USA_PRES": f"pres_l{h}"}), on=["SID","ISO_TIME"], how="left")
    x = x.dropna(subset=["LAT","LON","lat_m12","lon_m12","lat_p24","lon_p24"]).reset_index(drop=True)
    x["e12"], x["n12"] = move(x.lat_m12, x.lon_m12, x.LAT, x.LON)
    x["e6"], x["n6"] = move(x.lat_m6, x.lon_m6, x.LAT, x.LON)
    x["te"], x["tn"] = move(x.LAT, x.LON, x.lat_p24, x.lon_p24)
    x["wind_change"] = x.USA_WIND - x.wind_m12
    x["wind_change6"] = x.USA_WIND - x.wind_m6
    x["dw"] = x.wind_p24 - x.USA_WIND
    x = add_history(x)
    doy = x.ISO_TIME.dt.dayofyear
    x["sin_day"], x["cos_day"] = np.sin(2*np.pi*doy/365), np.cos(2*np.pi*doy/365)
    x["sst_missing"] = x.sst_c.isna().astype(int)
    x["room"] = (28.2 + 55.8*np.exp(0.1813*(x.sst_c_mean200 - 30)))*1.944 - x.USA_WIND
    return x

log("loading data (the NOAA Atlantic download may take a few minutes)")
URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
       "v04r01/access/csv/ibtracs.NA.list.v04r01.csv")
na = pd.read_csv(URL, skiprows=[1], usecols=["SID","ISO_TIME","LAT","LON","USA_WIND","USA_PRES","DIST2LAND"], low_memory=False)
na["ISO_TIME"] = pd.to_datetime(na["ISO_TIME"])
ni = read("ni_tracks.csv.gz")
for t in (na, ni):
    for col in ["LAT","LON","USA_WIND","USA_PRES","DIST2LAND"]:
        t[col] = pd.to_numeric(t[col], errors="coerce")
na, ni = na.drop_duplicates(["SID","ISO_TIME"]), ni.drop_duplicates(["SID","ISO_TIME"])
knn_na, knn_ni = land.lookup(na), land.lookup(ni)
wx = read("arco_features_ALL.csv.gz")
wind = read("wind_factors.csv.gz")
WX = [c for c in wx.columns if c not in ("SID","ISO_TIME")]
NEW = [c for c in wind.columns if c not in ("SID","ISO_TIME")]
atl = build(wx.merge(wind, on=["SID","ISO_TIME"], how="left"), na)
ind = build(read("ni_features.csv.gz"), ni)

BASE = ["LAT","LON","e12","n12","e6","n6","USA_WIND","wind_change","sin_day","cos_day"]
steer = [c for c in WX if c[:2] in ("u2","u5","u7","u8","v2","v5","v7","v8") or c.startswith("steer")]
TRACK = BASE + steer + [c for c in WX if c.startswith("z500")]
FULL = TRACK + [c for c in WX if c not in TRACK] + HISTORY + NEW
STRENGTH = BASE + ["wind_change6"] + WX + ["sst_missing"]
SC = STRENGTH + land.NAMES + PRESSURE + NEW
RC = STRENGTH + ["room"] + land.NAMES + PRESSURE

kw = dict(l2_regularization=1.0, early_stopping=False, random_state=0)
def track_model(): return Reg(max_leaf_nodes=31, learning_rate=0.03, max_iter=600, min_samples_leaf=40, **kw)
def wind_model():  return Reg(loss="absolute_error", max_leaf_nodes=31, learning_rate=0.02, max_iter=600, min_samples_leaf=40, **kw)
def ri_model():    return Clf(max_leaf_nodes=7, learning_rate=0.02, max_iter=300, min_samples_leaf=60, **kw)
def forest():      return make_pipeline(SimpleImputer(), ExtraTreesClassifier(n_estimators=400, min_samples_leaf=10, max_features=0.4, n_jobs=-1, random_state=0))

def err(e, n, f): return np.hypot(np.asarray(e) - f.te.values, np.asarray(n) - f.tn.values)
def with_land(f, k, e, n): return pd.concat([f.reset_index(drop=True), land.features(k, f.LAT, f.LON, e, n)], axis=1)

def evaluate(last, first_ev, last_ev, title, alerts):
    year = lambda f: f.ISO_TIME.dt.year
    a, b = atl[year(atl).between(1980, last)].reset_index(drop=True), ind[year(ind) <= last].reset_index(drop=True)
    ev = ind[year(ind).between(first_ev, last_ev)].reset_index(drop=True)
    lines = []
    for name, parts in (("Atlantic only", [(a, knn_na)]), ("Indian only", [(b, knn_ni)]), ("Atlantic + Indian", [(a, knn_na), (b, knn_ni)])):
        log(f"{title}: training {name}")
        tr = pd.concat([p for p, _ in parts], ignore_index=True)
        boost = [Reg(max_leaf_nodes=31, learning_rate=0.02, max_iter=1500, min_samples_leaf=60, **kw).fit(tr[FULL], tr[t]) for t in ("te","tn")]
        lin = [make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=10)).fit(tr[FULL], tr[t]) for t in ("te","tn")]
        full = [Blend([m, n], [0.75, 0.25]) for m, n in zip(boost, lin)]
        km = err(full[0].predict(ev[FULL]), full[1].predict(ev[FULL]), ev).mean()
        # land factor: training paths come from models that did not see that storm
        oe, on = np.zeros(len(tr)), np.zeros(len(tr))
        for i, j in GroupKFold(5).split(tr, groups=tr.SID):
            for t, out in (("te", oe), ("tn", on)):
                out[j] = track_model().fit(tr[TRACK].iloc[i], tr[t].iloc[i]).predict(tr[TRACK].iloc[j])
        pieces, start = [], 0
        for p, k in parts:
            pieces.append(with_land(p, k, oe[start:start+len(p)], on[start:start+len(p)])); start += len(p)
        L = pd.concat(pieces, ignore_index=True).dropna(subset=["USA_WIND","wind_p24"])
        move_ev = [track_model().fit(tr[TRACK], tr[t]).predict(ev[TRACK]) for t in ("te","tn")]
        E = with_land(ev, knn_ni, *move_ev).dropna(subset=["USA_WIND","wind_p24"])
        kt = np.abs(wind_model().fit(L[SC], L.dw).predict(E[SC]) - E.dw.values).mean()
        ri_train, y = L.dw >= 30, (E.dw >= 30).values
        p = (ri_model().fit(L[RC], ri_train).predict_proba(E[RC])[:,1] + forest().fit(L[RC], ri_train).predict_proba(E[RC])[:,1]) / 2
        if name not in alerts:   # alert level: chosen on 2013-2018 only
            alerts[name] = float(max(np.arange(0.03, 0.61, 0.01), key=lambda t: ((p >= t) & y).sum() / max(((p >= t) | y).sum(), 1)))
        f = p >= alerts[name]
        lines.append(f"  {name:18s} track {km:6.1f} km | wind {kt:5.2f} kt | rapid caught {(f&y).sum()} of {y.sum()}, false {(f&~y).sum()}, AP {average_precision_score(y, p):.3f}")
    lines.insert(0, f"  {'Simple guess':18s} track {err(2*ev.e12, 2*ev.n12, ev).mean():6.1f} km | wind {np.abs(E.dw).mean():5.2f} kt")
    return f"\n{title} ({len(ev)} cases)\n" + "\n".join(lines)

alerts = {}
choose = evaluate(2012, 2013, 2018, "CHOOSING 2013-2018", alerts)
test = evaluate(2018, 2019, 2025, "TEST 2019-2025", alerts)
print(choose); print(test)
log("done")
