"""Can NHC's track errors be predicted and corrected? Rules: CHANGELOG Step 48.
Needs train_v1_8.py and get_nhc.py to have been run. Then:  python test_nhc_fix.py"""
import os, joblib, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

_read = pd.read_csv
def _with_new(path, *a, **k):
    d = _read(path, *a, **k)
    ends = {"forecast_features.csv.gz": "new_straight.csv.gz", "forecast_follow.csv.gz": "new_follow.csv.gz"}
    name = os.path.basename(str(path))
    if name in ends:
        d = pd.concat([d, _read(os.path.join(os.path.dirname(str(path)), ends[name]), *a, **k)[d.columns]], ignore_index=True)
    return d
pd.read_csv = _with_new
import data_v1_8 as D
here = lambda f: os.path.join(D.HERE, f)

def km_en(la0, lo0, la1, lo1):          # movement east, north in km
    q = (lo1 - lo0 + 180) % 360 - 180
    return q*111.2*np.cos(np.radians((la0 + la1)/2)), (la1 - la0)*111.2

# NHC official forecasts, matched to storms (same rule as test_new.py)
n = _read(here("nhc_forecasts.csv.gz"))
n["ISO_TIME"] = pd.to_datetime(n.init.astype(str), format="%Y%m%d%H")
at = n[n.tech == "CARQ"][["storm", "ISO_TIME", "lat", "lon"]].drop_duplicates(["storm", "ISO_TIME"])
m = at.merge(D.tr[["SID", "ISO_TIME", "LAT", "LON"]], on="ISO_TIME")
m["gap"] = np.hypot(*km_en(m.LAT, m.LON, m.lat, m.lon))
m = m[m.gap < 150].sort_values("gap").drop_duplicates(["storm", "ISO_TIME"])
ok = n[n.vmax > 0]
both = ok[ok.tech == "OFCL"].merge(ok[ok.tech == "OCD5"][["storm", "init", "tau"]], on=["storm", "init", "tau"])
nhc = both.merge(m[["storm", "ISO_TIME", "SID"]].assign(la0=m.lat, lo0=m.lon), on=["storm", "ISO_TIME"])
nhc = nhc[["SID", "ISO_TIME", "tau", "lat", "lon", "la0", "lo0"]].drop_duplicates(["SID", "ISO_TIME", "tau"])
tr = _read(here("storms_NA_clean.csv.gz"), usecols=["SID", "ISO_TIME", "NATURE"], parse_dates=["ISO_TIME"])
tropical = tr[tr.NATURE.isin(["TS", "SS"])][["SID", "ISO_TIME"]].drop_duplicates().assign(q=1)

M8 = joblib.load(here("cyclone_track_v1_8.joblib"))["ahead"]
data = {}
for h in (12, 24, 48, 72):
    x, _, cols = D.rows(h)
    y = x.ISO_TIME.dt.year
    t = x[y.isin([2019, 2020, 2021, 2022, 2024, 2025]) & x.has].copy()
    t["year"] = t.ISO_TIME.dt.year
    e = pd.Series(0.0, t.index); nn = e.copy()
    for year in (2019, 2020):
        mod = D.fit(x[(y <= 2020) & (y != year)], M8[h]["cols"])
        q = t.year == year
        e[q], nn[q] = [k.predict(t.loc[q, M8[h]["cols"]]) for k in mod]
    q = t.year > 2020
    e[q], nn[q] = [k.predict(t.loc[q, M8[h]["cols"]]) for k in M8[h]["track"]]
    t["our_e"], t["our_n"] = e, nn
    z = t.merge(nhc[nhc.tau == h], on=["SID", "ISO_TIME"])
    then = z[["SID", "ISO_TIME"]].merge(tropical, how="left").q.notna().values
    after = z[["SID"]].assign(ISO_TIME=z.ISO_TIME + pd.Timedelta(hours=h)).merge(tropical, how="left").q.notna().values
    z = z[then & after].reset_index(drop=True)
    z["nhc_e"], z["nhc_n"] = km_en(z.la0, z.lo0, z.lat, z.lon)          # NHC's forecast movement
    z["err_e"], z["err_n"] = km_en(z.lat_h, z.lon_h, z.lat, z.lon)      # NHC minus truth
    z["ours"] = np.hypot(z.our_e - z.te, z.our_n - z.tn)
    z["nhc"] = np.hypot(z.err_e, z.err_n)
    z["d_e"], z["d_n"] = z.our_e - z.nhc_e, z.our_n - z.nhc_n
    data[h] = (z, list(M8[h]["cols"]))
    print(f"{h} h ready: {len(z)} cases", flush=True)

def correction(method, a, b, cols):
    """Learn on a, return the (east, north) correction to add to NHC for b."""
    target = [-a.err_e.values, -a.err_n.values]
    if method == "A":
        d = a[["d_e", "d_n"]].values.ravel(); t = np.column_stack(target).ravel()
        w = float(d @ t / (d @ d))
        return w*b.d_e.values, w*b.d_n.values
    feats = ["d_e", "d_n", "nhc_e", "nhc_n", "LAT", "LON", "e12", "n12"]
    out = []
    for t in target:
        if method == "B":
            mean, sd = a[feats].mean(), a[feats].std().replace(0, 1)
            mod = Ridge(alpha=100).fit(((a[feats] - mean)/sd).fillna(0), t)
            out.append(mod.predict(((b[feats] - mean)/sd).fillna(0)))
        else:
            f = feats + [c for c in cols if c not in feats]
            mod = HistGradientBoostingRegressor(loss="absolute_error", max_depth=2, max_iter=80, learning_rate=0.03,
                                                min_samples_leaf=60, l2_regularization=5, random_state=0).fit(a[f], t)
            out.append(mod.predict(b[f]))
    return out

def fixed(b, c): return np.hypot(b.err_e + c[0], b.err_n + c[1])

lines = ["Step 48: correcting NHC. Track km, lower is better.", "", "Choosing on 2019-2022 (leave one year out)",
         "  ahead cases    NHC    1.8 |      A      B      C"]
rel = {k: [] for k in "ABC"}
for h, (z, cols) in data.items():
    dev = z[z.year <= 2022]
    res = {k: pd.concat([fixed(dev[dev.year == v], correction(k, dev[dev.year != v], dev[dev.year == v], cols))
                         for v in (2019, 2020, 2021, 2022)]).mean() for k in "ABC"}
    for k in "ABC": rel[k].append(res[k]/dev.nhc.mean())
    lines.append(f"  {h:3d} h {len(dev):5d} {dev.nhc.mean():6.1f} {dev.ours.mean():6.1f} | " + " ".join(f"{res[k]:6.1f}" for k in "ABC"))
    print(lines[-1], flush=True)
best = min("ABC", key=lambda k: np.mean(rel[k]))
lines += [f"Chosen: {best}", "", "Check on 2024-2025", "  ahead cases storms    NHC   fixed | change, 95% range, storms better/worse"]
rng = np.random.default_rng(0)
for h, (z, cols) in data.items():
    a, b = z[z.year <= 2022], z[z.year >= 2024].copy()
    b["fixed"] = fixed(b, correction(best, a, b, cols))
    s = b.assign(d=b.fixed - b.nhc).groupby("SID").d.agg(["sum", "count"]); i = rng.integers(0, len(s), (4000, len(s)))
    lo, hi = np.percentile(s["sum"].values[i].sum(1)/s["count"].values[i].sum(1), [2.5, 97.5])
    lines.append(f"  {h:3d} h {len(b):5d} {len(s):6d} {b.nhc.mean():6.1f} {b.fixed.mean():7.1f} | {b.fixed.mean()-b.nhc.mean():+6.1f} ({lo:+.1f} to {hi:+.1f}) {(s['sum']<0).sum()}/{(s['sum']>0).sum()}")

lines += ["", "Where errors are larger, 2019-2022, 72 h (km)", "  group                      cases   NHC    1.8"]
z = data[72][0]; z = z[z.year <= 2022]
groups = {"all": z.LAT > -99, "south of 20N": z.LAT < 20, "20N to 30N": (z.LAT >= 20) & (z.LAT < 30), "north of 30N": z.LAT >= 30,
          "moving west": z.e12 < 0, "moving east": z.e12 >= 0,
          "turns (path bends > 500 km)": np.hypot(z.te - z.e12*6, z.tn - z.n12*6) > 500,
          "slow now (< 150 km in 12 h)": np.hypot(z.e12, z.n12) < 150, "fast now (>= 300 km in 12 h)": np.hypot(z.e12, z.n12) >= 300}
for k, q in groups.items():
    lines.append(f"  {k:27s} {q.sum():5d} {z.nhc[q].mean():5.0f} {z.ours[q].mean():6.0f}")
lines += ["", "NHC average miss direction at 72 h, 2019-2022: %+.0f km east, %+.0f km north" % (z.err_e.mean(), z.err_n.mean())]
text = "\n".join(lines)
open(here("results_nhc_fix.txt"), "w").write(text + "\n")
print("\n" + text)
