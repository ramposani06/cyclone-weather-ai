"""Which factors matter most? Shuffle one group of inputs at a time and see how much the track error grows.
Tested on 2021-2022, which neither model trained on. Needs train_v1_8.py run and storm_centers.csv.gz.
Run:  python importance.py"""
import os, joblib, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import data_v1_8 as D
here = lambda f: os.path.join(D.HERE, f)
REC = ["LAT", "LON", "e12", "n12", "e6", "n6", "USA_WIND", "wind_change", "sin_day", "cos_day", "dw18", "dw24", "speed", "accel"]

def group(c):
    if c.startswith("ct_"): return "ECMWF found storm path"
    if c in ("e12", "n12", "e6", "n6", "speed", "accel"): return "storm's past movement"
    if c in ("LAT", "LON"): return "storm position"
    if c in ("USA_WIND", "USA_PRES", "dpres12", "wind_change", "dw18", "dw24"): return "storm strength"
    if c in ("sin_day", "cos_day"): return "time of year"
    if c == "run_age_h": return "forecast age"
    when = "forecast" if c.startswith(("fc_", "f_")) else "past (ERA5)"
    if "200" in c and "shear" not in c and "diff" not in c and "disc" not in c: return f"{when} high winds (200 hPa)"
    if "shear" in c or "diff" in c: return f"{when} wind shear"
    if "z500" in c: return f"{when} height (ridges, troughs)"
    if "rh" in c.replace("north", ""): return f"{when} humidity"
    if "sst" in c or "msl" in c: return f"{when} sea temperature and pressure"
    if "vort" in c or c.startswith("w") and c[1:2].isdigit(): return f"{when} spin and rising air"
    return f"{when} steering winds (low and middle)"

rng = np.random.default_rng(0)
def score(t, cols, predict):
    base = predict(t).mean()
    rows = {}
    for name in sorted({group(c) for c in cols}):
        use = [c for c in cols if group(c) == name]
        grow = []
        for _ in range(5):
            s = t.copy()
            s[use] = t[use].values[rng.permutation(len(t))]
            grow.append(predict(s).mean() - base)
        rows[name] = (np.mean(grow), len(use))
    return base, sorted(rows.items(), key=lambda kv: -kv[1][0])

C = pd.read_csv(here("storm_centers.csv.gz"), parse_dates=["ISO_TIME"])
M8 = joblib.load(here("cyclone_track_v1_8.joblib"))["ahead"]
lines = []
for h in (24, 72):
    x, _, cols = D.rows(h)
    x = x.merge(C, on=["SID", "ISO_TIME"], how="left")
    extra = []
    for a in range(12, h + 1, 12):
        x[f"ct_east{a}"], x[f"ct_north{a}"] = D.D7.move(x.ct_lat_0, x.ct_lon_0, x[f"ct_lat_{a}"], x[f"ct_lon_{a}"])
        x[f"ct_dp{a}"] = x[f"ct_p_{a}"] - x.ct_p_0
        extra += [f"ct_east{a}", f"ct_north{a}", f"ct_dp{a}"]
    extra.append("ct_p_0")
    y = x.ISO_TIME.dt.year
    t = x[y.isin([2021, 2022]) & x.has]

    use8 = M8[h]["cols"]
    err8 = lambda s: np.hypot(M8[h]["track"][0].predict(s[use8]) - s.te, M8[h]["track"][1].predict(s[use8]) - s.tn)
    full = [c for c in cols if c in REC or c.startswith(("fc_", "f_")) or c == "run_age_h"] + extra
    q = x[(y <= 2020) & x[f"ct_east{h}"].notna()].copy()
    q["te"] = q.te - q[f"ct_east{h}"]; q["tn"] = q.tn - q[f"ct_north{h}"]
    corr = D.fit(q, full)
    found = t[t[f"ct_east{h}"].notna()]           # cases where the storm was found
    errn = lambda s: np.hypot(s[f"ct_east{h}"] + corr[0].predict(s[full]) - s.te, s[f"ct_north{h}"] + corr[1].predict(s[full]) - s.tn)
    for label, data, c, fn in (("Version 1.8", t, use8, err8), ("New live-style version", found, full, errn)):
        base, ranked = score(data, c, fn)
        lines += [f"\n{label}, {h} h: error {base:.0f} km on {len(data)} cases. Extra error when a group is shuffled:"]
        lines += [f"  {name:40s} +{v:6.1f} km   ({n} inputs)" for name, (v, n) in ranked]
        print("\n".join(lines[-len(ranked)-1:]), flush=True)
open(here("results_importance.txt"), "w").write("\n".join(lines).strip() + "\n")
