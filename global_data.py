"""All-ocean storm table (Steps 75-76). South of the equator is mirrored north-south. Forecast-era data only, no ERA5."""
import os, warnings, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as Reg
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from extras import Blend, NeuralNet
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
def read(name):
    return pd.read_csv(os.path.join(HERE, name), keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])

def move(la1, lo1, la2, lo2):   # km east, km north
    d = (lo2 - lo1 + 180) % 360 - 180
    return d*111.2*np.cos(np.radians((la1+la2)/2)), (la2-la1)*111.2

T = read("global_storms.csv.gz")
def shifted(x, hours, cols):
    """Storm records `hours` after each row of x (negative = before)."""
    s = T[["SID","ISO_TIME"] + cols].copy(); s["ISO_TIME"] -= pd.Timedelta(hours=hours)
    return x[["SID","ISO_TIME"]].merge(s, on=["SID","ISO_TIME"], how="left")

BASINS = ["NA","EP","WP","NI","SI","SP"]
def build(F):
    """Storm-record inputs for each forecast-wind row."""
    x = F.merge(T[["SID","ISO_TIME","LAT","LON","USA_WIND","USA_PRES","DIST2LAND"]], on=["SID","ISO_TIME"], how="left")
    sign = np.where(x.south == 1, -1.0, 1.0)
    x["true_lat"] = x.LAT; x["LAT"] = sign*x.LAT
    for n in (6, 12):
        p = shifted(x, -n, ["LAT","LON"])
        x[f"e{n}"], x[f"n{n}"] = move(sign*p.LAT.values, p.LON.values, x.LAT, x.LON)
    for n in (6, 12, 18, 24):
        p = shifted(x, -n, ["USA_WIND","USA_PRES"])
        x[f"wind_change{n}"] = x.USA_WIND - p.USA_WIND.values
        x[f"pres_change{n}"] = x.USA_PRES - p.USA_PRES.values
    day = x.ISO_TIME.dt.dayofyear + np.where(x.south == 1, 182, 0)          # same season in both hemispheres
    x["sin_day"], x["cos_day"] = np.sin(2*np.pi*day/365), np.cos(2*np.pi*day/365)
    x = x[x.e12.notna()].reset_index(drop=True)
    for b in BASINS:
        x[f"basin_{b}"] = (x.BASIN == b).astype(int)
    return x
x = build(read("global_follow.csv.gz"))

STORM = (["LAT","LON","e12","n12","e6","n6","USA_WIND","USA_PRES","DIST2LAND","sin_day","cos_day","run_age_h"]
         + [f"wind_change{n}" for n in (6,12,18,24)] + [f"pres_change{n}" for n in (6,12,18,24)])
BASIN_COLS = [f"basin_{b}" for b in BASINS] + ["south"]

def lead(c): return int(c.split("follow")[-1]) if "follow" in c else 0

def winds(fc, h):
    """1.8-style wind inputs from one reading of the forecast (columns fc_*)."""
    cols = [c for c in fc.columns if c.startswith("fc_") and lead(c) <= h and not c.startswith(("fc_lat","fc_lon"))]
    new = {}
    for k in ("steer_u","steer_v","u500","v500","u700","v700","u850","v850"):
        path = [f"fc_{k}_here0"] + [f"fc_{k}_follow{a}" for a in (12,24,36,48,60,72) if a <= h]
        new[f"f_km_{k}"] = fc[path].mean(axis=1)*3.6*h
    return pd.concat([fc[cols], pd.DataFrame(new, index=fc.index)], axis=1)

def rows(h):
    """Storm times with the true movement h hours ahead (te, tn) and the first-reading inputs."""
    p = shifted(x, h, ["LAT","LON"])
    sg = np.where(x.south == 1, -1.0, 1.0)
    te, tn = move(x.LAT.values, x.LON.values, sg*p.LAT.values, p.LON.values)
    w = winds(x, h)
    end_e, end_n = move(x.LAT, x.LON, x[f"fc_lat_follow{h}"], x[f"fc_lon_follow{h}"])
    w["f_east"], w["f_north"] = end_e, end_n
    y = pd.concat([x[["SID","ISO_TIME","BASIN"] + STORM + BASIN_COLS], w], axis=1)
    y["te"], y["tn"] = te, tn
    keep = y.te.notna()
    return y[keep].reset_index(drop=True), STORM + list(w.columns), keep.values

kw = dict(l2_regularization=1.0, early_stopping=False, random_state=0)
def fit(d, cols):   # same model recipe as Versions 1.8 and 2.0
    return [Blend([Blend([Reg(max_leaf_nodes=31, learning_rate=0.02, max_iter=1500, min_samples_leaf=60, **kw).fit(d[cols], d[t]),
                          make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=10)).fit(d[cols], d[t])], [0.75, 0.25]),
                   NeuralNet().fit(d[cols], d[t])], [0.5, 0.5]) for t in ("te","tn")]
