"""Loads the same storm table and factors as Version 1.6, without changing train_v1_6.py."""
import os, warnings, pandas as pd
import forecast
HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "train_v1_6.py")) as f:
    code = f.read()
base = {"__file__": os.path.join(HERE, "train_v1_6.py"), "__name__": "v16"}
exec(code[:code.index("y = d.ISO_TIME.dt.year")], base)
d, tr, move, fit, COLS16 = (base[k] for k in ("d", "tr", "move", "fit", "NEWCOLS"))

def rows(h):
    """One row per storm time, with the true movement h hours ahead (te, tn) and the forecast factors."""
    f = tr[["SID","ISO_TIME","LAT","LON"]].rename(columns={"LAT": "lat_h", "LON": "lon_h"})
    f["ISO_TIME"] = f["ISO_TIME"] - pd.Timedelta(hours=h)
    x = d.drop(columns=["te","tn"]).merge(f, on=["SID","ISO_TIME"])
    x["te"], x["tn"] = move(x.LAT, x.LON, x.lat_h, x.lon_h)
    x = x.dropna(subset=["te","tn"]).reset_index(drop=True)
    x, new = forecast.add(x, h, HERE)
    return x, COLS16 + new
