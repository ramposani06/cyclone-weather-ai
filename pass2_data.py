"""Version 1.8 factors plus the winds from the second reading (Steps 68-70). Importing changes no model."""
import os, pandas as pd
import data_v1_8 as D
D7 = D.D7
def _read(name):
    return pd.read_csv(os.path.join(D.HERE, name), parse_dates=["ISO_TIME"])
p2 = _read("forecast_pass2.csv.gz")
if os.path.exists(os.path.join(D.HERE, "new_pass2.csv.gz")):
    p2 = pd.concat([p2, _read("new_pass2.csv.gz")[p2.columns]], ignore_index=True)

def rows(h):
    """Storm table with 1.8's columns and the second-reading columns (ending _2). Returns x, 1.8 cols, all cols."""
    x, cols17, cols = D.rows(h)
    pc = [c for c in p2.columns if c.startswith("fc_") and D.lead(c) <= h
          and not c.endswith("here0") and not c.startswith(("fc_lat", "fc_lon"))]
    end = [f"fc_lat_follow{h}", f"fc_lon_follow{h}"]
    here = [c for c in p2.columns if c.endswith("here0")]
    y = x[["SID","ISO_TIME","LAT","LON"]].merge(p2[["SID","ISO_TIME"] + here + pc + end], on=["SID","ISO_TIME"], how="left")
    new = {}
    for k in ("steer_u","steer_v","u500","v500","u700","v700","u850","v850"):
        path = [f"fc_{k}_here0"] + [f"fc_{k}_follow{a}" for a in (12,24,36,48,60,72) if a <= h]
        new[f"f_km_{k}"] = y[path].mean(axis=1)*3.6*h
    new["f_east"], new["f_north"] = D7.move(y.LAT, y.LON, y[end[0]], y[end[1]])
    z = pd.concat([y[pc], pd.DataFrame(new, index=y.index)], axis=1).add_suffix("_2")
    seen = y["fc_steer_u_here0"].notna().values
    x = pd.concat([x.reset_index(drop=True), z], axis=1)
    x["has2"] = seen
    return x, cols, cols + list(z.columns)
