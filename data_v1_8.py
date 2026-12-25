"""Version 1.8 factors: forecast winds read along a path that follows the wind (file made by get_follow.py).
They replace Version 1.7's straight-path factors. Versions 1.6 and 1.7 are not changed."""
import os, pandas as pd
import data_v1_7 as D7

HERE, tr, fit = D7.HERE, D7.tr, D7.fit
fw = pd.read_csv(os.path.join(HERE, "forecast_follow.csv.gz"), parse_dates=["ISO_TIME"])

def lead(c): return int(c.split("follow")[-1]) if "follow" in c else 0

def rows(h):
    """Returns the storm table, the Version 1.7 columns and the Version 1.8 columns."""
    x, cols17 = D7.rows(h)
    cols = [c for c in fw.columns if c.startswith("fc_") and lead(c) <= h
            and not c.endswith("here0") and not c.startswith(("fc_lat", "fc_lon"))]
    end = [f"fc_lat_follow{h}", f"fc_lon_follow{h}"]
    x = x.merge(fw[["SID","ISO_TIME"] + cols + end], on=["SID","ISO_TIME"], how="left")
    new = {}
    for k in ("steer_u","steer_v","u500","v500","u700","v700","u850","v850"):
        path = [f"fc_{k}_here0"] + [f"fc_{k}_follow{a}" for a in (12,24,36,48,60,72) if a <= h]
        new[f"f_km_{k}"] = x[path].mean(axis=1)*3.6*h
    new["f_east"], new["f_north"] = D7.move(x.LAT, x.LON, x[end[0]], x[end[1]])
    x = pd.concat([x, pd.DataFrame(new, index=x.index)], axis=1)
    kept = [c for c in cols17 if "_path" not in c and not c.startswith("km_")]
    return x, cols17, kept + cols + list(new)
