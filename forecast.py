"""Version 1.7 factors from archived ECMWF forecasts (file made by get_forecast.py)."""
import os, pandas as pd

def add(x, h, here):
    """x: storm rows. h: hours ahead. Adds only forecast values up to h hours ahead.
    Returns the table (column 'has' marks rows with a forecast) and the new column names."""
    fc = pd.read_csv(os.path.join(here, "forecast_features.csv.gz"), parse_dates=["ISO_TIME"])
    lead = lambda c: int(c.split("_")[-1].replace("here", "").replace("path", ""))
    cols = [c for c in fc.columns if c.startswith("fc_") and lead(c) <= h]
    x = x.merge(fc[["SID","ISO_TIME","run_age_h"] + cols], on=["SID","ISO_TIME"], how="left")
    x["has"] = x.run_age_h.notna()
    new = {}
    for k in ("steer_u","steer_v","u500","v500","u700","v700","u850","v850"):   # km if carried by the forecast wind
        path = [f"fc_{k}_here0"] + [f"fc_{k}_path{a}" for a in (12,24,48,72) if a <= h]
        new[f"km_{k}"] = x[path].mean(axis=1)*3.6*h
    x = pd.concat([x, pd.DataFrame(new, index=x.index)], axis=1)
    return x, cols + list(new) + ["run_age_h"]
