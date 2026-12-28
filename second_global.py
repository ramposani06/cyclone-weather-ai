"""Second-reading inputs for the all-ocean model."""
import pandas as pd
import global_data as G

def add(h, p):
    """First-reading table at h plus the winds in p (second reading), columns ending _2."""
    d, cols, _ = G.rows(h)
    q = d[["SID","ISO_TIME","LAT","LON"]].merge(p, on=["SID","ISO_TIME"], how="left")
    assert len(q) == len(d)
    drop = [c for c in ("SID","ISO_TIME","BASIN","LAT","LON","south","run_age_h") if c in q]
    w = G.winds(q.drop(columns=drop), h)
    w = w[[c for c in w.columns if not c.endswith("here0")]].copy()
    w["f_east"], w["f_north"] = G.move(q.LAT, q.LON, q[f"fc_lat_follow{h}"], q[f"fc_lon_follow{h}"])
    w = w.add_suffix("_2")
    seen = q.fc_steer_u_here0.notna().values
    return pd.concat([d, w], axis=1), cols + list(w.columns), seen
