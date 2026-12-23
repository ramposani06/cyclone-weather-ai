"""Land factor (Version 1.1): how close is the storm to land now and on its forecast path?"""
import numpy as np, pandas as pd
from sklearn.neighbors import KNeighborsRegressor

NAMES = ["land_now", "land_12", "land_24", "land_min"]

def lookup(points):
    """Distance to land is fixed geography, so learn it from all past storm points."""
    g = points[["LAT", "LON", "DIST2LAND"]].apply(pd.to_numeric, errors="coerce").dropna()
    return KNeighborsRegressor(n_neighbors=4, weights="distance").fit(g[["LAT", "LON"]], g.DIST2LAND)

def features(knn, lat, lon, east, north):
    """east, north: the model's OWN 24 h forecast movement in km (never the real future path)."""
    lat, lon, east, north = (np.asarray(x, dtype=float) for x in (lat, lon, east, north))
    out = {}
    for name, part in zip(NAMES[:3], (0.0, 0.5, 1.0)):
        q = pd.DataFrame({"LAT": lat + part*north/111.2,
                          "LON": lon + part*east/(111.2*np.cos(np.radians(lat)))})
        out[name] = knn.predict(q)
    out = pd.DataFrame(out)
    out["land_min"] = out.min(axis=1)
    return out
