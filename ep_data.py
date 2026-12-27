"""Import BEFORE data_v1_8 to load East Pacific files in place of the Atlantic ones (Step 73)."""
import os, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
_read = pd.read_csv
SWAP = {"arco_features_ALL.csv.gz": "ep_features_2019_2022.csv.gz", "forecast_features.csv.gz": "ep_straight.csv.gz",
        "forecast_follow.csv.gz": "ep_follow.csv.gz", "forecast_pass2.csv.gz": "ep_pass2.csv.gz",
        "storms_NA_clean.csv.gz": "ep_tracks.csv.gz"}
def _ep(path, *a, **k):
    name = os.path.basename(str(path))
    if "ibtracs" in str(path):
        name = "storms_NA_clean.csv.gz"; k.pop("skiprows", None)
    if name in SWAP:
        path = os.path.join(HERE, SWAP[name]); k.setdefault("parse_dates", ["ISO_TIME"])
    return _read(path, *a, **k)
pd.read_csv = _ep
