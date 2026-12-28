"""Points the all-ocean table at the 2024-2025 Atlantic storms. Importing changes no model."""
import pandas as pd
import global_data as G
c = G.read("storms_NA_clean.csv.gz").drop_duplicates(["SID","ISO_TIME"])
G.T = c[["SID","ISO_TIME","LAT","LON","USA_WIND","USA_PRES","DIST2LAND"]].copy()
for k in ("LAT","LON","USA_WIND","USA_PRES","DIST2LAND"):
    G.T[k] = pd.to_numeric(G.T[k], errors="coerce")
F = G.read("new_follow.csv.gz"); F["BASIN"], F["south"] = "NA", 0
G.x = G.build(F)
