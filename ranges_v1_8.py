"""Forecast ranges for Version 1.8 (rules: CHANGELOG Step 43).  Run:  python ranges_v1_8.py
range_errors_v1_8.csv.gz holds 1.8 track errors: 2019-2022 (each year trained on earlier years) sets the
radius; 2024-2025 (saved model trained on 1980-2020) checks it."""
import os, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(here, "range_errors_v1_8.csv.gz"))
rng = np.random.default_rng(0)
lines = ["Version 1.8 forecast ranges: circle radius (km) and share of 2024-2025 cases inside it",
         "  ahead  target  radius  inside  (95% range from resampling storms)"]
for h in (12, 24, 48, 72):
    cal = np.sort(d[(d.h == h) & (d.use == "set_2019_2022")].error_km.values)
    test = d[(d.h == h) & (d.use == "check_2024_2025")]
    for p in (0.5, 0.8, 0.9):
        r = cal[min(int(np.ceil((len(cal) + 1)*p)), len(cal)) - 1]
        s = test.assign(i=test.error_km <= r).groupby("SID").i.agg(["sum", "count"])
        k = rng.integers(0, len(s), (4000, len(s)))
        lo, hi = np.percentile(s["sum"].values[k].sum(1)/s["count"].values[k].sum(1), [2.5, 97.5])
        lines.append(f"  {h:3d} h   {p:.0%}   {r:5.0f}   {(test.error_km <= r).mean():5.0%}  ({lo:.0%} to {hi:.0%})")
text = "\n".join(lines)
with open(os.path.join(here, "results_ranges_v1_8.txt"), "w") as f:
    f.write(text + "\n")
print(text)
