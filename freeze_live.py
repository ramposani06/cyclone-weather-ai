"""Train and save the frozen live-style model (CHANGELOG Step 65). Run:  python freeze_live.py"""
import os, time, joblib, sklearn, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import data_v1_8 as D
here = lambda f: os.path.join(D.HERE, f)
REC = ["LAT", "LON", "e12", "n12", "e6", "n6", "USA_WIND", "wind_change", "sin_day", "cos_day", "dw18", "dw24", "speed", "accel"]
C = pd.read_csv(here("storm_centers.csv.gz"), parse_dates=["ISO_TIME"])
models, T0 = {}, time.time()
for i, h in enumerate((12, 24, 48, 72), 1):
    x, _, cols = D.rows(h)
    x = x.merge(C, on=["SID", "ISO_TIME"], how="left")
    extra = []
    for a in range(12, h + 1, 12):
        x[f"ct_east{a}"], x[f"ct_north{a}"] = D.D7.move(x.ct_lat_0, x.ct_lon_0, x[f"ct_lat_{a}"], x[f"ct_lon_{a}"])
        x[f"ct_dp{a}"] = x[f"ct_p_{a}"] - x.ct_p_0
        extra += [f"ct_east{a}", f"ct_north{a}", f"ct_dp{a}"]
    extra.append("ct_p_0")
    old = [k for k in cols if k in REC or k.startswith(("fc_", "f_")) or k == "run_age_h"]
    past = x[x.ISO_TIME.dt.year <= 2022]
    q = past[past[f"ct_east{h}"].notna()].copy()
    q["te"] = q.te - q[f"ct_east{h}"]; q["tn"] = q.tn - q[f"ct_north{h}"]
    models[h] = {"base": D.fit(past, old), "corr": D.fit(q, old + extra), "old": old, "full": old + extra,
                 "rows": len(past), "rows_with_path": len(q)}
    used = (time.time() - T0)/60
    print(f"{h} h done ({len(q)} rows with a found path) | {used:.0f} min used, about {used/i*(4-i):.0f} min left", flush=True)
joblib.dump({"ahead": models, "train": "up to 2022", "sklearn": sklearn.__version__}, here("frozen_live.joblib"), compress=("xz", 6))
