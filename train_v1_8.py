"""Version 1.8: track with forecast winds read along a follow-the-wind path. EXPERIMENTAL, not for live use.
Earlier versions are not changed. Run:  python train_v1_8.py
Each test year 2019-2022 is trained on earlier years only, as 1.7 and as 1.8, on the same storms.
Saves cyclone_track_v1_8.joblib (trained on 1980-2020) and results_v1_8.txt."""
import os, time, joblib, sklearn, numpy as np, pandas as pd
import data_v1_8 as D

T0 = time.time()
models, scores, done = {}, [], 0
for h in (12, 24, 48, 72):
    x, cols17, cols = D.rows(h)
    y = x.ISO_TIME.dt.year
    for year in (2019, 2020, 2021, 2022):
        past, test = x[y < year], x[(y == year) & x.has]
        err = {}
        for name, c in (("v17", cols17), ("v18", cols)):
            m = D.fit(past, c)
            err[name] = np.hypot(m[0].predict(test[c]) - test.te, m[1].predict(test[c]) - test.tn)
            if name == "v18" and year == 2021:
                models[h] = {"track": m, "cols": c}
        scores.append(pd.DataFrame({"h": h, "year": year, "SID": test.SID, "v17": err["v17"], "v18": err["v18"]}))
        done += 1
        used = (time.time() - T0)/60
        print(f"{h} h, {year} done | {done}/16 | {used:.0f} min used, about {used/done*(16-done):.0f} min left", flush=True)

S = pd.concat(scores)
lines = ["Track error, km (same storms and times; each year trained on earlier years only)"]
for name, years in (("2019-2020, used to choose the method", (2019, 2020)), ("2021-2022, check", (2021, 2022))):
    lines.append(f"\n{name}\n  ahead  cases  storms    1.7    1.8")
    for h, g in S[S.year.isin(years)].groupby("h"):
        lines.append(f"  {h:3d} h {len(g):6d} {g.SID.nunique():7d} {g.v17.mean():6.1f} {g.v18.mean():6.1f}")
text = "\n".join(lines)
joblib.dump({"ahead": models, "train_years": "1980-2020", "forecasts": "ECMWF HRES 2016-2022 via WeatherBench 2",
             "results": text, "sklearn": sklearn.__version__},
            os.path.join(D.HERE, "cyclone_track_v1_8.joblib"), compress=("xz", 6))
with open(os.path.join(D.HERE, "results_v1_8.txt"), "w") as f:
    f.write(text + "\n")
print("\n" + text + "\n\ndone -> cyclone_track_v1_8.joblib and results_v1_8.txt")
