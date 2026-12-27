"""Freeze the second-reading model (Step 70): same training years as saved 1.8 (to 2020). Run: python freeze_pass2.py"""
import os, time, joblib, sklearn
import pass2_data as P
T0, models = time.time(), {}
for i, h in enumerate((12, 24, 48, 72), 1):
    x, _, cols = P.rows(h)
    past = x[x.ISO_TIME.dt.year <= 2020]
    models[h] = {"track": P.D.fit(past, cols), "cols": cols}
    used = (time.time()-T0)/60
    print(f"{h} h done | {i}/4 | {used:.0f} min used, about {used/i*(4-i):.0f} min left", flush=True)
joblib.dump({"ahead": models, "train_years": "1980-2020", "sklearn": sklearn.__version__},
            os.path.join(P.D.HERE, "frozen_pass2.joblib"), compress=("xz", 6))
