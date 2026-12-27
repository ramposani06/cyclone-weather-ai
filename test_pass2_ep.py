"""Step 73: frozen Version 2.0 on East Pacific storms 2019-2022. Run: python test_pass2_ep.py"""
import ep_data, os, joblib, numpy as np, pandas as pd
import pass2_data as P
D = P.D
M8 = joblib.load(os.path.join(D.HERE, "cyclone_track_v1_8.joblib"))["ahead"]
M2 = joblib.load(os.path.join(D.HERE, "frozen_pass2.joblib"))["ahead"]
out = []
for h in (12, 24, 48, 72):
    x, _, _ = P.rows(h)
    t = x[x.ISO_TIME.dt.year.between(2019, 2022) & x.has & x.has2]
    r = t[["SID","ISO_TIME"]].copy(); r["h"] = h
    r["simple"] = np.hypot(t.e12*h/12 - t.te, t.n12*h/12 - t.tn)
    for name, M in (("v18", M8), ("v20", M2)):
        X = t.reindex(columns=M[h]["cols"])
        e, n = [m.predict(X) for m in M[h]["track"]]
        r[name] = np.hypot(e - t.te, n - t.tn)
    out.append(r)
S = pd.concat(out); S.to_csv(os.path.join(D.HERE, "results_pass2_ep_cases.csv"), index=False)
rng = np.random.default_rng(0)
lines = ["Step 73: East Pacific 2019-2022, models trained on Atlantic only. Track km, lower is better. Range: 2.0 minus 1.8, 95%, storms resampled.",
         "\n  ahead cases storms simple    1.8    2.0 | 2.0 - 1.8"]
for h, g in S.groupby("h"):
    s = (g.v20 - g.v18).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (5000, len(s)))
    lo, hi = np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
    lines.append(f"  {h:3d} h {len(g):5d} {g.SID.nunique():6d} {g.simple.mean():6.1f} {g.v18.mean():6.1f} {g.v20.mean():6.1f} | {(g.v20-g.v18).mean():+7.1f} ({lo:+.1f} to {hi:+.1f})")
text = "\n".join(lines)
open(os.path.join(D.HERE, "results_pass2_ep.txt"), "w").write(text + "\n"); print(text)
