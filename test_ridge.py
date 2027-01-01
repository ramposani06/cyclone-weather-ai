"""Step 103: do forecast changes in the high and the troughs help? 2019-2022, each year trained on 2016..Y-1, all oceans.
Safe to run again: finished parts are skipped. Run: python test_ridge.py"""
import os, time, numpy as np, pandas as pd
import global_data as G, second_global as S2
src = open(os.path.join(G.HERE, "test_newpath.py")).read()
exec(src[src.index("def fit_fix"):src.index("T0, out, done =")])
s2 = open(os.path.join(G.HERE, "test_sides.py")).read()
exec(s2[s2.index("def add_sides"):s2.index("T0, out, done =")])

N, D, R = G.read("global_pass2_all.csv.gz"), G.read("global_sides.csv.gz"), G.read("ridge.csv.gz")
assert not R.duplicated(["SID","ISO_TIME"]).any()
CASES = os.path.join(G.HERE, "results_ridge_cases.csv.gz")
out = [G.read("results_ridge_cases.csv.gz")] if os.path.exists(CASES) else []
have = {(int(h), int(y)) for h, y in out[0][["h","year"]].drop_duplicates().values} if out else set()
todo = [(h, y) for h in (72, 48, 24, 12) for y in (2019, 2020, 2021, 2022) if (h, y) not in have]
KINDS = ("base", "high", "trough", "both")
T0, done, table = time.time(), 0, {}
for h, year in todo:
    if h not in table:
        n, cn, sn = S2.add(h, N)
        m = n[sn].merge(D.drop(columns="BASIN"), on=["SID","ISO_TIME"], how="left", validate="1:1", suffixes=("", "_sd")).reset_index(drop=True)
        m, extra = add_sides(m, h)
        # level now, and the change up to each forecast time the storm forecast reaches
        leads = [l for l in (24, 48, 72) if l <= max(h, 24)]
        new = {}
        for c in [c[:-2] for c in R.columns if c.endswith("_0")]:
            new[f"{c}_0"] = R[f"{c}_0"]
            for l in leads:
                new[f"{c}_d{l}"] = R[f"{c}_{l}"] - R[f"{c}_0"]
        E = pd.concat([R[["SID","ISO_TIME"]], pd.DataFrame(new)], axis=1)
        m = m.merge(E, on=["SID","ISO_TIME"], how="left", validate="1:1")
        high = [c for c in new if c.startswith("r_")]
        trough = [c for c in new if c.startswith("t_")]
        base = cn + G.BASIN_COLS + extra
        table = {h: (m, {"base": base, "high": base + high, "trough": base + trough, "both": base + high + trough})}
    m, sets = table[h]
    yr = m.ISO_TIME.dt.year
    tr, te = m[(yr >= 2016) & (yr < year)], m[yr == year]
    r = te[["SID","ISO_TIME","BASIN","te","tn","e12","n12"]].copy(); r["h"], r["year"] = h, year
    for k in KINDS:
        a = fit_fix(tr, sets[k])
        r[k] = np.hypot(a[0].predict(te[sets[k]]) + te.f_east_2.values - te.te, a[1].predict(te[sets[k]]) + te.f_north_2.values - te.tn)
    out.append(r); done += 1
    pd.concat(out).to_csv(CASES, index=False)
    used = (time.time()-T0)/60
    print(f"{h} h, {year} | {done}/{len(todo)} | train {len(tr)} test {len(r)} | " + " ".join(f"{k} {r[k].mean():.1f}" for k in KINDS) + f" | {used:.0f} min used, about {used/done*(len(todo)-done):.0f} min left", flush=True)

S = pd.concat(out); rng = np.random.default_rng(0)
def ci(g, k):
    s = (g[k] - g.base).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
turn = np.abs(np.degrees(np.arctan2(S.e12*S.tn - S.n12*S.te, S.e12*S.te + S.n12*S.tn)))
moving = (np.hypot(S.te, S.tn) > S.h*4) & (np.hypot(S.e12, S.n12) > 48)
groups = {"all": S.h > 0, "straight (<20)": moving & (turn < 20), "big turn (45+)": moving & (turn >= 45)}
groups.update({f"ocean {b}": S.BASIN == b for b in G.BASINS})
lines = ["Step 103: forecast changes in the high and the troughs, 2019-2022, track km, lower is better. Range: variant minus base, 95%, storms resampled."]
res = {}
for h in (12, 24, 48, 72):
    lines += ["", f"{h} h"]
    for name, mask in groups.items():
        g = S[(S.h == h) & mask]
        t = f"  {name:16s}{len(g):6d}  base {g.base.mean():6.1f}"
        for k in KINDS[1:]:
            lo, hi = ci(g, k); res[k, h, name] = (lo, hi)
            t += f" | {k} {g[k].mean():6.1f} ({lo:+.1f} to {hi:+.1f})"
        lines.append(t)
passed = [k for k in KINDS[1:] if any(res[k, h, "all"][1] < 0 for h in (48, 72))
          and all(res[k, h, "all"][0] <= 0 and res[k, h, "straight (<20)"][0] <= 0 for h in (48, 72))]
lines += ["", "Passed: " + (", ".join(passed) or "none")]
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_ridge.txt"), "w").write(text + "\n")
