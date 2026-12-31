"""Step 93: side winds with the 1980-2022 data, test 2019-2022 (each year trained on 1980..Y-1). Safe to run again: finished parts are skipped."""
import os, glob, time, numpy as np, pandas as pd
import global_data as G, second_global as S2
src = open(os.path.join(G.HERE, "test_newpath.py")).read()
exec(src[src.index("def fit_fix"):src.index("T0, out, done =")])
s2 = open(os.path.join(G.HERE, "test_sides.py")).read()
exec(s2[s2.index("def add_sides"):s2.index("T0, out, done =")])

def files(pat):
    found = sorted(glob.glob(os.path.join(G.HERE, pat)))
    return pd.concat([G.read(os.path.basename(p)) for p in found]), len(found)
G.T = pd.concat([G.T, G.read("global_storms_old.csv.gz")]).drop_duplicates(["SID","ISO_TIME"])
F, _ = files("global_old_????_????.csv.gz")
G.x = G.build(pd.concat([F[F.BASIN != "SA"], G.read("global_follow.csv.gz")]))
old_p, a = files("global_oldpass2_????_????.csv.gz")
old_d, b = files("global_sidesold_????_????.csv.gz")
assert a == 6 and b == 6, f"need 6 files of each, found {a} and {b}"
P = pd.concat([old_p, G.read("global_pass2_all.csv.gz")])
D = pd.concat([old_d, G.read("global_sides.csv.gz")])
assert len(P) == len(D) and not D.duplicated(["SID","ISO_TIME"]).any()

CASES = os.path.join(G.HERE, "results_sidesold_cases.csv.gz")
out = [G.read("results_sidesold_cases.csv.gz")] if os.path.exists(CASES) else []
have = {(int(h), int(y)) for h, y in out[0][["h","year"]].drop_duplicates().values} if out else set()
todo = [(h, y) for h in (72, 48, 24, 12) for y in (2019, 2020, 2021, 2022) if (h, y) not in have]
T0, done, table = time.time(), 0, {}
for h, year in todo:
    if h not in table:
        n, cn, sn = S2.add(h, P)
        m = n[sn].merge(D.drop(columns="BASIN"), on=["SID","ISO_TIME"], how="left", validate="1:1", suffixes=("", "_sd")).reset_index(drop=True)
        m, extra = add_sides(m, h)
        table = {h: (m, cn + G.BASIN_COLS, extra)}
    m, cn, extra = table[h]
    yr = m.ISO_TIME.dt.year
    tr, te = m[yr < year], m[yr == year]
    r = te[["SID","ISO_TIME","BASIN"]].copy(); r["h"], r["year"] = h, year
    r["base"] = err(fit_fix(tr, cn), te, cn, True)
    cols = cn + extra
    plain, fix = G.fit(tr, cols), fit_fix(tr, cols)
    e0, n0 = plain[0].predict(te[cols]), plain[1].predict(te[cols])
    e1, n1 = fix[0].predict(te[cols]) + te.f_east_2.values, fix[1].predict(te[cols]) + te.f_north_2.values
    r["sides"] = np.hypot(e1 - te.te, n1 - te.tn)
    r["half"] = np.hypot((e0 + e1)/2 - te.te, (n0 + n1)/2 - te.tn)
    out.append(r); done += 1
    pd.concat(out).to_csv(CASES, index=False)
    used = (time.time()-T0)/60
    print(f"{h} h, {year} | {done}/{len(todo)} | train {len(tr)} | base {r.base.mean():.1f} sides {r.sides.mean():.1f} half {r.half.mean():.1f} | {used:.0f} min used, about {used/done*(len(todo)-done):.0f} min left", flush=True)

S = pd.concat(out); rng = np.random.default_rng(0)
def ci(g, k):
    s = (g[k] - g.base).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
lines = ["Step 93: side winds with 1980-2022 data, test 2019-2022, track km, lower is better. Range: variant minus base, 95%, storms resampled."]
ok = {}
for basin in ["ALL"] + G.BASINS:
    for h, g in S[(S.BASIN == basin) | (basin == "ALL")].groupby("h"):
        t = f"{basin:4s}{h:3d} h {len(g):5d}  base {g.base.mean():6.1f}"
        for k in ("sides", "half"):
            lo, hi = ci(g, k); t += f" | {k} {g[k].mean():6.1f} ({lo:+.1f} to {hi:+.1f})"
            if basin == "ALL" and h in (48, 72): ok[k] = ok.get(k, True) and hi < 0
        lines.append(t)
lines.append("Passed: " + (", ".join(k for k in ok if ok[k]) or "none"))
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_sidesold.txt"), "w").write(text + "\n")
