"""Step 102: forecast error or model error? One 3.2-recipe model (trained to 2018), run on 2019-2022 with forecast winds and with real winds."""
import os, glob, time, numpy as np, pandas as pd
import global_data as G, second_global as S2
src = open(os.path.join(G.HERE, "test_newpath.py")).read()
exec(src[src.index("def fit_fix"):src.index("T0, out, done =")])
s2 = open(os.path.join(G.HERE, "test_sides.py")).read()
exec(s2[s2.index("def add_sides"):s2.index("T0, out, done =")])
def files(pat):
    found = sorted(glob.glob(os.path.join(G.HERE, pat)))
    assert len(found) == 6, (pat, found)
    return pd.concat([G.read(os.path.basename(p)) for p in found])
G.T = pd.concat([G.T, G.read("global_storms_old.csv.gz")]).drop_duplicates(["SID","ISO_TIME"])
F = files("global_old_????_????.csv.gz")
x_fc = G.build(pd.concat([F[F.BASIN != "SA"], G.read("global_follow.csv.gz")]))
x_real = G.build(G.read("truth_first.csv.gz"))
P = pd.concat([files("global_oldpass2_????_????.csv.gz"), G.read("global_pass2_all.csv.gz")])
D = pd.concat([files("global_sidesold_????_????.csv.gz"), G.read("global_sides.csv.gz")])

def table(h, x, p, d):
    G.x = x
    n, cn, sn = S2.add(h, p)
    m = n[sn].merge(d.drop(columns="BASIN"), on=["SID","ISO_TIME"], how="left", validate="1:1", suffixes=("", "_sd")).reset_index(drop=True)
    m, extra = add_sides(m, h)
    return m, cn + G.BASIN_COLS + extra

T0, out = time.time(), []
for i, h in enumerate((72, 48, 24, 12), 1):
    m, cols = table(h, x_fc, P, D)
    real, cols_r = table(h, x_real, G.read("truth_pass2.csv.gz"), G.read("truth_sides.csv.gz"))
    assert cols == cols_r
    tr = m[m.ISO_TIME.dt.year < 2019]
    fc = m[m.ISO_TIME.dt.year.between(2019, 2022)]
    key = ["SID","ISO_TIME"]
    both = fc[key].merge(real[key], on=key)
    fc, real = both.merge(fc, on=key, how="left"), both.merge(real, on=key, how="left")
    assert np.allclose(fc.te, real.te) and np.allclose(fc.tn, real.tn)
    model = fit_fix(tr, cols)
    r = fc[["SID","ISO_TIME","BASIN","te","tn","e12","n12"]].copy(); r["h"] = h
    for k, t in (("fc", fc), ("real", real)):
        e, n = model[0].predict(t[cols]) + t.f_east_2.values, model[1].predict(t[cols]) + t.f_north_2.values
        r[f"{k}_e"], r[f"{k}_n"], r[k] = e, n, np.hypot(e - t.te, n - t.tn)
        r[f"wind_{k}"] = np.hypot(t.f_east - t.te, t.f_north - t.tn)
    out.append(r)
    pd.concat(out).to_csv(os.path.join(G.HERE, "results_truth_cases.csv.gz"), index=False)
    used = (time.time() - T0)/60
    print(f"{h} h | {i}/4 | train {len(tr)} test {len(r)} | forecast winds {r.fc.mean():.1f} real winds {r.real.mean():.1f} | {used:.0f} min used, about {used/i*(4-i):.0f} min left", flush=True)

S = pd.concat(out); rng = np.random.default_rng(0)
def ci(g):
    s = (g.real - g.fc).groupby(g.SID).agg(["sum","count"]).values
    i = rng.integers(0, len(s), (4000, len(s)))
    return np.percentile(s[i,0].sum(1)/s[i,1].sum(1), [2.5, 97.5])
def line(name, g):
    lo, hi = ci(g)
    return f"  {name:16s}{len(g):6d}  forecast {g.fc.mean():6.1f} | real {g.real.mean():6.1f} ({(g.real.mean()/g.fc.mean()-1)*100:+.0f}%, {lo:+.1f} to {hi:+.1f}) | wind path alone: {g.wind_fc.mean():.0f} -> {g.wind_real.mean():.0f}"
lines = ["Step 102: same model, forecast winds or real winds (ERA5), 2019-2022, track km."]
turn = np.abs(np.degrees(np.arctan2(S.e12*S.tn - S.n12*S.te, S.e12*S.te + S.n12*S.tn)))
moving = (np.hypot(S.te, S.tn) > S.h*4) & (np.hypot(S.e12, S.n12) > 48)
for h in (12, 24, 48, 72):
    k = S.h == h
    lines += ["", f"{h} h", line("all", S[k]), line("straight (<20)", S[k & moving & (turn < 20)]), line("big turn (45+)", S[k & moving & (turn >= 45)])]
    lines += [line(f"ocean {b}", S[k & (S.BASIN == b)]) for b in G.BASINS]
    g = S[k]
    lines.append(f"  worst tenth with forecast winds: {g[g.fc >= g.fc.quantile(0.9)].fc.mean():.0f} km, same cases with real winds {g[g.fc >= g.fc.quantile(0.9)].real.mean():.0f} km (picked on forecast error, so some drop is expected)")
text = "\n".join(lines); print("\n" + text)
open(os.path.join(G.HERE, "results_truth.txt"), "w").write(text + "\n")
