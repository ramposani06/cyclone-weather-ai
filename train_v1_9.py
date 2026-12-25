"""Version 1.9 (EXPERIMENTAL, not for live use): a new model mix for the 48 and 72 hour track.
12 and 24 hours stay with Version 1.8. Earlier versions are not changed. Run:  python train_v1_9.py
Two of the five parts learn only how far the storm ends up from the follow-the-wind position.
The weights were chosen on Atlantic 2019-2020. Each test year is trained on earlier years only.
Saves cyclone_track_v1_9.joblib (trained on 1980-2020), results_v1_9_atlantic.txt and results_v1_9_cases.csv."""
import os, time, joblib, sklearn, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as Reg
import data_v1_8 as D
from extras import Blend, NeuralNet

WEIGHTS = {"trees": 2, "ridge": 1, "net": 2, "res_trees": 2, "res_net": 4}   # out of 11

class PlusWind:
    """A model of the correction, added back to the follow-the-wind position."""
    def __init__(self, model, base): self.model, self.base = model, base
    def predict(self, X): return X[self.base].values + self.model.predict(X[self.model_cols])

def fit_v19(past, cols, v18):
    """Re-uses the trees, ridge and net inside the Version 1.8 model and adds two correction models."""
    wind = past[past.f_east.notna()]                       # years that have forecasts
    out = []
    for i, (target, base) in enumerate((("te", "f_east"), ("tn", "f_north"))):
        (trees, ridge), net = v18[i].models[0].models, v18[i].models[1]
        extra = {"res_trees": Reg(max_leaf_nodes=31, learning_rate=0.02, max_iter=1500, min_samples_leaf=60, **D.D7.base["kw"]),
                 "res_net": NeuralNet()}
        parts = {"trees": trees, "ridge": ridge, "net": net}
        for name, model in extra.items():
            wrapped = PlusWind(model.fit(wind[cols], wind[target] - wind[base]), base)
            wrapped.model_cols = cols
            parts[name] = wrapped
        out.append(Blend([parts[k] for k in WEIGHTS], [w/11 for w in WEIGHTS.values()]))
    return out

def predict(model, rows, cols):
    """rows must hold the model's columns and f_east, f_north."""
    return [m.predict(rows[cols + [c for c in ("f_east", "f_north") if c not in cols]]) for m in model]

def main():
    T0 = time.time()
    models, out, done = {}, [], 0
    for h in (48, 72):
        x, cols17, cols = D.rows(h)
        y = x.ISO_TIME.dt.year
        for year in (2019, 2020, 2021, 2022):
            past, test = x[y < year], x[(y == year) & x.has]
            r = test[["SID","ISO_TIME"]].assign(h=h, year=year)
            r["simple"] = np.hypot(test.e12*h/12 - test.te, test.n12*h/12 - test.tn)
            for name, c in (("v16", D.D7.COLS16), ("v17", cols17), ("v18", cols)):
                m = D.fit(past, c)
                r[name] = np.hypot(m[0].predict(test[c]) - test.te, m[1].predict(test[c]) - test.tn)
            new = fit_v19(past, cols, m)                   # m is the 1.8 model here
            e, n = predict(new, test, cols)
            r["v19"] = np.hypot(e - test.te, n - test.tn)
            if year == 2021:                               # trained on 1980-2020
                models[h] = {"track": new, "cols": cols}
            out.append(r); done += 1
            used = (time.time() - T0)/60
            print(f"{h} h, {year} done | {done}/8 | {used:.0f} min used, about {used/done*(8-done):.0f} min left", flush=True)

    S = pd.concat(out)
    rng = np.random.default_rng(0)
    lines = ["Version 1.9 track error, km (same storms and times; each year trained on earlier years only)"]
    for name, years in (("2019-2020, used to choose the mix", (2019, 2020)), ("2021-2022, check", (2021, 2022))):
        lines.append(f"\n{name}\n  ahead cases storms simple    1.6    1.7    1.8    1.9 | 1.9 - 1.8, 95% range | storms better/worse")
        for h, g in S[S.year.isin(years)].groupby("h"):
            s = g.assign(d=g.v19 - g.v18).groupby("SID").d.agg(["sum","count"])
            i = rng.integers(0, len(s), (4000, len(s)))
            low, high = np.percentile(s["sum"].values[i].sum(1) / s["count"].values[i].sum(1), [2.5, 97.5])
            m = g[["simple","v16","v17","v18","v19"]].mean()
            lines.append(f"  {h:3d} h {len(g):5d} {len(s):6d} " + " ".join(f"{v:6.1f}" for v in m) +
                         f" | {low:6.1f} to {high:6.1f}   | {(s['sum'] < 0).sum()}/{(s['sum'] > 0).sum()}")
    text = "\n".join(lines)
    S.to_csv(os.path.join(D.HERE, "results_v1_9_cases.csv"), index=False)
    import train_v1_9 as me                                # so the saved file can be loaded by other scripts
    for m in models.values():
        for blend in m["track"]:
            for part in blend.models:
                if type(part).__name__ == "PlusWind":
                    part.__class__ = me.PlusWind
    joblib.dump({"ahead": models, "train_years": "1980-2020", "weights": WEIGHTS, "results": text,
                 "sklearn": sklearn.__version__},
                os.path.join(D.HERE, "cyclone_track_v1_9.joblib"), compress=("xz", 6))
    with open(os.path.join(D.HERE, "results_v1_9_atlantic.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text + "\n\ndone -> cyclone_track_v1_9.joblib and results_v1_9_atlantic.txt")

if __name__ == "__main__":
    main()
