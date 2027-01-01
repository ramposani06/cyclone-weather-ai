"""Step 100 (description only, no model change): what kind of error is left in Version 3.2, frozen, 2024-2025."""
import os, joblib, numpy as np, pandas as pd
import global_data as G
src = open(os.path.join(G.HERE, "test_sides_2024.py")).read()
start = src.index("src = open"); stop = src.index('R = pd.concat(out)')
body = src[start:stop]
body = body.replace('r[k] = np.hypot(e + t.f_east_2 - t.te, north + t.f_north_2 - t.tn)',
    'r[k] = np.hypot(e + t.f_east_2 - t.te, north + t.f_north_2 - t.tn)\n            if k == "sides":\n                for c, v in (("pe", e + t.f_east_2), ("pn", north + t.f_north_2), ("te", t.te), ("tn", t.tn), ("e12", t.e12), ("n12", t.n12)): r[c] = np.asarray(v)')
import second_global as S2
from make_path_other import load
exec(body)
R = pd.concat(out).reset_index(drop=True)
saved = G.read("results_sides_2024_cases.csv.gz")
assert len(R) == len(saved) and np.allclose(R.sides.values, saved.sides.values, atol=0.01), "does not match the saved 3.2 run"

def angle(ax, ay, bx, by):                 # degrees from a to b, -180 to 180
    return np.degrees(np.arctan2(ax*by - ay*bx, ax*bx + ay*by))
true, pred, past = np.hypot(R.te, R.tn), np.hypot(R.pe, R.pn), np.hypot(R.e12, R.n12)
ex, ey = R.pe - R.te, R.pn - R.tn
R["along"] = (ex*R.te + ey*R.tn)/true      # + too far ahead, - behind
R["cross"] = (ex*R.tn - ey*R.te)/true
moving = (true > R.h*4) & (past > 48)       # skip nearly still storms: direction means little
R["dirn"] = np.abs(angle(R.te, R.tn, R.pe, R.pn)).where(moving)
R["speed"] = (pred/true - 1).where(moving)
turn = angle(R.e12, R.n12, R.te, R.tn)      # actual change from the past 12 h movement
R["turn"] = np.abs(turn).where(moving)
R["got"] = (angle(R.e12, R.n12, R.pe, R.pn)*np.sign(turn)).where(moving)   # predicted turn, same direction counted +
R["group"] = pd.cut(R.turn, [-1, 20, 45, 181], labels=["straight (<20)", "turn (20-45)", "big turn (45+)"])
R["recurve"] = (R.e12 < 0) & (R.te > 0) & moving
R.to_csv(os.path.join(G.HERE, "results_error_parts_cases.csv.gz"), index=False)

def row(g):
    a, c = g["along"].abs().mean(), g["cross"].abs().mean()
    return (f"{len(g):5d}  error {g.sides.mean():5.0f} km | ahead/behind {a:4.0f} (bias {g['along'].mean():+4.0f}) | sideways {c:4.0f}"
            f" | direction {g.dirn.median():3.0f} deg | speed {g.speed.median()*100:+3.0f}%")
lines = ["Step 100: error parts, frozen Version 3.2, all oceans, 2024-2025. Description only."]
for h, g in R.groupby("h"):
    lines += ["", f"{h} h", "  all               " + row(g)]
    for name, s in g.groupby("group", observed=True):
        share = s.sides.sum()/g.sides[g.group.notna()].sum()
        late = (s.got < s.turn/2).mean()
        lines.append(f"  {name:16s}  " + row(s) + f" | share of error {share:.0%}" + ("" if name.startswith("straight") else f" | got less than half the turn {late:.0%}"))
    lines.append("  west-then-east    " + row(g[g.recurve]))
    for b in G.BASINS:
        lines.append(f"  ocean {b}          " + row(g[g.BASIN == b]))
text = "\n".join(lines); print(text)
open(os.path.join(G.HERE, "results_error_parts.txt"), "w").write(text + "\n")
