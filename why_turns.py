"""Step 101 (description only): what goes with a storm turning? 2019-2022, all oceans, forecast winds known at the start."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import global_data as G
F, D = G.x.drop_duplicates(["SID","ISO_TIME"]), G.read("global_sides.csv.gz")
m = F.merge(D.drop(columns=[c for c in ("BASIN","south") if c in D]), on=["SID","ISO_TIME"], validate="1:1", suffixes=("", "_d"))
m = m[m.ISO_TIME.dt.year.between(2019, 2022)].reset_index(drop=True)
def angle(ax, ay, bx, by): return np.degrees(np.arctan2(ax*by - ay*bx, ax*bx + ay*by))
lines = ["Step 101: why storms turn, 2019-2022, all oceans. Southern storms mirrored, so north means toward the pole."]
for h in (48, 72):
    p = G.shifted(m, h, ["LAT","LON"])
    te, tn = G.move(m.LAT.values, m.LON.values, np.where(m.south == 1, -1, 1)*p.LAT.values, p.LON.values)
    te, tn = np.asarray(te), np.asarray(tn)
    pe, pn = G.move(m.LAT, m.LON, m[f"fc_lat_follow{h}"], m[f"fc_lon_follow{h}"])
    turn = angle(m.e12, m.n12, te, tn)
    ok = np.isfinite(te) & (np.hypot(te, tn) > h*4) & (np.hypot(m.e12, m.n12) > 48) & m.sd_north_su_here0.notna()
    big = ok & (np.abs(turn) >= 45)
    wind = angle(m.e12, m.n12, pe, pn)*np.sign(turn)
    lines += ["", f"{h} h: {int(ok.sum())} cases, {int(big.sum())} big turns (45 deg or more)",
              f"  Following the forecast wind: turns the same way by at least half as much in {(wind[big] >= np.abs(turn[big])/2).mean():.0%} of big turns;"
              f" turns the other way or not at all in {(wind[big] <= 0).mean():.0%}"]
    # storms now heading west: which go on to head east?
    west = ok & (m.e12 < -48)
    rec = (te > 0)[west]
    w = m[west]
    sig = {"latitude (closer to the pole)": w.LAT,
           "already moving poleward": w.n12/np.hypot(w.e12, w.n12),
           "slow movement now": -np.hypot(w.e12, w.n12),
           "steering wind here blowing east": w.fc_steer_u_here0,
           f"forecast steering wind blowing east at {h} h": w[f"fc_steer_u_follow{h}"],
           "high winds (200 hPa) to the north blowing east": w.sd_north_u200_here0,
           "weak high pressure on the pole side": -(w.sd_north_z500_here0 - w.sd_south_z500_here0),
           "low pressure to the west (approaching trough)": -(w.sd_west_z500_here0 - w.sd_east_z500_here0),
           f"wind-following path ends up eastward ({h} h)": pe[west]}
    lines.append(f"  Storms heading west now: {len(w)}, of which {rec.mean():.0%} end up east of the start. How well one sign alone tells them apart (0.50 = coin toss, 1.00 = perfect):")
    for k, v in sorted(sig.items(), key=lambda kv: -roc_auc_score(rec, np.nan_to_num(kv[1]))):
        v = np.asarray(v, float)
        lines.append(f"    {roc_auc_score(rec, np.nan_to_num(v)):.2f}  {k}:  turners {np.nanmedian(v[rec]):8.2f} | others {np.nanmedian(v[~rec]):8.2f}")
text = "\n".join(lines); print(text)
open(os.path.join(G.HERE, "results_why_turns.txt"), "w").write(text + "\n")
