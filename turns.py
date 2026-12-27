"""What did the map look like before storms turned? (description only, 2016-2022, from wide_maps.csv.gz)
Storms moving west at T between 15N and 30N, split by where they were heading 60-72 h later."""
import numpy as np, pandas as pd
W = pd.read_csv("wide_maps.csv.gz", parse_dates=["ISO_TIME"])
t = pd.read_csv("storms_NA_clean.csv.gz", usecols=["SID","ISO_TIME","LAT","LON"], parse_dates=["ISO_TIME"]).drop_duplicates(["SID","ISO_TIME"])
def at(h, name):
    p = t.rename(columns={"LAT": "lat"+name, "LON": "lon"+name}); p["ISO_TIME"] = p.ISO_TIME - pd.Timedelta(hours=h); return p
x = W.merge(t, on=["SID","ISO_TIME"])
for h, n in ((-12, "_b"), (60, "_60"), (72, "_72")):
    x = x.merge(at(h, n), on=["SID","ISO_TIME"])
west = (x.LON - x.lon_b < 0) & x.LAT.between(15, 30)
x = x[west].copy()
x["turned"] = x.lon_72 > x.lon_60          # heading east at the end
# compare like with like: weight both groups to the same mix of starting latitude (2.5 degree bands)
x["band"] = (x.LAT // 2.5).astype(int)
g = x.groupby("turned")
print("cases:", g.size().to_dict(), "storms:", g.SID.nunique().to_dict(), "| start latitude", g.LAT.mean().round(1).to_dict())
rng = np.random.default_rng(0)
ids = x.SID.unique(); pos = {s: np.where(x.SID.values == s)[0] for s in ids}
def matched(v, y, band):
    out, n = 0.0, 0
    for b in np.unique(band):
        a, c = v[(band == b) & y], v[(band == b) & ~y]
        if len(a) and len(c):
            w = min(len(a), len(c)); out += w*(a.mean() - c.mean()); n += w
    return out/n
def diff(col):
    v, y = x[col].values, x.turned.values
    point = matched(v, y, x.band.values)
    boot = []
    for _ in range(1000):
        i = np.concatenate([pos[s] for s in rng.choice(ids, len(ids))])
        boot.append(matched(v[i], y[i], x.band.values[i]))
    return point, np.percentile(boot, [2.5, 97.5])
print("\nturned minus kept-west, at time T. Height in m (relative to the storm), west-to-east wind at 200 hPa in m/s")
for kind, label in (("wz", "HEIGHT"), ("wu", "200 hPa WEST WIND")):
    print("\n" + label + "  (* = unlikely to be luck)")
    print("north\\east " + " ".join(f"{b:>7d}" for b in (-30,-20,-10,0,10,20,30)))
    for a in (20, 10, 0, -10):
        row = []
        for b in (-30,-20,-10,0,10,20,30):
            c = f"{kind}_{a}_{b}_0"
            if c not in x: row.append("      -"); continue
            d, (lo, hi) = diff(c); row.append(f"{d:6.0f}{'*' if lo > 0 or hi < 0 else ' '}")
        print(f"{a:>9d}  " + " ".join(row))
