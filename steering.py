"""Version 1.6: how the steering winds changed over the last 6, 12 and 24 hours. Past values only."""
import numpy as np, pandas as pd

def factors(wx):
    """wx: the weather table (SID, ISO_TIME, winds ...). Returns SID, ISO_TIME and the new factors.
    A row is blank where the storm has no record that far back."""
    base = [c for c in wx.columns
            if c[:2] in ("u2","u5","u7","u8","v2","v5","v7","v8") or c.startswith("steer") or c.startswith("z500")]
    key = wx[["SID","ISO_TIME"] + base].drop_duplicates(["SID","ISO_TIME"])
    s = key.copy()
    for h in (6, 12, 24):
        p = key.copy()
        p["ISO_TIME"] += pd.Timedelta(hours=h)          # an older row, matched to the time h hours later
        s = s.merge(p.rename(columns={c: f"{c}_p{h}" for c in base}), on=["SID","ISO_TIME"], how="left")
        for c in base:
            s[f"{c}_d{h}"] = s[c] - s.pop(f"{c}_p{h}")
        now = np.arctan2(s.steer_u, s.steer_v)
        before = np.arctan2(s.steer_u - s[f"steer_u_d{h}"], s.steer_v - s[f"steer_v_d{h}"])
        s[f"steer_turn{h}"] = np.angle(np.exp(1j*(now - before)))
    for u in "uv":
        for a, b, n in ((500, 200, "52"), (850, 500, "85"), (700, 500, "75")):
            s[f"{u}_diff{n}"] = s[f"{u}{a}"] - s[f"{u}{b}"]
    return s.drop(columns=base)
