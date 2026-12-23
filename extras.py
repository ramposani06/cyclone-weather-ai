"""Version 1.2 helpers: storm history factors and model blends (chosen on 2001-2018)."""
import numpy as np

HISTORY = ["USA_PRES", "dpres12", "dw18", "dw24", "speed", "accel"]   # track
PRESSURE = ["USA_PRES", "dpres12", "dpres24"]                          # strength and rapid

def add_history(d):
    """d needs: USA_WIND, USA_PRES, wind_l18, wind_l24, pres_l12, pres_l24, e6, n6, e12, n12."""
    d["dpres12"] = d.USA_PRES - d.pres_l12
    d["dpres24"] = d.USA_PRES - d.pres_l24
    d["dw18"] = d.USA_WIND - d.wind_l18
    d["dw24"] = d.USA_WIND - d.wind_l24
    d["speed"] = np.hypot(d.e6, d.n6)
    d["accel"] = np.hypot(d.e6 - d.e12/2, d.n6 - d.n12/2)
    return d

class Blend:
    """Weighted average of several fitted models."""
    def __init__(self, models, weights):
        self.models, self.weights = models, weights
    def predict(self, X):
        return sum(w*m.predict(X) for m, w in zip(self.models, self.weights))
    def predict_proba(self, X):
        return sum(w*m.predict_proba(X) for m, w in zip(self.models, self.weights))
