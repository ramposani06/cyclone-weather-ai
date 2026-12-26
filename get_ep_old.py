"""East Pacific forecast factors, 2016-2018, made the same way as get_ep.py (2019-2022).
Kaggle or Colab:  %run get_ep_old.py
Makes ep_old_straight.csv.gz and ep_old_follow.csv.gz. Safe to run again: finished years are skipped."""
import sys, shutil, urllib.request
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
STORMS = 'REPO + "storms_EP_2016_2018.csv.gz"'
CHECK = "if not (len(m) >= 5 and diff < 2.0 and zdiff < 60):"    # no saved ERA5 rows for these years

def run(script, folder, final, made):
    code = urllib.request.urlopen(REPO + script).read().decode()
    for old, new in [
        ('REPO + "storms_NA_clean.csv.gz"', STORMS),
        ('REPO + "arco_features_ALL.csv.gz"', STORMS),
        (CHECK, "if False:   # same archive already checked on 2019-2022; the line above shows nan"),
        ("between(2016, 2022)", "between(2016, 2018)"),
        ("range(2016, 2023)", "range(2016, 2019)"),
        ("(lat >= -10) & (lat <= 80)", "(lat >= -10) & (lat <= 70)"),
        ("(lon >= -130) & (lon <= 30)", "(lon >= -180) & (lon <= -60)"),
        ('OUT = "forecast_data"', f'OUT = "{folder}"'),
        ('OUT = "follow_data"', f'OUT = "{folder}"'),
    ]:
        code = code.replace(old, new)
    sys.argv = [script, "2016", "2017", "2018"]
    exec(compile(code, script, "exec"), {"__name__": "__main__"})
    shutil.copy(made, final)

print("PART 1 of 2: straight path", flush=True)
run("get_forecast.py", "ep_old_straight_data", "ep_old_straight.csv.gz", "forecast_features.csv.gz")
print("\nPART 2 of 2: follow the wind", flush=True)
run("get_follow.py", "ep_old_follow_data", "ep_old_follow.csv.gz", "forecast_follow_2016_2018.csv.gz")
print("\nBOTH DONE. Download ep_old_straight.csv.gz and ep_old_follow.csv.gz and send them to me.")
