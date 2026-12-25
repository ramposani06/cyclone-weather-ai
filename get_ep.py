"""East Pacific forecast factors, 2019-2022: straight path (as 1.7) and follow-the-wind (as 1.8).
Kaggle or Colab:  %run get_ep.py
Makes ep_straight.csv.gz and ep_follow.csv.gz. Safe to run again: finished years are skipped."""
import sys, shutil, urllib.request
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"

def run(script, folder, final, made):
    code = urllib.request.urlopen(REPO + script).read().decode()
    for old, new in [
        ('REPO + "storms_NA_clean.csv.gz"', 'REPO + "storms_EP_2019_2022.csv.gz"'),
        ('REPO + "arco_features_ALL.csv.gz"', 'REPO + "storms_EP_2019_2022.csv.gz"'),
        ("between(2016, 2022)", "between(2019, 2022)"),
        ("range(2016, 2023)", "range(2019, 2023)"),
        ("(lat >= -10) & (lat <= 80)", "(lat >= -10) & (lat <= 70)"),
        ("(lon >= -130) & (lon <= 30)", "(lon >= -180) & (lon <= -60)"),
        ('OUT = "forecast_data"', f'OUT = "{folder}"'),
        ('OUT = "follow_data"', f'OUT = "{folder}"'),
    ]:
        code = code.replace(old, new)
    sys.argv = [script, "2019", "2020", "2021", "2022"]
    exec(compile(code, script, "exec"), {"__name__": "__main__"})
    shutil.copy(made, final)

print("PART 1 of 2: straight path", flush=True)
run("get_forecast.py", "ep_straight_data", "ep_straight.csv.gz", "forecast_features.csv.gz")
print("\nPART 2 of 2: follow the wind", flush=True)
run("get_follow.py", "ep_follow_data", "ep_follow.csv.gz", "forecast_follow_2019_2022.csv.gz")
print("\nBOTH DONE. Download ep_straight.csv.gz and ep_follow.csv.gz and send them to me.")
