"""Second reading of the forecast winds for East Pacific storms 2019-2022 (Step 73).
Kaggle or Colab:
  !wget -q -O get_pass2_ep.py https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/get_pass2_ep.py
  %run get_pass2_ep.py
Makes ep_pass2.csv.gz. Safe to run again: finished years are skipped."""
import sys, urllib.request
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
code = urllib.request.urlopen(REPO + "get_pass2.py").read().decode()
for old, new in (('REPO + "storms_NA_clean.csv.gz"', 'REPO + "storms_EP_2019_2022.csv.gz"'),
                 ('REPO + "arco_features_ALL.csv.gz"', 'REPO + "storms_EP_2019_2022.csv.gz"'),
                 ('"path2.csv.gz"', '"path_ep.csv.gz"'),
                 ("(lat >= -10) & (lat <= 80)", "(lat >= -10) & (lat <= 70)"),
                 ("(lon >= -130) & (lon <= 30)", "(lon >= -180) & (lon <= -60)"),
                 ('OUT = "pass2_data"', 'OUT = "ep_pass2_data"'),
                 ('NAME = "forecast_pass2.csv.gz"', 'NAME = "ep_pass2.csv.gz"')):
    assert old in code, old
    code = code.replace(old, new)
sys.argv = ["get_pass2.py", "2019", "2020", "2021", "2022"]
exec(compile(code, "get_pass2.py", "exec"), {"__name__": "__main__"})
