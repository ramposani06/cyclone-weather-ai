"""Second reading of the forecast winds for 2024-2025 (Step 70), along saved 1.8's predicted path.
Kaggle (internet on):
  !pip install -q "dynamical-catalog>=1.0.0" "zarr>=3.2" "icechunk>=2.0" "gribberish>=1.7"
  !wget -q -O get_pass2_2024.py https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/get_pass2_2024.py
  %run get_pass2_2024.py
Makes new_pass2.csv.gz. Safe to run again: finished years are skipped."""
import sys, shutil, urllib.request
REPO = "https://raw.githubusercontent.com/ramposani06/cyclone-weather-ai/main/"
g = {"__name__": "getnew"}
src = urllib.request.urlopen(REPO + "get_new.py").read().decode()
exec(src[:src.index('print("PART 1 of 2')], g)
code = g["build"]("get_pass2.py")
for old, new in (('"path2.csv.gz"', '"path_2024_2025.csv.gz"'), ('OUT = "pass2_data"', 'OUT = "new_pass2_data"'),
                 ('NAME = "forecast_pass2.csv.gz"', 'NAME = "new_pass2.csv.gz"')):
    assert old in code, old
    code = code.replace(old, new)
sys.argv = ["get_pass2.py", "2024", "2025"]
exec(compile(code, "get_pass2.py", "exec"), {"__name__": "__main__"})
