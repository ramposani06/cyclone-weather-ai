"""Other weather models' forecast tracks for Atlantic storms, for CHANGELOG Step 55.
Run:  python get_models.py   (or %run get_models.py on Kaggle with internet on; needs only Python)
2019-2022 from NHC's public a-decks. Saves model_tracks.csv.gz."""
import csv, gzip, time, urllib.request, urllib.error
from collections import Counter

BASE = "https://ftp.nhc.noaa.gov/atcf/"
# early versions (ready when the forecaster needs them): GFS, GFS ensemble, Canada, US Navy, HWRF, HMON,
# UK Met Office, COAMPS-TC, ECMWF (often not public); CARQ = storm position at forecast time
MODELS = ["AVNI", "AEMI", "CMCI", "NVGI", "HWFI", "HMNI", "EGRI", "UKXI", "CTCI", "EMXI"]
YEARS = range(2019, 2023)

def degrees(s):
    s = s.strip()
    if len(s) < 2 or not s[:-1].isdigit():
        return None
    return int(s[:-1]) / 10 * (-1 if s[-1] in "SW" else 1)

def parse(text, storm):
    rows = {}
    for line in text.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 8 or not p[5].lstrip("-").isdigit():
            continue
        tech, tau, lat, lon = p[4], int(p[5]), degrees(p[6]), degrees(p[7])
        wanted = (tech == "CARQ" and tau == 0) or (tech in MODELS and tau in (12, 24, 48, 72))
        if wanted and lat is not None and lon is not None and (lat, lon) != (0, 0):
            rows[(p[2], tech, tau)] = [storm, p[2], tech, tau, lat, lon]
    return list(rows.values())

def fetch(year, number):
    url = f"{BASE}archive/{year}/aal{number:02d}{year}.dat.gz"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return gzip.decompress(r.read()).decode("latin-1")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:
            err = e
        time.sleep(3)
    raise SystemExit(f"Could not get {url}: {err}. Run again.")

def main():
    out, T0, total = [], time.time(), len(YEARS) * 35
    done = 0
    for year in YEARS:
        storms = 0
        for number in range(1, 36):
            text = fetch(year, number)
            done += 1
            if text:
                storms += 1
                out += parse(text, f"AL{number:02d}{year}")
            if number % 5 == 0:
                used = time.time() - T0
                print(f"{year}: storm number {number} of 35 | {used:.0f}s used, about {used/done*(total-done):.0f}s left", flush=True)
        print(f"{year}: {storms} storms", flush=True)
    with gzip.open("model_tracks.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["storm", "init", "tech", "tau", "lat", "lon"])
        w.writerows(out)
    print("rows per model:", dict(Counter(r[2] for r in out)))
    print(f"ALL DONE: {len(out)} rows -> model_tracks.csv.gz (download it and send it to me)")

if __name__ == "__main__":
    main()
