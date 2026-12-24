"""NHC's own forecasts for Atlantic storms, to compare with our model on the same cases.
Run:  python get_nhc.py            (2019-2025, a few minutes; needs only Python)
Keeps OFCL (official forecast), OCD5 (NHC's simple climatology+persistence baseline)
and CARQ (the storm's position at forecast time, used to match storms). Saves nhc_forecasts.csv.gz."""
import csv, gzip, time, urllib.request, urllib.error

BASE = "https://ftp.nhc.noaa.gov/atcf/"
KEEP = {"OFCL": {12, 24, 48, 72}, "OCD5": {12, 24, 48, 72}, "CARQ": {0}}

def degrees(s):                       # "123N" -> 12.3, "456W" -> -45.6
    s = s.strip()
    if len(s) < 2 or not s[:-1].isdigit():
        return None
    return int(s[:-1]) / 10 * (-1 if s[-1] in "SW" else 1)

def parse(text, storm):
    rows = {}
    for line in text.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 9 or p[4] not in KEEP or not p[5].lstrip("-").isdigit():
            continue
        tau, lat, lon = int(p[5]), degrees(p[6]), degrees(p[7])
        if tau not in KEEP[p[4]] or lat is None or lon is None:
            continue
        rows[(p[2], p[4], tau)] = [storm, p[2], p[4], tau, lat, lon, p[8]]   # one line per forecast
    return list(rows.values())

def fetch(year, number):
    name = f"aal{number:02d}{year}.dat.gz"
    for url in (f"{BASE}archive/{year}/{name}", f"{BASE}aid_public/{name}"):
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    return gzip.decompress(r.read()).decode("latin-1")
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
                err = e
            except Exception as e:
                err = e
            time.sleep(3)
        else:
            print("  could not get", url, "-", err, flush=True)
    return None

def main():
    out, T0 = [], time.time()
    for i, year in enumerate(range(2019, 2026), 1):
        storms, before = 0, len(out)
        for number in range(1, 36):
            text = fetch(year, number)
            if text:
                storms += 1
                out += parse(text, f"AL{number:02d}{year}")
            if number % 10 == 0:
                print(f"{year}: checked storm number {number} of 35 | {time.time()-T0:.0f}s used", flush=True)
        used = time.time() - T0
        print(f"{year}: {storms} storms, {len(out)-before} rows | year {i} of 7, about {used/i*(7-i):.0f}s left", flush=True)
    with gzip.open("nhc_forecasts.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["storm", "init", "tech", "tau", "lat", "lon", "vmax"])
        w.writerows(out)
    print(f"ALL DONE: {len(out)} rows -> nhc_forecasts.csv.gz")

if __name__ == "__main__":
    main()
