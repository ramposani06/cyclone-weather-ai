import os, sys, re, subprocess, time
import pandas as pd
here = os.path.dirname(os.path.abspath(__file__))
def understand(q):   # plain code finds the date and storm name: more reliable than the small model
    d = re.search(r"(\d{4}-\d{1,2}-\d{1,2})(?:[ T](\d{1,2}):?00)?", q)
    if not d:
        raise ValueError("Please write the date like 2023-09-07.")
    when = pd.Timestamp(d.group(1)) + pd.Timedelta(hours=int(d.group(2) or 0))
    if not os.path.exists(os.path.join(here, "tracks.csv")):   # first run: predict.py downloads it
        print("Downloading storm records (first time only)...", flush=True)
        subprocess.run([sys.executable, os.path.join(here, "predict.py")])
    tr = pd.read_csv(os.path.join(here, "tracks.csv"), usecols=["NAME", "ISO_TIME"], low_memory=False)
    active = set(tr[pd.to_datetime(tr.ISO_TIME) == when].NAME.astype(str)) - {"NOT_NAMED", "UNNAMED"}
    words = set(re.findall(r"[A-Z]+", q.upper()))
    found = sorted(words & active)
    if not found:
        raise ValueError("No storm with that name then. Storms active: " + (", ".join(sorted(active)) or "none"))
    return found[0], when.strftime("%Y-%m-%d %H:%M")

def summary(out):    # plain code writes the answer, so numbers and yes/no cannot be mixed up
    now = float(re.search(r"Now .*wind (\d+) kt", out).group(1))
    fc = float(re.search(r"Forecast \+24h.*wind (\d+) kt", out).group(1))
    alert = "(ALERT)" in out
    lines = [f"The model expected wind to go from {now:.0f} to {fc:.0f} kt in 24 hours."]
    lines.append("It raised a rapid strengthening ALERT." if alert else "It raised no rapid strengthening alert.")
    real = re.search(r"What happened.*wind (\d+) kt", out)
    if real:
        r = float(real.group(1))
        ri = r - now >= 30
        lines.append(f"Real wind reached {r:.0f} kt (change {r-now:+.0f} kt). Rapid strengthening "
                     f"{'DID' if ri else 'did NOT'} happen.")
        lines.append("So the alert decision was " + ("CORRECT." if ri == alert else "WRONG."))
        e = re.search(r"Track error (\d+) km, wind error (\d+) kt", out)
        lines.append(f"Position was off by {e.group(1)} km and wind by {e.group(2)} kt.")
    lines.append("Research model only, not an official warning.")
    return "\n".join(lines)

while True:
    q = input("\nAsk (for example: how did Lee do on 2023-09-07?) or q: ").strip()
    if q.lower() == "q":
        break
    t0 = time.time()
    try:
        name, when = understand(q)
    except Exception as ex:
        print(ex)
        continue
    print(f"Understood: {name} at {when} UTC  ({time.time()-t0:.0f}s)")
    r = subprocess.run([sys.executable, os.path.join(here, "predict.py"), name, when],
                       capture_output=True, text=True)
    out = r.stdout.strip()
    print(out)
    if r.returncode != 0 or "Forecast +24h" not in out:
        print(r.stderr.strip()[-600:])
        continue
    print("\n" + summary(out) + f"\n[done in {time.time()-t0:.0f}s]")
