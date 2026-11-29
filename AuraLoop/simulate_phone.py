"""
simulate_phone.py - rehearse without the watch. Sends realistic BPM to the server once a second,
exactly like the phone app would (POST /biometrics), with occasional stress spikes.

    python simulate_phone.py                      # 20 minutes to localhost:8000
    python simulate_phone.py --url http://192.168.1.5:8000 --minutes 10 --spike-every 4
Stop with Ctrl+C. While it runs, the web app's demo feed pauses automatically ("live phone feed").
"""
import argparse, json, math, random, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--minutes", type=float, default=20)
ap.add_argument("--rest", type=float, default=70, help="resting heart rate")
ap.add_argument("--spike-every", type=float, default=5, help="minutes between spikes (after a 4-min warm-up)")
a = ap.parse_args()
t0, hr, spike_until = time.time(), a.rest, 0
next_spike = t0 + 240
print(f"Sending to {a.url}/biometrics for {a.minutes} min. Ctrl+C to stop.")
while time.time() - t0 < a.minutes * 60:
    now = time.time()
    if now >= next_spike:
        spike_until, next_spike = now + 75, now + a.spike_every * 60
        print("  -> spike starting")
    target = a.rest + (30 if now < spike_until else 0)
    hr += max(min(target - hr, 4), -3) + random.gauss(0, 1.0) + 1.5 * math.sin(2 * math.pi * 0.1 * now) * 0.3
    body = json.dumps({"hr": round(hr), "timestamp": int(now * 1000)}).encode()
    try:
        req = urllib.request.Request(a.url + "/biometrics", body, {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=3).read()
        print(f"  {time.strftime('%H:%M:%S')}  {round(hr)} bpm", end="\r")
    except Exception as e:
        print("  send failed:", e)
    time.sleep(1)
