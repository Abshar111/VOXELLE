"""
notify.py - reaching people when the elder-care tab raises an alarm. No extra packages needed.

Channels (configure any you want with environment variables; all are optional):
  Telegram (free, easiest for a demo)   TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
  Twilio SMS + automated voice call     TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM (+E.164 number)
  Any webhook (IFTTT, Zapier, n8n...)   ALERT_WEBHOOK_URL   (POST JSON {"text":..., "level":...})
If none is set, alerts are still logged and shown on screen with one-tap Call / WhatsApp buttons.

Note: Twilio and similar services cannot dial emergency numbers (108/112/911). The app calls/texts the
caregiver and the hospital contact you saved; the ambulance call is a one-tap button for the user.

Nearby hospitals: OpenStreetMap Overpass API (no key) around the home location saved in the profile.
Hub voice: the laptop speaks alerts aloud (pyttsx3 if installed, else macOS `say`, Windows SAPI via
PowerShell, or Linux `espeak`/`spd-say`). Turn off with HUB_VOICE=0.
"""
import base64
import json
import math
import os
import platform
import queue
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request

ENV = os.environ.get


def _post(url, data=None, json_body=None, headers=None, timeout=8):
    h = dict(headers or {})
    if json_body is not None:
        body = json.dumps(json_body).encode()
        h["Content-Type"] = "application/json"
    else:
        body = urllib.parse.urlencode(data or {}).encode()
        h["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(url, body, h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status


def channels():
    out = []
    if ENV("TELEGRAM_BOT_TOKEN") and ENV("TELEGRAM_CHAT_ID"):
        out.append("telegram")
    if ENV("TWILIO_ACCOUNT_SID") and ENV("TWILIO_AUTH_TOKEN") and ENV("TWILIO_FROM"):
        out.append("twilio")
    if ENV("ALERT_WEBHOOK_URL"):
        out.append("webhook")
    return out


def _twilio(path, data):
    sid, tok = ENV("TWILIO_ACCOUNT_SID"), ENV("TWILIO_AUTH_TOKEN")
    auth = base64.b64encode(f"{sid}:{tok}".encode()).decode()
    return _post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/{path}", data,
                 headers={"Authorization": "Basic " + auth})


def _xml(s):
    return s.replace("&", "and").replace("<", " ").replace(">", " ")


def send(text, numbers=(), level="alert", call=False):
    """Send on every configured channel. Returns a list of {channel, to, ok, detail}."""
    res = []
    if "telegram" in channels():
        try:
            _post(f"https://api.telegram.org/bot{ENV('TELEGRAM_BOT_TOKEN')}/sendMessage",
                  {"chat_id": ENV("TELEGRAM_CHAT_ID"), "text": text})
            res.append({"channel": "telegram", "to": "chat", "ok": True, "detail": "sent"})
        except Exception as e:
            res.append({"channel": "telegram", "to": "chat", "ok": False, "detail": str(e)[:120]})
    if "twilio" in channels():
        for n in [x for x in numbers if x]:
            try:
                _twilio("Messages.json", {"To": n, "From": ENV("TWILIO_FROM"), "Body": text[:1500]})
                res.append({"channel": "sms", "to": n, "ok": True, "detail": "sent"})
            except Exception as e:
                res.append({"channel": "sms", "to": n, "ok": False, "detail": str(e)[:120]})
            if call:
                try:
                    twiml = f'<Response><Say voice="alice" loop="3">{_xml(text)}</Say></Response>'
                    _twilio("Calls.json", {"To": n, "From": ENV("TWILIO_FROM"), "Twiml": twiml})
                    res.append({"channel": "voice call", "to": n, "ok": True, "detail": "calling"})
                except Exception as e:
                    res.append({"channel": "voice call", "to": n, "ok": False, "detail": str(e)[:120]})
    if "webhook" in channels():
        try:
            _post(ENV("ALERT_WEBHOOK_URL"), json_body={"text": text, "level": level, "numbers": list(numbers)})
            res.append({"channel": "webhook", "to": "url", "ok": True, "detail": "sent"})
        except Exception as e:
            res.append({"channel": "webhook", "to": "url", "ok": False, "detail": str(e)[:120]})
    if not res:
        res.append({"channel": "screen", "to": ", ".join(x for x in numbers if x) or "-", "ok": False,
                    "detail": "no channel configured: use the Call / WhatsApp buttons"})
    return res


def send_async(text, numbers=(), level="alert", call=False, done=None):
    def run():
        r = send(text, numbers, level, call)
        if done:
            done(r)
    threading.Thread(target=run, daemon=True).start()


# --------------------------------------------------------------------------- nearby hospitals
_HOSP_CACHE = {}


def _km(a, b, c, d):
    p = math.pi / 180
    h = (math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(h))


def hospitals_near(lat, lon, radius_m=6000, limit=5):
    key = (round(lat, 3), round(lon, 3))
    if key in _HOSP_CACHE:
        return _HOSP_CACHE[key]
    q = (f'[out:json][timeout:10];(node["amenity"="hospital"](around:{radius_m},{lat},{lon});'
         f'way["amenity"="hospital"](around:{radius_m},{lat},{lon}););out center 30;')
    req = urllib.request.Request("https://overpass-api.de/api/interpreter",
                                 urllib.parse.urlencode({"data": q}).encode(),
                                 {"User-Agent": "AuraLoop-demo/1.0"})
    with urllib.request.urlopen(req, timeout=12) as r:
        els = json.load(r).get("elements", [])
    out = []
    for e in els:
        tg = e.get("tags", {})
        la = e.get("lat") or e.get("center", {}).get("lat")
        lo = e.get("lon") or e.get("center", {}).get("lon")
        if la is None or not tg.get("name"):
            continue
        out.append({"name": tg["name"], "phone": tg.get("phone") or tg.get("contact:phone") or "",
                    "km": round(_km(lat, lon, la, lo), 1), "emergency": tg.get("emergency", ""),
                    "maps": f"https://www.google.com/maps/search/?api=1&query={la},{lo}"})
    out.sort(key=lambda x: (x["emergency"] != "yes", x["km"]))
    _HOSP_CACHE[key] = out[:limit]
    return _HOSP_CACHE[key]


# --------------------------------------------------------------------------- hub voice
_Q = queue.Queue()
_STARTED = False


def _speak_blocking(text):
    try:
        import pyttsx3          # optional: pip install pyttsx3
        eng = pyttsx3.init()
        eng.setProperty("rate", 150)
        eng.setProperty("volume", 1.0)
        eng.say(text)
        eng.runAndWait()
        return
    except Exception:
        pass
    sysname = platform.system()
    try:
        if sysname == "Darwin":
            subprocess.run(["say", "-r", "160", text], timeout=60)
        elif sysname == "Windows":
            ps = ("Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                  "$s.Volume=100; $s.Rate=-1; $s.Speak([Console]::In.ReadToEnd())")
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], input=text, text=True, timeout=60)
        elif shutil.which("espeak"):
            subprocess.run(["espeak", "-s", "150", "-a", "200", text], timeout=60)
        elif shutil.which("spd-say"):
            subprocess.run(["spd-say", "-w", text], timeout=60)
    except Exception:
        pass


def _worker():
    while True:
        text = _Q.get()
        _speak_blocking(text)


def hub_say(text):
    global _STARTED
    if ENV("HUB_VOICE", "1") == "0":
        return
    if not _STARTED:
        threading.Thread(target=_worker, daemon=True).start()
        _STARTED = True
    if _Q.qsize() < 4:
        _Q.put(text)
