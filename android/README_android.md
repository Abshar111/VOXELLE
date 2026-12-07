# Android app: Band + Dashboard tabs (latest)

The app now has two tabs at the top:
- **Band**: everything from before (server address, interval, wristband MAC + Save MAC, Connect Wristband, Test server connection, Send test BPM, sent | waiting | dropped).
- **Dashboard**: the full AuraLoop web app inside the app (WebView), loaded from the same server address. **Reload** refreshes it; the phone Back button goes back inside the dashboard, then to the Band tab.

Inside the dashboard:
- Helpline / ambulance / caregiver buttons (`tel:`) open the phone dialer; WhatsApp alert opens WhatsApp.
- Spoken alerts and elder-care voice cues use the phone's text-to-speech (Android's WebView has no speech of its own).
- Calming sounds (10 Hz alpha, 6 Hz theta, 432 Hz) play from the Play button; use headphones for the binaural ones.
- CSV downloads open in the phone's browser to save.

### Using it with the Cloudflare tunnel
1. Laptop terminal 1: `python server.py`
2. Laptop terminal 2: `& "$HOME\Downloads\cloudflared.exe" tunnel --url http://localhost:8000` and copy the `https://<random-words>.trycloudflare.com` address it prints (it changes every time you restart the tunnel).
3. Phone app, Band tab: type that address into the server box (just the address; `/biometrics` is added for you), tap **Test server connection** -> "reachable".
4. Tap **Dashboard**. Then **Connect Wristband** on the Band tab; readings go to the same server you are watching.

Extra install step: copy the new `<queries>` block from `AndroidManifest_additions.xml` (needed on Android 11+ for text-to-speech).

---

# Android band bridge: what changed and how to install it

## Changes in MainActivity.java (and why the backend needs them)
| Change | Why |
|---|---|
| Readings requested every 5 s (editable box), instead of every 15 s | The backend needs about 4+ readings per 30 s for RMSSD/stress, and 3 readings in a row to confirm a spike (15 s per reading meant 45 s). |
| Adaptive requests | Asks again only when the last reading is older than the interval, and waits 25 s before re-asking if the band has not answered yet, so a running measurement is not restarted. |
| One sender thread, in order, with a queue | Readings arrive in time order, and nothing is lost while the cable or server is down; they resend when it is back (up to 60 s old). |
| Timestamp in milliseconds | More precise timing; the backend accepts milliseconds. |
| "Test server connection" calls GET /api/ping | The old test posted a fake 75 bpm, which was stored as a real reading and pulled the baseline. |
| Auto-reconnect to the band | A Bluetooth drop no longer needs someone to tap Connect again. |
| Scan only connects to your band's MAC | The old code connected to the first device it found. |
| Screen kept on | Stops Android from pausing Bluetooth/network during a 20-minute session. |
| Ignores implausible values (<=30 or >=220) and duplicate callbacks | The band reports 0 or repeats while it is still measuring. |
| Status lines: server reachable/not, sent/waiting/dropped counts | You can see at a glance whether data reaches the laptop. |
| Address box adds /biometrics if you type only the address | e.g. typing http://127.0.0.1:8000 still works. |

Backend (server.py/core.py) updated to match: the demo feed stays off for 60 s after any real reading (no need to press Pause), new GET /api/ping, and training calibration works with slower bands.

## Install
1. In Android Studio, open your project and replace the contents of `MainActivity.java` with the new file. **Keep your own package name on line 1.**
2. Merge `AndroidManifest_additions.xml` into `AndroidManifest.xml` (INTERNET permission and `android:usesCleartextTraffic="true"` are the important ones).
3. Check `app/build.gradle` has OkHttp 4 (you already use it): `implementation("com.squareup.okhttp3:okhttp:4.12.0")`.
4. Build and run on the S24 (USB debugging on).

## Run order
1. Laptop: `python server.py` (in the AuraLoop folder, with .venv active).
2. Laptop, second terminal: `& "$HOME\platform-tools\adb.exe" reverse tcp:8000 tcp:8000`
3. Phone app: tap **Test server connection** -> "Server: reachable". Then tap **Connect Wristband**.
4. Watch the server terminal: one `BPM ...` line per reading.
5. Open the web app (laptop: http://localhost:8000, phone browser: http://localhost:8000) and start training.

## If it fails
| Phone app shows | Fix |
|---|---|
| `CLEARTEXT communication ... not permitted` | Add `android:usesCleartextTraffic="true"` to `<application>` and reinstall. |
| `ConnectException` / "NOT reachable" | server.py not running, or redo `adb reverse` (needed after every re-plug/phone restart). |
| `Ping HTTP 404` | The laptop is running the old server.py; use the new package. |
| HR stays "--" and "asking again" repeats | The band is not measuring: check it is on the wrist, charged, connected; try 10 s in the interval box. |
| Readings slower than the interval | The band cannot measure that fast; that is fine, the backend adapts (RMSSD needs about 1 reading per 7 s or faster). |
