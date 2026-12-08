# AuraLoop

**A closed-loop, personalised heart-rate companion.** A wristband streams heart rate to a phone, the phone forwards it to a laptop backend, and a Bayesian belief engine works out *why* the heart rate spiked or dropped (stress, caffeine, sleep debt, dehydration). It then uses Thompson sampling to learn *what helps this person calm down*. An LLM agent turns free-text answers into structured evidence, and an Elder care mode adds voice guidance and caregiver alerts.

![Architecture](docs/architecture.png)

> Not a medical device. Heart-rate variability is estimated from BPM, and alert limits are demo-friendly, not clinical.

---

## Features
- **Live pipeline:** wristband (BLE) → Android bridge app → USB/Wi-Fi → FastAPI backend → web dashboard (Server-Sent Events).
- **Personal baseline:** a robust Bayesian (Student-t) update, a 10-reading warm-up, and a 5-minute movement test (rest, walk, run, recover).
- **Alerts:** a popup when the heart rate rises 10 bpm above baseline (capped at 100) or drops to 50 or below; the screen flashes at ≤ 50 or ≥ 100.
- **Popups:** "What were you doing?" → "What could help you?" (3 options, slot 1 from your own answers) → timer → "How do you feel?".
- **Bayesian cause belief:** base rate × words^0.8 × physiology^0.5 × memory × session outcomes.
- **Thompson sampling:** each option has a Beta(wins, losses) belief; the reward is led by how the person felt.
- **Multi-turn memory:** a caffeine absorption curve with a learned personal effect, plus exercise, meals, sleep, denials and dislikes.
- **HRV analytics:** RMSSD, SDNN, Baevsky stress index, Welch PSD, LF/HF, Poincaré plot and 8 session features, with age-norm estimates when readings are sparse.
- **LLM understanding** (optional; free Gemini, Groq or OpenRouter keys, or OpenAI, Claude or a local Ollama model), always validated before use.
- **Elder care:** an older-adult Bayesian regression baseline, gentle options, spoken cues, an "Are you OK?" countdown and caregiver alerts.
- **Transparency:** every input and calculation step is shown in the terminal and the **Backend** tab, and stored in SQLite.

## Presenter demo (v8.4)
Settings → **Presenter demo** (or the button next to the demo controls) runs a 90-second scripted loop on the real engine with captions: calm → spike → check-in → "exam tomorrow, stressed" → Bayesian update → slow breathing → recovery → "much better" → learned. Watch readings pause while it runs and nothing moves the baseline. The doctor view shows the caption too, and has a **PDF report** button (browser print, A4 landscape, no conversations).

## New in this version (v8): two dashboards
| | Patient app `http://<server>/` | Doctor view `http://<server>/doctor` |
|---|---|---|
| Who | The person wearing the band (phone app or browser) | A clinician, on a laptop |
| Shows | Heart rate in plain words ("Calm and steady", "A little above your usual"), a 15-minute chart with the usual range shaded, stress level (low/medium/high), calm time, what helps them, companion chat, simple workout zones | Patient profile, live HR, baseline, time in range, 60-min and 24-h charts, the **8 macro-BPM parameters** (features.py), HRV estimates, spike/drop episodes, what helps (Thompson sampling), likely triggers, baseline history, fitness and workouts, elder alerts, data quality, CSV export |
| Access | Open | **PIN** (printed in the terminal at start-up, or set `DOCTOR_PIN` in `.env`) |
| Privacy | Chats stay private | Never sees chats, popup answers, notes or home address; self-harm support appears only as a count and date; the patient can switch sharing off in Settings |

Every number on the doctor view carries a source tag: **measured** (wristband BPM), **derived** (calculated from BPM at 30 s resolution), **estimate** (beat-level HRV rebuilt from BPM, rough at 30 s) or **pseudo** (generated from generic/published datasets, e.g. age norms, the older-adult cohort model and the sample workout history; not this patient's data).

Other changes in v8:
- **30 s feature set**: `features.py` is the new 8 macro-BPM module (current BPM, baseline deviation, % change, HR slope, rolling SD, time above threshold, recovery slope, HR acceleration). Session outcomes and the reward now use these; the old beat-level estimates moved to `autonomic.py` (still re-exported from `features.py`).
- **Themes**: Rose, Ocean, Forest, Lavender, Sunset, Night, High contrast. Chosen at the start, changeable any time (Theme button), remembered per profile.
- **Compassionate companion**: with an LLM key, open conversation goes to a warm companion prompt (`llm.companion`), with the chat history and heart-rate context; without a key, varied built-in empathetic replies. Self-harm detection runs first on every message either way (more phrases added).
- **"I'm fine" is honest**: typing or tapping "I'm fine" closes the check-in and says nothing was learned from it; the baseline only learns from calm band readings.
- **Onboarding fixed**: "New user" always asks Everyday or Elder care; the dashboard opens instantly after setup (the LLM personal plan is added in the background); returning users pick their profile from a list. Tests no longer write test profiles ("Riya", "Lakshmi") into the app folder.
- **Demo controls disappear** once the watch has sent a reading. "Very high"/"Very low" demos end after a minute; demo and test readings never move the learned baseline once a band is used.

### Sports mode (Sports tab)
Start a workout (Running, Walking, Cycling, Strength, Other) with a goal (free, easy zone 2, tempo zone 3, intervals zone 4). Stress popups pause while you exercise; the screen flashes only above your max heart rate.

| # | Parameter | How it is calculated | Powers |
|---|---|---|---|
| 1 | Current BPM | live band reading | all |
| 2 | Personalised HR zones | Karvonen: rest + 50/60/70/80/90 % × (max − rest); rest = your Bayesian baseline, max = 208 − 0.7 × age (Tanaka), raised if you go higher | intensity coach |
| 3 | Time in each zone | seconds per zone, Polar-style bars | intensity, load |
| 4 | HR slope | least-squares bpm/min over 30 s | intensity, unusual response |
| 5 | Baseline deviation | BPM − your resting baseline | unusual response |
| 6–7 | HRR60, HRR120 | HR at stop − HR 60 s / 120 s later (2-minute recovery check) | recovery intelligence |
| 8 | Resting HR trend | least-squares bpm/week over daily resting values | recovery intelligence |
| 9 | Training load (TRIMP) | Banister: Σ minutes × HRr × 0.64·e^(1.92·HRr) (women 0.86·e^(1.67·HRr)) | training load manager |
| 10 | HR drift | 2nd-half vs 1st-half mean HR after a 2-min warm-up (needs 4 min) | endurance progress |
| 11–12 | RMSSD, SDNN | live HRV pipeline, averaged over the workout | recovery |
| 13 | HR reserve utilisation | (HR − rest) / (max − rest) | intensity coach |
| 14 | PPG signal quality | 0–100 from reading rate, dropouts, implausible jumps, out-of-range values, flat signal | measurement reliability |

Features: **intelligent exercise intensity** (e.g. "You're approaching your high-intensity zone"), **recovery intelligence** (HRR60 vs your usual), **endurance progress tracker** (comparable workouts), **training load manager** (7-day vs 28-day load, ratio), **unusual heart-rate response** (minute-by-minute vs your own past workouts of the same activity). "Add simulated history (demo)" creates 3 weeks of workouts marked **sim**, so the comparisons can be shown in a demo.

### Sound options
Every set of 3 options includes one sound, generated in the browser (no files): **10 Hz alpha** and **6 Hz theta binaural beats** (200 Hz in one ear, 210/206 Hz in the other; headphones needed) and a **soft 432 Hz tone** with a slow swell to breathe with. Evidence for these is mixed, so they start with weak priors and Thompson sampling learns per person whether they beat the silent control option ("sit quietly"); see "Is each option really working?" in Learning logs.

### Safer, smarter chat
Every message (chat box and popup answers) is checked first for self-harm or suicide language (keyword rules, plus the LLM when a key is set; the LLM can raise the risk, never lower it). The app then replies with care, shows a support card with tap-to-call **Tele-MANAS 14416 / 1-800-891-4416** (free, 24×7) and **112**, pauses heart-rate popups for 30 minutes, and in Elder care tells the caregiver. It also answers questions about your own data ("what's my baseline?", "what helps me most?", "my heart rate zones", "my training load"), responds to feelings (sad, lonely, anxious) with empathy and calming options, and advises calling 112 for medical red flags. Change `HELPLINES` in `assistant.py` for another country.

## Repository layout
| Path | What it is |
|---|---|
| `server.py` | FastAPI app: serves the web UI and all endpoints |
| `core.py` | Live engine: ingest, baseline, alerts, popups, memory, training, storage, trace |
| `auraloop.py` | Bayesian cause model, likelihood tables (17 options), outcome labelling, reward, Thompson agent |
| `memory.py` | Multi-turn memory (caffeine pharmacokinetics, exercise, meals, preferences) |
| `features.py`, `hrv.py` | 8 session features; HRV time and frequency domain; age-norm reference spectrum |
| `sports.py` | Sports mode: zones, TRIMP, HRR60/120, drift, signal quality, coaching and the 5 workout features |
| `assistant.py` | Chat safety (self-harm, medical red flags) and intents (questions about your data, feelings) |
| `llm.py` | LLM providers (Gemini, Groq, OpenRouter, Ollama, OpenAI, Claude) and output validation |
| `personalize.py` | Onboarding answers → personal options; effectiveness report |
| `elder.py`, `notify.py` | Elder model and triage; caregiver alerts, nearby hospitals, laptop voice |
| `index.html` | The web interface (Everyday, Elder care, Stress & RMSSD, HRV spectrum, Learning logs, Backend) |
| `simulate_phone.py` | Sends realistic BPM, for testing without a wristband |
| `convergence_report.py` | Performance and convergence benchmark → `docs/convergence_report.html` |
| `fetch_elder_dataset.py` | Optional: downloads PhysioNet "Autonomic Aging" data and retrains the elder model |
| `notebooks/AuraLoop_walkthrough.ipynb` | Runnable walkthrough of every algorithm (no hardware needed) |
| `android/` | Android bridge app (`MainActivity.java`, manifest additions, build notes) |
| `tests/` | 52 automated tests (`pytest`) |
| `data/` | Literature-calibrated older-adult cohort |
| `docs/` | Architecture diagram, user guide, generated reports |

---

## Setup
Requirements: **Python 3.10+** (Windows, macOS or Linux). For the live demo you also need an Android phone with the wristband app, plus Android Platform-Tools if you connect by USB.

```bash
git clone <your-repo-url> AuraLoop
cd AuraLoop
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests          # expect: 52 passed
```
On Windows, if activation fails with "running scripts is disabled", run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### Optional: LLM key
Copy `.env.example` to `.env` and fill in **one** key. Free options are Gemini (aistudio.google.com/apikey), Groq (console.groq.com/keys) and OpenRouter. `.env` is in `.gitignore`, so keys are never committed. Without a key, the app uses keyword rules.

## Run
```bash
python server.py
```
- Laptop: open `http://localhost:8000`, choose **New user** and answer the onboarding questions.
- No wristband? Use the **demo feed** buttons, or run `python simulate_phone.py` in a second terminal.
- The startup message shows the phone address, the alert limits and whether the LLM is on.

### Connect the phone and wristband
- **USB (recommended):** install Android Platform-Tools, enable USB debugging on the phone, run `adb reverse tcp:8000 tcp:8000`, then use `http://127.0.0.1:8000/biometrics` in the app.
- **Same Wi-Fi:** in the app, use the `Phone` address printed at startup, and allow Python through the firewall.
- The app sends `POST /biometrics {"hr": 78, "timestamp": <ms>}`. See `android/README.md` for building it.

### Notebook
```bash
pip install -r requirements-notebook.txt
jupyter notebook notebooks/AuraLoop_walkthrough.ipynb     # Run All, about 30 s
```

### Reports
`python convergence_report.py` writes `docs/convergence_report.html` plus CSV logs: a simulated benchmark across many users, and this laptop's live logs.

---

## Key endpoints
| Method | Path | Purpose |
|---|---|---|
| POST | `/biometrics` | Heart rate from the phone `{"hr", "timestamp"}` |
| POST/GET | `/api/bpm` | Heart rate `{"bpm"}` or `?bpm=78` |
| GET | `/events` | Live updates for the UI (SSE) |
| POST | `/api/say`, `/api/relief`, `/api/dismiss` | Popup answers, "what helps me", close a popup |
| POST | `/api/training/start` | Movement test and live training |
| POST | `/api/sport/start`, `/api/sport/stop`, `/api/sport/sample` | Sports mode: start, stop (then recovery), simulated history |
| GET | `/doctor` | Doctor dashboard (PIN) |
| POST | `/api/doctor/login` | `{"pin"}` -> token (12 h) |
| GET | `/api/doctor/data` | Privacy-filtered patient summary (header `x-doctor-token`) |
| GET | `/api/doctor/export?table=readings` | Readings or sessions CSV (conversations are never exported) |
| POST | `/api/prefs` | Patient settings `{"theme", "share_doctor"}` |
| GET | `/api/convergence`, `/api/trace` | Doctor token required; trace excludes chat |
| GET | `/api/ping` | Connection test |

## Configuration (environment variables or `.env`)
`SPIKE_DELTA` (10), `HIGH_LIMIT` (100), `LOW_LIMIT` (50), `DROP_DELTA` (15), `FLASH_HIGH` (100), `FLASH_LOW` (50), `WARMUP_READINGS` (10), `ELDER_CRIT_HIGH` (100), `ELDER_CRIT_LOW` (50), `ELDER_SHIFT` (15), `DEMO_MODE` (1), `PORT` (8000), LLM keys, and caregiver channels (`TELEGRAM_*`, `TWILIO_*`). See `.env.example`.

## Data and privacy
Readings, messages, sessions and calculations are stored locally in `auraloop.db`, and profiles in `user_data.json` / `elder_data.json`. All of these are git-ignored and never leave the laptop, except LLM calls (the typed sentence, recent chat turns and short context) when a key is set. Conversations are not available over the web at all: no endpoint returns them to the doctor, and the messages table cannot be exported. The patient app itself is not password-protected, so treat a tunnel address like a key: only share it with the patient, and use a named Cloudflare tunnel with Cloudflare Access for real deployments. For a fresh start, delete the files above.

## Methods and sources
- HRV bands and methods: Task Force of the ESC/NASPE (1996); Baevsky stress index; Poincaré SD1/SD2.
- Age norms: Nunan et al. 2010 (short-term HRV norms); Choi et al. 2020 (age regressions of LF, HF, SDNN); resting HR from the Canadian Health Measures Survey.
- Reference spectrum: McSharry et al. 2003 (ECGSYN bimodal RR spectrum).
- Older-adult data (optional): Schumann & Bär 2022, PhysioNet "Autonomic Aging".
- Algorithms: Bayesian updating with tempered likelihoods; Student-t robust estimation; conjugate Normal-Inverse-Gamma regression; Thompson sampling (Beta-Bernoulli).

## Limitations
- BPM from a phone band is averaged, so HF power and RMSSD read low.
- Simulated-user benchmarks show the method converges as designed; they are not a measure of clinical accuracy.
- Alert limits are deliberately low for demonstration.
- Zone formulas are population estimates personalised with your own readings; binaural-beat and 432 Hz effects are not established, which is why the app tests them against a silent control.
- The chat is not a counselling service: it points people to trained helplines.
- More detail: `docs/USER_GUIDE.md` and the walkthrough notebook.
