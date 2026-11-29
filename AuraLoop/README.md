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

## Repository layout
| Path | What it is |
|---|---|
| `server.py` | FastAPI app: serves the web UI and all endpoints |
| `core.py` | Live engine: ingest, baseline, alerts, popups, memory, training, storage, trace |
| `auraloop.py` | Bayesian cause model, likelihood tables (17 options), outcome labelling, reward, Thompson agent |
| `memory.py` | Multi-turn memory (caffeine pharmacokinetics, exercise, meals, preferences) |
| `features.py`, `hrv.py` | 8 session features; HRV time and frequency domain; age-norm reference spectrum |
| `llm.py` | LLM providers (Gemini, Groq, OpenRouter, Ollama, OpenAI, Claude) and output validation |
| `personalize.py` | Onboarding answers → personal options; effectiveness report |
| `elder.py`, `notify.py` | Elder model and triage; caregiver alerts, nearby hospitals, laptop voice |
| `index.html` | The web interface (Everyday, Elder care, Stress & RMSSD, HRV spectrum, Learning logs, Backend) |
| `simulate_phone.py` | Sends realistic BPM, for testing without a wristband |
| `convergence_report.py` | Performance and convergence benchmark → `docs/convergence_report.html` |
| `fetch_elder_dataset.py` | Optional: downloads PhysioNet "Autonomic Aging" data and retrains the elder model |
| `notebooks/AuraLoop_walkthrough.ipynb` | Runnable walkthrough of every algorithm (no hardware needed) |
| `android/` | Android bridge app (`MainActivity.java`, manifest additions, build notes) |
| `tests/` | 38 automated tests (`pytest`) |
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
python -m pytest -q tests          # expect: 38 passed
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
| GET | `/api/export?table=readings` | Stored data as CSV (`readings`, `messages`, `sessions`, `events`) |
| GET | `/api/convergence`, `/api/trace`, `/api/ping` | Convergence log, calculation trace, connection test |

## Configuration (environment variables or `.env`)
`SPIKE_DELTA` (10), `HIGH_LIMIT` (100), `LOW_LIMIT` (50), `FLASH_HIGH` (100), `FLASH_LOW` (50), `WARMUP_READINGS` (10), `ELDER_CRIT_HIGH` (100), `ELDER_CRIT_LOW` (50), `ELDER_SHIFT` (15), `DEMO_MODE` (1), `PORT` (8000), LLM keys, and caregiver channels (`TELEGRAM_*`, `TWILIO_*`). See `.env.example`.

## Data and privacy
Readings, messages, sessions and calculations are stored locally in `auraloop.db`, and profiles in `user_data.json` / `elder_data.json`. All of these are git-ignored and never leave the laptop, except LLM calls (only the typed sentence plus short context) when a key is set. For a fresh start, delete them.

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
- More detail: `docs/USER_GUIDE.md` and the walkthrough notebook.
