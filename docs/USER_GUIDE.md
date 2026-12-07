# AuraLoop v5

## Two dashboards (v8)
**Patient app** (`http://localhost:8000/` on the laptop, the phone app's Dashboard tab, or the tunnel address): plain-language heart rate, a 15-minute chart with the usual range shaded, stress level, calm time, what helps, the Aura companion chat and a simple workout screen. Elder care keeps the big pulse, Get help and caregiver buttons. The demo buttons hide themselves once the watch has sent a reading. **Theme** changes the colours; **Settings** has doctor sharing, voice, mode and New user.

**Doctor view** (`http://localhost:8000/doctor`, or `<tunnel address>/doctor`): enter the PIN shown in the server terminal (`Doctor view : ... PIN 123456`). Set `DOCTOR_PIN=` in `.env` to keep the same PIN between restarts. The doctor sees trends, the 8 macro-BPM parameters, episodes, what helps, fitness and data quality, each tagged measured / derived / estimate / pseudo. The doctor never sees conversations; if self-harm language came up, only "support shown" with a date appears. The patient can turn sharing off in Settings, and the doctor view then shows only that sharing is off.

## What's new in v5
| You asked for | What it does now |
|---|---|
| Ask age, sex etc. at start | Every time the app opens: "Welcome back, NAME: Continue / New user". New user asks name, age, sex, activity and 5 questions. Also a **New user** button in the header. |
| Bayesian threshold | Baseline = Bayesian mean of calm readings; personal spread = Bayesian (inverse-gamma) variance. Alert lines = baseline ± max(10, spread). Shown on the dashboard. |
| Training was stuck on "stay still" | New **5-minute movement test**: Rest 2 min → Walk 1 min → Run 1 min → Recover 1 min (elder/health flag: rest, slow walk, rest). Each step moves on **by time**, with a big instruction and countdown. It personalises: resting baseline, walking rise, running rise, recovery speed (used later when you say "I walked" / "I ran"). 10 and 20-minute options add live watching afterwards. |
| Spikes/drops not flagged; very sensitive for the demo | Popup when the heart rate is **10+ bpm above or below your baseline for 2 readings in a row** (45 s between popups). |
| Popups asking what happened and what helps | **Popup 1:** "Your heart rate jumped/dropped, what were you doing?" (tap a chip or type). **Popup 2:** "What could help you right now?" 3 options + **"Or tell me what usually helps you"** (your idea is added as a new personal option and tried right away). **Popup 3:** timer, then "How do you feel now?". Answers are stored in memory, the database, the Bayesian beliefs and the Thompson priority list. |
| Simple explanation under each graph | One short plain-language line under every chart. |
| No blank values (RMSSD, SDNN, LF, HF...) | Measured when possible; otherwise estimated from published age norms adjusted for the current heart rate and personalised with this person's earlier measurements. Estimates are marked ≈. |
| Screen must flash | Red flash + banner when the **raw** pulse is **≥ 90** or **≤ 55** bpm (paused only during the walk/run steps of the test). |
| Understand any wording (OpenAI) | `llm.py`: with an OpenAI (or Claude) key, every answer is understood by the LLM ("downed a Monster after an all-nighter" → 160 mg caffeine, 4 h sleep). Output is validated, then used by the maths. No key → keyword rules. |
| Architecture diagram | `docs/architecture.svg` / `.png`, also shown in the Backend tab. |
| Performance & convergence logs | `docs/convergence_report.html` + CSVs (simulated benchmark and this person's live log); "Download convergence log" in Learning logs. Regenerate: `python convergence_report.py`. |

## Alert ranges (the defaults)
| What | When | Shown as |
|---|---|---|
| Learning first | the first 10 readings after setup or restart: no popups, baseline learns from every reading | "Learning your normal heart rate" on the dashboard |
| Spike popup | adjusted BPM above **baseline + 10** (never above **100**), 2 readings in a row | popup "Your heart rate jumped" |
| Drop popup | BPM **≤ 50**, 2 readings in a row | popup "Your heart rate dropped" |
| Red flash | raw BPM **≥ 100** or **≤ 50** | flashing screen + banner |
| Popup closes by itself | heart rate back in the normal zone for 2 readings while the popup is open | toast "back to normal" |
| Elder "Are you OK?" | ≥ 100 for 3 readings (≥ 110 for 2), or ≤ 50 for 3 readings | countdown, then caregiver alert |
| Elder spoken cue | sudden change of 15+ bpm vs the previous 30 s | "Your pulse just shifted suddenly..." |
These are demo-friendly values, not clinical limits. Change with `SPIKE_DELTA`, `HIGH_LIMIT`, `LOW_LIMIT`, `FLASH_HIGH`, `FLASH_LOW`, `ELDER_CRIT_HIGH`, `ELDER_CRIT_LOW`, `ELDER_SHIFT`, `WARMUP_READINGS`.

## How the Bayesian baseline works
- Each reading updates the baseline with a **robust Bayesian (Student-t) update**: a normal reading counts fully, a short spike counts little (weight (4+1)/(4+z²)), and a steady new level is learned within minutes, so it does **not** keep asking when your normal is simply higher.
- **"I'm fine, this is normal for me"** in a popup = a change point: the baseline's uncertainty is reopened and the alert's readings are learned in full.
- **"Not now"** = no learning, and no new popup for 3 minutes.
- The personal spread (how much your heart rate normally varies) is learned with an inverse-gamma update.

## How options are chosen (Thompson sampling)
1. Every option has a Beta(wins, losses) belief. For each popup, one random value θ is drawn from each option's Beta (that is Thompson sampling: good options are usually chosen, uncertain ones sometimes get a chance).
2. score = θ × (0.6 + 0.4 × relevance), relevance = Σ P(cause) × P(good outcome | cause, option) from the Bayesian cause belief, so options fit the likely cause.
3. **Slot 1 is always the best option from your own answers** (onboarding questions or "what helps you"), marked ★.
4. Never offered: options already tried in this alert, the option you tried last, options you said you dislike, energising options for a spike. Options already shown get a lower score, so the list changes.
5. After trying: reward = 0.60 × how you felt + 0.25 × heart-rate change + 0.15 × vagal change; **felt ≤ 4 = loss, felt ≥ 7 = win**; the Beta updates (win + 1 or loss + 1). At most 3 rounds per alert.

## Popup questions
A different question each time (never the same twice in a row) and 6 answer chips picked from a larger pool, with your own previous answers offered first ("Like last time: ..."). Every onboarding answer becomes a personal option (e.g. "Watching cricket", "Call or message my sister").

## Turn on LLM understanding (optional, free options available)
Set ONE key in the terminal, **after stopping the server and before `python server.py`**, in the same terminal:

| Provider | Cost | Get a key | Command (PowerShell) |
|---|---|---|---|
| Groq (Llama models) | free tier | console.groq.com/keys | `$env:GROQ_API_KEY = "gsk_..."` |
| Google Gemini | free tier | aistudio.google.com/apikey | `$env:GEMINI_API_KEY = "AIza..."` |
| OpenRouter (`:free` models) | free models | openrouter.ai/keys | `$env:OPENROUTER_API_KEY = "sk-or-..."` |
| Ollama on this laptop | free, offline | ollama.com, then `ollama pull llama3.2` | `$env:LLM_PROVIDER = "ollama"` |
| OpenAI | paid credits | platform.openai.com/api-keys | `$env:OPENAI_API_KEY = "sk-..."` |
| Claude | paid credits | console.anthropic.com | `$env:ANTHROPIC_API_KEY = "sk-ant-..."` |

Then `python server.py`; the startup message shows e.g. `LLM understanding : GROQ ON`. If several keys are set, free ones are used first; force one with `$env:LLM_PROVIDER = "gemini"`. Choose a model with `GROQ_MODEL`, `GEMINI_MODEL`, `OPENROUTER_MODEL`, `OLLAMA_MODEL` or `OPENAI_MODEL`; if the name is unavailable the app asks the provider for its model list and picks one. Keep a key for all new terminals with `setx GROQ_API_KEY "gsk_..."` (then open a new terminal). Free tiers have per-minute limits; if a call fails, that answer uses the keyword rules and the Backend tab shows the error. Never put keys in the code or share them in screenshots.

## Demo script (5 minutes)
1. Start: `python server.py`, open `http://localhost:8000`, choose **New user**, fill in the form.
2. Click **Start** (5 min: movement test) and follow the big instructions (or use the demo feed).
3. Press **Spike** (or climb stairs): flash at ≥ 90, popup 1 → tap "Stressed or worried" → popup 2 → type "listening to old songs" → **Add and try it** → timer → "Much better".
4. Show **Learning logs** (belief chart, evidence bars, convergence CSV, performance report) and **Backend** (architecture + every calculation).

## What changed from your old backend
| Old file | What happened |
|---|---|
| `dashboard.py` (Streamlit, temporary frontend) | **Removed.** Replaced by `index.html`, served by the backend itself. No Streamlit needed. |
| `.streamlit/config.toml` | **Removed** (only styled the Streamlit dashboard). |
| `server.py` (FastAPI) | **Replaced** by a new FastAPI `server.py`. All your old endpoints still work: `/biometrics`, `/profile`, `/checkin`, `/exercise/start`, `/exercise/complete`, `/state`. |
| `auraloop_1.py` (3-outcome engine) | **Replaced** by `auraloop.py` (8-feature engine + full Bayesian evidence model). It keeps the old functions (`label_activity`, `label_calming`, `label_water`, `recommend`) so old code still runs. |
| `personalize_1.py` | Same file, one fix: the "sit quietly" control table now uses the new outcome names (it crashed the engine before). |
| `test_personalize.py` | Same tests; one outcome name updated (`big` -> `vagal_shift`). |
| `__pycache__`, `.pytest_cache` | Not needed; Python recreates them. |

## Run it
```
pip install -r requirements.txt
python server.py                 # or: uvicorn server:app --host 0.0.0.0 --port 8000
```
Open the printed address (e.g. `http://192.168.x.x:8000`) on the phone, on the same Wi-Fi. Allow Python through the Windows firewall if asked.

**Galaxy S24 / any phone app:** keep sending exactly what you sent before:
`POST http://<laptop-ip>:8000/biometrics` with `{"hr": 78, "timestamp": 1764400000}` (seconds or milliseconds).
`POST /api/bpm {"bpm": 78}` also works. When phone data arrives the demo feed pauses automatically.

**No watch handy?** `python simulate_phone.py` sends realistic BPM with a spike every 5 minutes, like the phone would.

## Where typed input shows up in the backend
Everything typed in the interface (and every reading) appears in four places at once:
1. **The terminal running server.py**: every BPM line (raw, minus known causes, baseline, threshold, spike counter, RMSSD, stress index) and every step with its formula and numbers. Turn per-reading lines off with `LOG_READINGS=0`.
2. **`logs/auraloop.log`**: the same text, kept on disk.
3. **The Backend tab** in the interface: the calculation trace, filterable (input, bayes, episode, suggest, session, baseline, caffeine, training, learn, emergency).
4. **`auraloop.db`** (SQLite): permanent storage, see below.

Example: typing "I'm anxious about my exam" during a spike shows the keyword scores, each evidence factor (base rate, text, physiology, memory) and the posterior; finishing an exercise shows the 8 features, the labelling rule that fired, P(outcome | cause), belief before/after, the reward parts and the Thompson bandit update.

## How live input is stored and improves future outcomes
| Table in `auraloop.db` | What is saved |
|---|---|
| `readings` | every BPM, source (phone/demo), adjusted BPM, caffeine level, baseline, calm flag, RMSSD, SDNN, SI, LF/HF, stress |
| `messages` | everything the user typed, onboarding answers, every reply |
| `sessions` | every option tried, outcome, felt score, reward, the 8 features, belief after |
| `events` | the calculation trace |

It is used in three ways:
- **Memory across restarts:** `user_data.json` / `elder_data.json` keep the profile, baseline, beliefs, bandit, learned tables and the multi-turn memory (e.g. the coffee you mentioned keeps fading out on its curve after a restart).
- **Learning from history** (`learn_from_history` in `core.py`; runs at startup, at the end of training, and from the Backend tab): re-fits the baseline and the person's normal spread from the last 7 days of calm readings, re-fits the personal caffeine effect by Bayesian regression, and cross-checks each option's stored win/loss record. Phone readings are preferred over demo readings.
- **Export for future ML:** download any table as CSV from the Backend tab (`/api/export?table=readings`).

## 20-minute live training
1. Set up a profile, put the watch on, start the phone sender (or `simulate_phone.py`).
2. In the bar above the tabs pick **20 min** and press **Start training on live BPM**.
3. **Calibration (first 3 min):** sit still. No alerts; it learns the resting rate (median) and the person's normal spread (robust SD), which sets the spike threshold.
4. **Watching (remaining 17 min):** spikes/drops are flagged after 3 readings beyond the threshold, with a 30 s cooldown (60 s normally). Answer the question, pick an option, rate it. Each round updates the beliefs and the Thompson bandit.
5. **At the end:** it learns from the stored data, saves everything and summarises (readings, spikes, options tried, baseline before → after, best option so far). The progress bar and the Backend tab show it all live.
To cause a spike on purpose: climb stairs briskly for a minute, or use the Spike demo button.

## What is in which file
| File | Contains |
|---|---|
| `auraloop.py` | Bayes core, likelihood tables (17 solutions), 8-feature labelling, reward, Thompson sampling agent, evidence combination (base rate × text × physiology × memory), old-API compatibility |
| `memory.py` | Multi-turn memory: caffeine curve and learned effect, activity, meals, water, sleep, denials ("I'm not stressed"), dislikes |
| `core.py` | Both engines (Everyday, Elder care), live ingest, check-in loop, emergency flow, trace, SQLite store, training, learning from history |
| `server.py` | FastAPI routes only |
| `features.py`, `hrv.py` | 8 autonomic features; RMSSD, SDNN, Baevsky SI, Welch PSD, LF/HF, Poincaré, age-norm reference |
| `elder.py`, `notify.py`, `fetch_elder_dataset.py` | Older-adult model and menu; caregiver alerts and laptop voice; real PhysioNet data download |
| `personalize.py` | Onboarding answers → personal options, effectiveness report |
The coffee memory is in `memory.py`, not `auraloop.py`: `auraloop.py` is the maths engine, `memory.py` remembers what was said.

## Tests
`pytest -v` runs 38 tests: your 12 (`test_personalize.py`), engine (`test_v2.py`), v3 modules (`test_v3.py`), the backend end to end (`test_server.py`) and the v5 features (`test_v5.py`: popups, ±10 sensitivity, flash lines, movement test, LLM path, free providers, never-blank HRV), `test_v6.py` (no nagging at a normal heart rate, varied popups, own answers first, Bayes and Thompson maths).

## Settings (environment variables, optional)
`ANTHROPIC_API_KEY` (LLM scoring), `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` or `TWILIO_*` (caregiver alerts), `AURALOOP_DB` (database file), `LOG_READINGS` (1/0), `PORT` (8000), `DEMO_SECS` (20), `OK_SECS` (30), `ELDER_CRIT_HIGH`/`ELDER_CRIT_LOW` (130/40), `HUB_VOICE` (1/0).

## Before the demo
- For a clean start delete `auraloop.db`, `user_data.json`, `elder_data.json`, `mode.json` and `logs/`.
- Not a medical device; HRV values are estimated from BPM; emergency thresholds always use the raw pulse.
