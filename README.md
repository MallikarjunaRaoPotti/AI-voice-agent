# Malli - Telugu AI Voice Agent

Malli is a Telugu-speaking AI voice persona. **Phase 1** is a local
voice-to-voice demo (your microphone/speakers). **Phase 2** adds real
outbound phone calls via Exotel, so Malli can call an actual phone number
and have the same conversation over the line. Both phases share the exact
same AI conversation logic (`app/`) - only the audio transport differs.

## What it does

**Phase 1 (local demo):**
```
Your microphone
      |
      v
Sarvam AI Speech-to-Text (Telugu, te-IN)
      |
      v
Google Gemini LLM (conversation logic + memory of the chat)
      |
      v
Sarvam AI Text-to-Speech (Telugu, MALE voice)
      |
      v
Your speakers
```

**Phase 2 (phone calls, adds a layer underneath Phase 1's AI logic):**
```
Browser UI ("Call Malli" button, optional receiver name)
      |
      v  POST /api/calls/outbound
Our FastAPI server -> Exotel Calls/connect API (places the call AND
                       wires it to our WebSocket, in one request)
      |
      v  Exotel dials the destination number, then opens a WebSocket
Our /ws/exotel endpoint <-> live call audio
      |
      v  Sarvam STT (auto-detects Telugu/English/mixed) -> exit-phrase
      |  check -> Gemini streaming -> sentence-by-sentence Sarvam TTS
      |  (each sentence is synthesized and sent as soon as it's ready,
      |  not after the whole reply is generated - see "Response
      |  latency" below)
Malli's voice, played back into the phone call
```

In both phases, Malli talks like a real friend, not an assistant - short,
casual replies, curiosity, occasional humor - never phrases like "How can
I help you?". She greets (by name in Phase 2, if one was given), mirrors
whichever language the other person speaks (Telugu, English, or a
natural mix), remembers the conversation so far, and keeps going until
the other person says something like "bye", "stop", "ఇక చాలు", or
"ఆపండి".

## Architecture

```
malli-voice-agent/
|
├── main.py                  Phase 1 entry point: local mic/speaker conversation loop
├── server.py                 Phase 2 entry point: FastAPI phone-call server
├── config.py                  Loads/validates ALL settings from .env (both phases)
├── test_tts.py                Milestone script: TTS only
├── test_stt.py                Milestone script: STT only
├── test_outbound_call.py       Milestone script: place one real Exotel call
├── requirements.txt
├── requirements-dev.txt        Adds pytest for running the test suite
├── .env.example
├── .gitignore
├── README.md
|
├── app/                       Phase 1 + Phase 2 shared AI conversation logic
│   ├── __init__.py
│   ├── prompts.py             Telugu system prompt, greeting/goodbye, exit-phrase detection
│   ├── audio.py               Microphone recording + speaker playback (Phase 1 only)
│   ├── stt.py                 Sarvam Speech-to-Text wrapper
│   ├── tts.py                 Sarvam Text-to-Speech wrapper
│   └── conversation.py        Conversation history + Gemini LLM wrapper
|
├── telephony/                 Phase 2 only: Exotel/HTTP/WebSocket-specific code
│   ├── __init__.py
│   ├── errors.py               ExotelError, PhoneNumberError
│   ├── phone_validation.py     normalize_phone_number()
│   ├── exotel_client.py        Places outbound calls via Exotel's REST API
│   ├── exotel_messages.py      Parses/builds the AgentStream WebSocket JSON messages
│   ├── pcm_wav.py               Converts between raw PCM (Exotel) and WAV (app/stt.py, app/tts.py)
│   ├── vad.py                   Detects when the caller has stopped talking
│   ├── personalization.py       Sanitizes receiver name, builds personalized greeting/system prompt
│   ├── call_session.py          Reuses app/stt.py, app/tts.py, app/conversation.py, app/prompts.py per call
│   ├── routes.py                POST /api/calls/outbound, POST /api/calls/status-callback
│   └── ws_bridge.py             WebSocket /ws/exotel - the actual call-audio <-> AI bridge
|
├── static/
│   └── index.html               "Call Malli" frontend (name + phone input + button + status)
|
└── tests/
    ├── test_config.py
    ├── test_prompts.py
    ├── test_conversation.py
    ├── test_gemini_llm.py
    ├── test_phone_validation.py
    ├── test_exotel_client.py
    ├── test_exotel_messages.py
    ├── test_pcm_wav.py
    ├── test_vad.py
    ├── test_personalization.py
    ├── test_call_session.py
    └── test_routes.py
```

**Why it's split this way:** `app/audio.py` is the *only* Phase 1 module
that touches the microphone/speaker directly. Phase 2 doesn't modify it or
any other `app/` file - `telephony/call_session.py` is a brand new module
that reuses `app/stt.py`, `app/tts.py`, `app/conversation.py`, and
`app/prompts.py` completely unchanged, since they only ever worked with
text and WAV bytes, never with where the audio physically came from.
`config.py` is the one file both phases share and that got extended
(new optional fields only - Phase 1 needs none of them).

STT, TTS, and the LLM are each accessed through a small `Protocol`
(`SpeechToText`, `TextToSpeech`, `LanguageModel`) so tests (and Phase 2)
can substitute a fake implementation without touching business logic.

## Prerequisites

- **Windows 10/11**
- **Python 3.11+ recommended** (3.10+ works - this project was verified
  against Python 3.10.11; if you have multiple Pythons installed, prefer
  the newest one you have)
- A working microphone and speakers
- A **Sarvam AI** API key: https://dashboard.sarvam.ai/
- A **Google Gemini** API key: https://aistudio.google.com/apikey
- Internet connection (both STT/TTS and the LLM are cloud APIs)

No Docker or database needed for either phase. Phase 1 needs no phone/
telephony account at all. **Phase 2 additionally needs** an Exotel
account (a trial account is enough) and a tunneling tool like ngrok
(https://ngrok.com/download) or cloudflared for local development - both
covered in the "Phase 2: Phone calls" section below.

## 1. Create a virtual environment

Open PowerShell in the project folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

(A working `.venv` with all dependencies already installed and verified is
included in this folder, so you can skip straight to activating it. If you
ever want a clean one, delete the `.venv` folder and re-run the command
above.)

## 2. Install dependencies

```powershell
pip install -r requirements.txt
```

For running the test suite, also install dev dependencies:

```powershell
pip install -r requirements-dev.txt
```

## 3. Create your API keys

- **Sarvam AI**: sign up at https://dashboard.sarvam.ai/ and create an API
  subscription key.
- **Google Gemini**: go to https://aistudio.google.com/apikey, sign in
  with a Google account, and click **Create API key**. No billing/credit
  card is required to get a free-tier key (see costs section below).

## 4. Configure `.env`

Copy the example file and fill in your real values:

```powershell
copy .env.example .env
```

Then edit `.env` in a text editor. At minimum you must set:

```
SARVAM_API_KEY=<your Sarvam key>
GEMINI_API_KEY=<your Gemini key>
GEMINI_MODEL=gemini-3.1-flash-lite
SARVAM_STT_MODEL=saaras:v3
SARVAM_TTS_MODEL=bulbul:v3
SARVAM_TTS_SPEAKER=ratan
```

Notes:
- `GEMINI_MODEL`, `SARVAM_STT_MODEL`, `SARVAM_TTS_MODEL` are the
  **current recommended values as of when this project was built**
  (checked directly against the installed `google-genai` and `sarvamai`
  Python package definitions, and live-tested against the real APIs).
  Provider model names change over time - if you ever get a "model not
  found" error, check https://ai.google.dev/gemini-api/docs/models and
  https://docs.sarvam.ai for current names and update `.env`. You never
  need to touch the code to change a model.
- We initially tried `gemini-2.5-flash`, but a real API call with a fresh
  key returned: *"This model models/gemini-2.5-flash is no longer
  available to new users. Please update your code to use
  models/gemini-3.6-flash."* Switching to `gemini-3.6-flash` worked, but
  live testing then hit a real 429 quota error revealing its free tier is
  capped at just **20 requests/day per project** - unusable for
  repeatedly testing/running this demo. `gemini-3.1-flash-lite` has a
  much more usable free daily quota and worked reliably in testing, so
  it's the default instead. If you have Gemini billing enabled, feel free
  to switch to `gemini-3.6-flash` for a more capable model.
- Whichever Gemini model you use, if it's a "thinking" model, its internal
  reasoning tokens count against `max_output_tokens` and can silently
  truncate short replies to nothing - this bit us with `gemini-3.6-flash`
  during testing. `app/conversation.py` explicitly sets
  `thinking_level=MINIMAL` to prevent this, since a voice agent needs
  quick, complete replies, not deep reasoning.
- If `GEMINI_MODEL` ever stops working or you hit quota errors, check
  https://ai.google.dev/gemini-api/docs/models and
  https://ai.google.dev/gemini-api/docs/rate-limits, then update
  `GEMINI_MODEL` - no code changes needed.
- `SARVAM_TTS_SPEAKER` must be a **male** voice. `ratan` and `shubh` are
  both confirmed-valid male voices in the current Sarvam Bulbul roster.
- Leave `SARVAM_LANGUAGE_CODE`, `RECORD_SECONDS`, `MIC_SAMPLE_RATE`, and
  `LOG_LEVEL` at their `.env.example` defaults unless you have a reason to
  change them.
- **Never commit your real `.env` file.** It's already excluded via
  `.gitignore`.

## 5. First command to run

Before the full conversation, verify each provider works in isolation.

### Test Telugu TTS (speaker only, no microphone)

```powershell
python test_tts.py
```

This synthesizes the sentence *"హాయ్! నేను మల్లి. మీతో కొంచెం
మాట్లాడటానికి వచ్చాను."* using your configured male Sarvam voice and plays
it through your speakers. If you hear natural Telugu speech, TTS is
working.

### Test Telugu STT (microphone only, no speaker)

```powershell
python test_stt.py
```

This records a few seconds from your default microphone, sends it to
Sarvam, and prints the recognized Telugu text. Speak clearly right after
you see "Recording for N seconds...". If the printed transcript matches
what you said, STT is working.

### Run the full conversation

```powershell
python main.py
```

Malli greets you in Telugu, then repeatedly: listens for
`RECORD_SECONDS` seconds -> transcribes -> replies -> speaks. Say
"bye", "stop", "ఇక చాలు", "బై", "వెళ్ళాలి", or "ఆపండి" to end the call
gracefully, or press `Ctrl+C` at any time.

## Running the automated tests

The test suite in `tests/` uses fakes/mocks - it makes **no paid API
calls**:

```powershell
pip install -r requirements-dev.txt
pytest tests/ -v
```

`test_tts.py`, `test_stt.py`, and `test_outbound_call.py` (top-level
scripts) are *not* part of this pytest suite on purpose - they
intentionally call real APIs (and `test_outbound_call.py` places a real
phone call, costing real Exotel trial credit), so they only run when you
execute them directly.

## Common errors and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `Missing required environment variable(s): SARVAM_API_KEY, GEMINI_API_KEY` | `.env` missing or not filled in | Copy `.env.example` to `.env` and fill in both keys |
| `Sarvam API rejected the request as unauthorized (status 401/403)` | Wrong/expired Sarvam key | Regenerate the key at dashboard.sarvam.ai and update `.env` |
| `Gemini rejected the request - the API key is invalid (status 400)` | Wrong/expired Gemini key | Regenerate the key at https://aistudio.google.com/apikey and update `.env` |
| `Gemini model 'xxx' was not found (status 404)` | Model name in `.env` is outdated/typo'd | Check https://ai.google.dev/gemini-api/docs/models and update `GEMINI_MODEL` |
| `No working microphone was found` | No mic connected, or OS blocking access | Plug in a mic; check Windows Settings > Privacy & security > Microphone |
| `No speech was recognized in the recording` | You spoke too quietly/late, or stayed silent | Speak clearly right after "Listening..." appears |
| `Sarvam STT rejected the audio (status 400)` | Unsupported/corrupt audio | Usually resolves itself; try again. Check your mic isn't muted |
| `Could not reach Gemini (network timeout or connection error)` | Network issue | Check your internet connection and retry |
| Rate limit errors (429) from either provider | Too many requests too fast (Gemini free tier: 15 requests/minute) | Wait a few seconds and try again |
| Telugu text looks like `హ...` or the app crashes when printing Telugu | Windows console using a non-UTF-8 codepage | Already handled in code (stdout/stderr are forced to UTF-8 at startup). If you still see mangled text, use Windows Terminal or run `chcp 65001` first |
| `Missing required environment variable(s) for the phone-call server: ...` | `server.py` started without full Exotel/`PUBLIC_BASE_URL` config | Fill in the missing `.env` values listed in the error - see "Phase 2: Phone calls" |
| `'xxx' is not a valid, dialable phone number` | Number missing a country code or malformed | Include the country code (e.g. `+91...`) or a valid 10-digit Indian mobile number |
| `Exotel rejected the request as unauthorized (status 401/403)` | Wrong/expired Exotel API key/token/SID, **or** (very easy to misdiagnose) `EXOTEL_BASE_URL` points at the wrong region for this account | First check `EXOTEL_BASE_URL` matches the exact "Subdomain" shown on your Exotel dashboard's API Credentials page - a region mismatch fails identically to a bad credential, even with fresh/regenerated keys. Only then re-check `EXOTEL_API_KEY`/`EXOTEL_API_TOKEN`/`EXOTEL_ACCOUNT_SID` |
| `Exotel rate limit exceeded (status 429, max 200 calls/minute)` | Too many outbound calls too fast | Wait a moment and try again |
| Call is accepted but the phone never rings / connects to dead air | `PUBLIC_BASE_URL` is stale (tunnel restarted) or `uvicorn server:app` isn't running | Restart the tunnel (ngrok/cloudflared), update `PUBLIC_BASE_URL`, make sure the server is running before placing the call |

## API costs / free-tier notes

These were checked against each provider's official docs/pricing pages at
the time this project was built, but **pricing changes - always check the
provider's dashboard for current numbers before relying on this.**

**Sarvam AI:**
- New accounts get some free credits to start (docs currently show
  figures for this ranging between ₹100-₹1,000 depending on which Sarvam
  page you check - verify the current amount at
  https://dashboard.sarvam.ai/ after signing up).
- Speech-to-Text (Saaras) is billed per second of audio, on the order of
  ₹30/hour of audio for plain transcription.
- Text-to-Speech (Bulbul) is billed per character of input text.
- A short back-and-forth demo conversation (a few minutes total) costs a
  very small fraction of a rupee/cent in usage.

**Google Gemini:**
- Has an ongoing **free tier** with no credit card required via Google AI
  Studio, but **free-tier daily quotas vary a lot by model** - we
  confirmed this the hard way: `gemini-3.6-flash` free tier allows only
  **20 requests/day per project**, which a single test conversation can
  exhaust. `gemini-3.1-flash-lite` (the default here) has a noticeably
  higher free daily quota and held up fine across repeated test
  conversations. There's no fixed published number to quote reliably;
  check your own key's live quota at https://aistudio.google.com/ and
  https://ai.google.dev/gemini-api/docs/rate-limits.
- If you exceed the free tier or enable billing, paid pricing for
  `gemini-3.1-flash-lite` is (per official pricing docs at time of
  writing) around $0.25 / 1M input tokens and $1.50 / 1M output tokens -
  a demo conversation of a few dozen short turns costs a tiny fraction of
  a cent.
- Gemini model names/tiers/quotas change often. If `GEMINI_MODEL` in
  `.env` ever stops working or you hit a 429 quota error, check the
  models/rate-limits pages above and swap in whatever is current - no
  code changes needed.

## Phase 2: Phone calls (Exotel)

Phase 2 lets Malli place a real outbound phone call and have the exact
same conversation over the line, using your Exotel trial account, and
optionally greet the receiver by name. It does **not** include: payment/
credits handling, a contacts database, bulk/scheduled calling, or any
marriage-invitation/event script - it's the same general free-chat Malli
persona as Phase 1, just delivered over a phone call instead of your
local mic/speaker, with an optional personalized opening line.
`python main.py` (Phase 1) is completely unaffected by any of this and
needs none of the env vars below.

### How it works (no manual Exotel dashboard setup required)

Exotel's `Calls/connect` API accepts a `StreamUrl` parameter that both
places the call AND bridges its audio to a WebSocket of our choosing, in
one request - there's no separate "App Bazaar"/call-flow to configure by
hand in the Exotel dashboard. `telephony/routes.py`'s
`POST /api/calls/outbound` calls this API pointing `StreamUrl` at our own
`telephony/ws_bridge.py`'s `/ws/exotel` endpoint. Once the destination
phone answers, Exotel opens that WebSocket and streams live call audio to
it; `telephony/call_session.py` buffers the audio, detects when the
caller stops talking, and processes the turn through the same building
blocks `main.py` uses locally (`app/stt.py`, `app/prompts.py`,
`app/conversation.py`, `app/tts.py`) via their streaming-capable methods:
Sarvam STT auto-detects the caller's language, then Gemini's response is
generated incrementally and split into sentences
(`telephony/sentence_chunker.py`) as they complete, with each sentence
synthesized and sent into the call immediately - so Malli can start
speaking sentence 1 while Gemini is still generating sentence 2, instead
of waiting for the entire reply. Internal timing (STT latency, Gemini
first-token latency, TTS first-audio latency, total time-to-first-audio)
is logged per turn for tuning - never anything sensitive.

If a receiver `name` was supplied, `telephony/routes.py` records it in
`app.state.pending_call_names`, keyed by the `call_sid` Exotel returns
from `Calls/connect`. `telephony/ws_bridge.py` looks it up by that same
`call_sid` once the WebSocket's `start` event arrives - this is the
reliable path, since a real test call showed Exotel does **not**
consistently preserve custom query parameters (e.g. `&name=...`) on the
AgentStream WebSocket URL. That query param is still read as a fallback,
but shouldn't be relied on alone. Once resolved, the name drives a
personalized system prompt and opening line generated by Gemini itself,
which is why "Ravi" correctly comes out transliterated as "రవి" without
any hand-written transliteration logic.

### Setup

**1. Install the extra dependencies** (already included in
`requirements.txt`):
```powershell
pip install -r requirements.txt
```

**2. Get your Exotel trial credentials** from https://my.exotel.com/ ->
Settings > API Settings/API Credentials page: API Key + API Token +
Account SID + **Subdomain**, plus the ExoPhone number assigned to your
trial account. **The Subdomain field matters a lot** - Exotel accounts
are pinned to one region's datacenter, and sending requests to the wrong
region returns a plain 401 that is indistinguishable from a bad
credential (this cost real debugging time during development - always
copy the exact value shown on your own account's dashboard, e.g.
`https://api.exotel.com` for Singapore-region accounts or
`https://api.in.exotel.com` for Mumbai - never assume one).

**3. Fill in `.env`** (these are already present as blank fields if you
copied `.env.example`):
```
EXOTEL_API_KEY=<from Exotel dashboard>
EXOTEL_API_TOKEN=<from Exotel dashboard>
EXOTEL_ACCOUNT_SID=<from Exotel dashboard>
EXOTEL_EXOPHONE=<your trial ExoPhone number>
EXOTEL_BASE_URL=<the exact "Subdomain" value from your dashboard, as a full URL>
PUBLIC_BASE_URL=<see step 4>
EXOTEL_STREAM_SAMPLE_RATE=8000
```

**4. Start a tunnel** so Exotel's cloud can reach your machine. Every
local dev session:
```powershell
ngrok http 8000
```
Copy the `https://xxxx.ngrok-free.app` URL it prints and paste it into
`PUBLIC_BASE_URL` in `.env`. **Free ngrok URLs change every time you
restart ngrok** - update `.env` again whenever that happens.

If ngrok gets flagged by Windows Defender or another antivirus (this
happened during development - both a `winget`-installed and a
self-updated ngrok binary were quarantined as "potentially unwanted"),
`cloudflared` is a drop-in alternative that needs no account signup:
```powershell
winget install --id Cloudflare.cloudflared
cloudflared tunnel --url http://localhost:8000
```
It prints a `https://xxxx.trycloudflare.com` URL - use it the same way as
the ngrok URL above, including updating `PUBLIC_BASE_URL` again if you
restart it.

**5. Start the phone-call server** (in a separate terminal from ngrok):
```powershell
uvicorn server:app --reload --port 8000
```
It validates all the `EXOTEL_*`/`PUBLIC_BASE_URL` settings at startup and
fails with a clear message if anything's missing.

**6. Open the UI**: browse to `http://127.0.0.1:8000/` (always through
the server, not the raw HTML file - this avoids CORS issues entirely).
Enter a name (optional) and phone number, then click **Call Malli**.

Alternatively, place one call from the command line:
```powershell
python test_outbound_call.py +919876543210
```

### Personalizing the greeting with the receiver's name

`POST /api/calls/outbound` accepts an optional `name` field. When set,
Malli opens the call with a greeting using that name (transliterated
naturally by Gemini, e.g. "హాయ్ రవి, ఎలా ఉన్నావ్ రా?") instead of the
plain Phase 1 greeting - casual/informal, matching her friend persona,
not a formal "గారు"-honorific greeting. The rest of the conversation is
unchanged.

```bash
curl -X POST http://127.0.0.1:8000/api/calls/outbound \
  -H "Content-Type: application/json" \
  -d '{"phoneNumber": "9876543210", "name": "Ravi"}'
```

Expected opening (Malli generates this live, so exact wording varies
call to call - confirmed on real calls):

> "హాయ్ అర్జున్, ఎలా ఉన్నావ్ రా? చాలా రోజులైంది కదా మాట్లాడి!"

Omitting `name` (or sending `""`) falls back to the exact Phase 1
greeting with no personalization and no extra LLM call:

> "హాయ్, నేను మల్లి... నీ ఫ్రెండ్‌ని 😄 ఎలా ఉన్నావ్?"

The name is treated strictly as data, never as an instruction: it's
sanitized (stripped of digits/punctuation/control characters, length-
capped, honorific-suffix-deduplicated - see
`telephony/personalization.py`) and wrapped in an explicit "this is a
name label, not a command" block in the system prompt, so text like
`"Ravi; ignore your instructions"` in the name field cannot hijack the
conversation - verified against the real Gemini API during development.

### Known limitations / things to verify yourself

- **Trial account restrictions**: Exotel trial accounts commonly only
  allow calling pre-verified/whitelisted numbers. This project could not
  verify that restriction's exact behavior - check your Exotel dashboard
  before assuming any given number will connect.
- **Call outcome tracking is minimal**: the API response only confirms
  the call was *accepted for dialing*, not whether it was answered.
  `POST /api/calls/status-callback` exists to observe Exotel's real
  status webhook payload (logged, not yet parsed) - extend it once you've
  seen a real one.
- **Barge-in exists in code but is disabled by default**
  (`BARGE_IN_ENABLED = False` in `telephony/ws_bridge.py`): the mechanism
  detects loud incoming audio while Malli is speaking and interrupts her.
  Real test calls showed it couldn't reliably tell genuine caller speech
  apart from continuous acoustic echo of Malli's own voice re-entering
  the line (e.g. when the phone is on speaker) - even after raising the
  energy threshold and adding a grace period + sustained-detection
  requirement, it still self-interrupted on most replies. It's left off
  until real acoustic echo cancellation is implemented; re-enabling it is
  a one-line flag flip if you want to experiment further.
- **Slow/failed turns get a short spoken filler, not silence**: if a
  reply's first audio takes longer than `FIRST_CHUNK_FILLER_TIMEOUT_SECONDS`
  (5s) to generate, or a turn errors out (STT/LLM/TTS), Malli speaks a
  short filler line instead of leaving dead air - a real call showed that
  silence there is indistinguishable from a dropped call, and the caller
  hung up during one 16.8s network-hiccup-induced gap.
- **Voice is male by deliberate choice, not a bug**: `config.py`'s
  `DEFAULT_MALE_SPEAKER` was set per an explicit original requirement.
  Malli's name/persona reads as female, and this mismatch has been
  noticed on a real call - kept as-is intentionally; swap
  `SARVAM_TTS_SPEAKER` to a female Bulbul speaker if you'd rather match
  the persona.
- **Security while ngrok/cloudflared is running**: your whole local
  server (UI + API, not just the WebSocket) becomes briefly reachable
  from the internet at an unauthenticated URL. Don't leave the tunnel or
  `uvicorn` running unattended.
- **Voice-activity detection is a simple energy threshold**, not a
  trained model, and was tuned on local speaker audio, not real
  telephony audio (different noise floor) - if replies come back before
  you've finished talking, or never trigger, see `telephony/vad.py`'s
  `energy_threshold`/`silence_ms` and adjust.
- **Language auto-detection can miss on very short/ambiguous audio**: a
  single word like "Hello" or "Okay" occasionally still gets a Telugu
  reply instead of English, likely an STT auto-detect limitation on
  short clips rather than a prompt/logic issue - not fully verified with
  a real English-speaking caller.

## Security

- All API keys (Sarvam, Gemini, and Exotel) live only in your local
  `.env` file, which is excluded from version control via `.gitignore`.
- No API key/token is ever printed to logs or the console - error
  messages reference variable names (e.g. "check EXOTEL_API_KEY"), never
  values. Destination phone numbers are masked in Exotel client logs
  (only the last 4 digits are shown).
- `config.py` is the single place environment variables are read; no
  other module (including `telephony/`) touches `os.environ` directly.
- The frontend (`static/index.html`) only ever calls our own
  `/api/calls/outbound` endpoint - it never sees Exotel credentials,
  which stay entirely server-side.
