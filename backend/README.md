# Lovable Transcription Backend (Python + Basic Pitch)

Dedicated Python microservice that handles heavy audio transcription so the
Lovable frontend stays light and responsive.

## What it does

- Receives an audio file (MP3 / WAV / FLAC / OGG / M4A)
- Runs **Spotify Basic Pitch** (Python, full model) for note-level transcription
- Detects BPM + downbeat with **librosa**
- Returns clean JSON: `notes`, `chords` (per-bar), `bpm`, plus the raw MIDI as
  base64 for downstream tools
- Returns the same `notes` shape the frontend already consumes
  (`{ startTimeSeconds, durationSeconds, pitchMidi, amplitude }`)

## Run locally

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Smoke test:

```bash
curl -F "file=@song.mp3" http://localhost:8000/transcribe | jq '.bpm, .noteCount'
```

## Run with Docker

```bash
docker build -t lovable-transcribe ./backend
docker run -p 8000:8000 lovable-transcribe
```

## Deploy

The image runs anywhere that supports a Python container with ~1–2 GB RAM:

- **Railway** — `railway up` from the `backend/` folder, or connect the repo.
- **Render** — New → Web Service → Docker → root `backend/`.
- **Fly.io** — `fly launch --dockerfile backend/Dockerfile`.
- **Google Cloud Run** — `gcloud run deploy --source backend`.

After deploy, set the public URL in the Lovable app as
`VITE_TRANSCRIPTION_API_URL` (e.g. `https://your-service.up.railway.app`).
The frontend automatically prefers the backend when the env var is set and
falls back to the in-browser Basic Pitch TS pipeline otherwise.

## API

### `GET /health`
```json
{ "ok": true, "service": "lovable-transcribe", "version": "1.0.0" }
```

### `POST /transcribe`
`multipart/form-data` with `file=<audio>`.

Query params (all optional):

| param | default | description |
| --- | --- | --- |
| `instrument` | `auto` | `piano` / `guitar` / `bass` / `drums` / `auto` — filters MIDI range |
| `include_midi` | `true` | include base64 MIDI blob in the response |
| `onset_threshold` | `0.5` | Basic Pitch onset probability cutoff |
| `frame_threshold` | `0.3` | Basic Pitch frame probability cutoff |
| `min_note_length_ms` | `80` | drop transient blips shorter than this |
| `min_amplitude` | `0.3` | drop low-confidence note events |

Response:

```jsonc
{
  "bpm": 92.3,
  "downbeatOffset": 0.41,
  "duration": 184.2,
  "instrument": "auto",
  "noteCount": 1247,
  "notes": [
    { "startTimeSeconds": 0.41, "durationSeconds": 0.38, "pitchMidi": 60, "amplitude": 0.71 }
  ],
  "chords": [
    { "time": 0.41, "chord": "Cmaj7", "durationBeats": 4 }
  ],
  "midiBase64": "TVRoZAAAAAYAAQAC..."
}
```

## Extending (guitar / bass / drum modes)

The `instrument` query param already gates the MIDI range. To add specialized
models (e.g. CREPE for monophonic bass, OAF/Drumtranscriber for drums), add a
branch inside `transcribe()` that swaps the inference call and keep the output
JSON shape the same — the frontend code does not need to change.

## Security notes

- Set `ALLOWED_ORIGINS="https://your-app.lovable.app"` in production.
- Set `MAX_UPLOAD_MB` to cap upload size (default 40 MB).
- Put the service behind a CDN / WAF if exposed publicly.
