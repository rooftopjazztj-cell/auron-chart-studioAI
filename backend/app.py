"""
Lovable Music Transcription Backend
────────────────────────────────────
Dedicated Python service that turns an uploaded audio file (MP3/WAV/etc.)
into structured note + chord JSON using Spotify Basic Pitch (Python).

The frontend (Lovable / TanStack Start app) POSTs the raw audio to
`POST /transcribe` and consumes the JSON. The shape of `notes` matches the
one already expected by `detectChordsFromNotes` in
`src/lib/audio-analysis.ts`, so the existing rendering pipeline stays intact.

Endpoints
─────────
GET  /health        — liveness probe
POST /transcribe    — multipart/form-data: file=<audio>
                       optional query: instrument=piano|guitar|bass|drums
                       returns: { bpm, notes, chords?, midiBase64 }

Run locally:
    pip install -r requirements.txt
    uvicorn app:app --host 0.0.0.0 --port 8000

Deploy: Dockerfile included → push to Railway / Render / Fly.io / Cloud Run.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import tempfile
from typing import Any, Literal

import librosa
import numpy as np
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("transcribe")

app = FastAPI(title="Lovable Transcription Service", version="1.0.0")

# CORS — open by default so the Lovable preview/published URLs can call it.
# Tighten in prod by setting ALLOWED_ORIGINS="https://your-app.lovable.app,..."
allowed = os.environ.get("ALLOWED_ORIGINS", "*")
origins = [o.strip() for o in allowed.split(",")] if allowed != "*" else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "40")) * 1024 * 1024
Instrument = Literal["piano", "guitar", "bass", "drums", "auto"]


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "lovable-transcribe", "version": "1.0.0"}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    instrument: Instrument = Query("auto"),
    include_midi: bool = Query(True),
    onset_threshold: float = Query(0.5, ge=0.0, le=1.0),
    frame_threshold: float = Query(0.3, ge=0.0, le=1.0),
    min_note_length_ms: int = Query(80, ge=10, le=2000),
    min_amplitude: float = Query(0.3, ge=0.0, le=1.0),
) -> dict[str, Any]:
    """Accept an audio upload and return BPM + note-level transcription."""
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "empty file")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"file too large (>{MAX_BYTES // 1024 // 1024}MB)")

    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    try:
        # ─── BPM via librosa ──────────────────────────────────────────────
        y, sr = librosa.load(tmp_path, sr=22050, mono=True)
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo) if tempo else None
        downbeat_offset = float(librosa.frames_to_time(beats[0], sr=sr)) if len(beats) else 0.0

        # ─── Basic Pitch transcription ────────────────────────────────────
        # `predict` returns (model_output, midi_data, note_events).
        # note_events: list of (start_s, end_s, pitch_midi, amplitude, [pitch_bends])
        _, midi_data, note_events = predict(
            tmp_path,
            ICASSP_2022_MODEL_PATH,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=min_note_length_ms,
        )

        # Instrument-aware MIDI range filter (keeps Basic Pitch generic).
        lo, hi = _range_for(instrument)
        notes = []
        for ev in note_events:
            start_s, end_s, pitch_midi, amp, *_ = ev
            if amp < min_amplitude:
                continue
            if not (lo <= int(pitch_midi) <= hi):
                continue
            dur = float(end_s - start_s)
            if dur <= 0:
                continue
            notes.append(
                {
                    "startTimeSeconds": float(start_s),
                    "durationSeconds": dur,
                    "pitchMidi": int(pitch_midi),
                    "amplitude": float(amp),
                }
            )

        notes.sort(key=lambda n: n["startTimeSeconds"])

        # ─── Lightweight chord grouping per bar (4/4) ─────────────────────
        chords = _group_chords(notes, bpm, downbeat_offset) if bpm else None

        # ─── Optional MIDI blob (base64) for downstream tooling ───────────
        midi_b64 = None
        if include_midi:
            buf = io.BytesIO()
            midi_data.write(buf)
            midi_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "bpm": bpm,
            "downbeatOffset": downbeat_offset,
            "duration": float(len(y) / sr),
            "instrument": instrument,
            "noteCount": len(notes),
            "notes": notes,
            "chords": chords,
            "midiBase64": midi_b64,
        }
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        log.exception("transcription failed")
        raise HTTPException(500, f"transcription failed: {e}") from e
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ───────────────────────── helpers ─────────────────────────

_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _range_for(instrument: str) -> tuple[int, int]:
    """Plausible MIDI range per instrument. `auto` keeps full piano range."""
    return {
        "piano": (21, 108),
        "guitar": (40, 88),
        "bass": (28, 60),
        "drums": (35, 81),
        "auto": (21, 108),
    }.get(instrument, (21, 108))


def _group_chords(
    notes: list[dict[str, Any]],
    bpm: float,
    downbeat_offset: float,
    beats_per_bar: int = 4,
) -> list[dict[str, Any]]:
    """Roll notes up to one chord-symbol per bar using simple template matching.

    The frontend has a richer Viterbi-based reasoner — this is a fast first
    pass so the JSON is immediately useful even without the frontend stage.
    """
    if not notes or not bpm:
        return []
    bar_sec = (60.0 / bpm) * beats_per_bar
    total = max(n["startTimeSeconds"] + n["durationSeconds"] for n in notes)
    n_bars = max(1, int(np.ceil((total - downbeat_offset) / bar_sec)))

    qualities = [
        ("", [0, 4, 7]),
        ("m", [0, 3, 7]),
        ("7", [0, 4, 7, 10]),
        ("m7", [0, 3, 7, 10]),
        ("Maj7", [0, 4, 7, 11]),
    ]

    out: list[dict[str, Any]] = []
    for b in range(n_bars):
        t0 = downbeat_offset + b * bar_sec
        t1 = t0 + bar_sec
        chroma = np.zeros(12, dtype=np.float64)
        bass_weight = 0.0
        for n in notes:
            ns, ne = n["startTimeSeconds"], n["startTimeSeconds"] + n["durationSeconds"]
            overlap = max(0.0, min(ne, t1) - max(ns, t0))
            if overlap <= 0:
                continue
            pc = int(n["pitchMidi"]) % 12
            w = overlap * n["amplitude"]
            if n["pitchMidi"] < 55:
                w *= 1.25
                bass_weight += w
            chroma[pc] += w
        total_w = chroma.sum()
        if total_w < 1e-3:
            out.append({"time": t0, "chord": "", "durationBeats": beats_per_bar})
            continue
        chroma /= total_w
        best_root, best_q, best_score = 0, "", -1.0
        for root in range(12):
            for suffix, ivs in qualities:
                score = float(sum(chroma[(root + iv) % 12] for iv in ivs))
                if score > best_score:
                    best_score, best_root, best_q = score, root, suffix
        chord = f"{_PITCH_NAMES[best_root]}{best_q}" if best_score > 0.42 else ""
        out.append({"time": t0, "chord": chord, "durationBeats": beats_per_bar})
    return out
