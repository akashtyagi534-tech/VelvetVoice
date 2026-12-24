"""VelvetVoice FastAPI server — CPU-friendly voice cloning, voice design and TTS.

Endpoints
---------
GET  /health            -> {"status": "ok"}
POST /tts/clone         -> {text, reference_audio, voice_name} -> WAV (or JSON)
POST /tts/design        -> {text, description}                -> WAV (or JSON)
POST /tts/speak         -> {text, voice_id}                   -> WAV (or JSON)
GET  /voices            -> saved cloned/designed voice profiles
DELETE /voices/{id}     -> remove a saved profile

`reference_audio` accepts base64, a `data:audio/...;base64,...` data URL, an
http(s) URL, or a multipart file upload. WAV, MP3, M4A and WebM/Opus are
converted to mono 24 kHz PCM WAV with ffmpeg; duration must be 3 s to 3 min.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("velvetvoice")

BUNDLE = os.getenv("VELVET_BUNDLE", "mini")
DEVICE = os.getenv("VELVET_DEVICE", "cpu")
CODEC = os.getenv("VELVET_CODEC", "24k")
CPU_THREADS = int(os.getenv("VELVET_CPU_THREADS", "2"))
FLOW_GAIN = float(os.getenv("VELVET_FLOW_GAIN", "1.1"))
CACHE_DIR = os.getenv("VELVET_CACHE_DIR", str(Path.cwd() / "velvet_models"))
VOICES_DIR = Path(os.getenv("VOICES_DIR", str(Path.cwd() / "data" / "voices")))
PROFILES_FILE = VOICES_DIR / "profiles.json"

MIN_REF_SECONDS = 3.0
MAX_REF_SECONDS = 180.0
MAX_TEXT_CHARS = 2000
MAX_REF_BYTES = 30 * 1024 * 1024

VOICES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------- engine
class VelvetEngine:
    """Lazy, thread-safe single model instance shared by clone/design/speak."""

    def __init__(self) -> None:
        self._model: Any = None
        self._lock = threading.Lock()
        self._load_error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def preload(self) -> None:
        try:
            self.get()
        except Exception as exc:  # pragma: no cover - deploy environment dependent
            self._load_error = str(exc)
            log.exception("VelvetVoice preload failed: %s", exc)

    def get(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from velvet_tts import VelvetVoice

            started = time.time()
            log.info(
                "Loading VelvetVoice bundle=%s codec=%s device=%s threads=%s cache=%s",
                BUNDLE, CODEC, DEVICE, CPU_THREADS, CACHE_DIR,
            )
            # load_mode="voice_gen" loads the TTS backbone + voice generator and skips the
            # heavy llama.cpp text normalizer; the normalizer is not needed for TTS.
            self._model = VelvetVoice(
                load_mode="voice_gen",
                bundle=BUNDLE,
                codec=CODEC,
                device=DEVICE,
                cpu_threads=CPU_THREADS,
                flow_gain=FLOW_GAIN,
                cache_dir=CACHE_DIR,
            )
            self._load_error = None
            log.info("VelvetVoice ready in %.1fs", time.time() - started)
            return self._model


ENGINE = VelvetEngine()
GEN_LOCK = threading.Lock()  # one generation at a time keeps CPU/RAM bounded


def _generate(text: str, voice_source: str | Path, out_path: Path) -> None:
    velvet = ENGINE.get()
    with GEN_LOCK:
        result = velvet.gen(text, voice=str(voice_source), output_path=str(out_path))
    if not out_path.exists() or out_path.stat().st_size < 44:
        # Some versions append .wav if no suffix is given; resolve the produced file.
        alt = out_path.with_suffix(".wav")
        if alt.exists() and alt is not out_path:
            shutil.move(str(alt), str(out_path))
        else:
            raise RuntimeError("VelvetVoice did not produce audio")
    if result is None:
        raise RuntimeError("VelvetVoice returned no result")


# ------------------------------------------------------------------- profiles
def _read_profiles() -> list[dict[str, Any]]:
    if not PROFILES_FILE.exists():
        return []
    try:
        data = json.loads(PROFILES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        log.warning("profiles.json was unreadable; resetting profile index")
        return []


def _write_profiles(profiles: list[dict[str, Any]]) -> None:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROFILES_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, PROFILES_FILE)


def _slugify(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return (clean[:36] or "voice")


def _new_voice_id(name: str) -> str:
    return f"{_slugify(name)}-{uuid.uuid4().hex[:8]}"


def _profile_path(profile: dict[str, Any]) -> Path:
    filename = str(profile.get("file") or f"{profile.get('id', '')}.wav")
    # Prevent traversal from a tampered profiles.json.
    filename = Path(filename).name
    path = VOICES_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Voice profile audio is missing on the server")
    return path


# --------------------------------------------------------------------- payload
async def _parse_payload(request: Request) -> tuple[dict[str, Any], bytes | None, str | None]:
    """Return (fields, uploaded_bytes, uploaded_mime) from JSON or multipart."""
    ctype = (request.headers.get("content-type") or "").lower()
    if ctype.startswith("multipart/form-data") or ctype.startswith("application/x-www-form-urlencoded"):
        form = await request.form()
        fields: dict[str, Any] = {}
        for key in form.keys():
            value = form.get(key)
            if hasattr(value, "read"):
                continue
            fields[key] = value
        upload = form.get("reference_audio") or form.get("file") or form.get("audio")
        if upload is not None and hasattr(upload, "read"):
            data = await upload.read()
            mime = getattr(upload, "content_type", None) or ""
            return fields, data, mime
        return fields, None, None
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Request body must be JSON or multipart form data") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")
    return body, None, None


def _clean_text(value: Any, field: str, *, required: bool = True) -> str:
    if value is None:
        if required:
            raise HTTPException(status_code=422, detail=f"'{field}' is required")
        return ""
    if not isinstance(value, str):
        raise HTTPException(status_code=422, detail=f"'{field}' must be a string")
    text = value.strip()
    if required and not text:
        raise HTTPException(status_code=422, detail=f"'{field}' cannot be empty")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=422, detail=f"'{field}' is too long (max {MAX_TEXT_CHARS} characters)")
    return text


# ----------------------------------------------------------- reference audio
def _guess_ext(mime: str, fallback: str = "wav") -> str:
    m = (mime or "").lower()
    if "mpeg" in m or "mp3" in m:
        return "mp3"
    if "mp4" in m or "m4a" in m or "aac" in m:
        return "m4a"
    if "webm" in m or "ogg" in m or "opus" in m:
        return "webm"
    if "wav" in m or "wave" in m:
        return "wav"
    if "flac" in m:
        return "flac"
    return fallback


def _decode_reference(value: Any) -> tuple[bytes, str]:
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(status_code=422, detail="'reference_audio' is required (base64, data URL or http URL)")
    raw = value.strip()
    if raw.startswith(("http://", "https://")):
        try:
            with urllib.request.urlopen(raw, timeout=30) as resp:  # noqa: S310 - user-supplied reference
                mime = resp.headers.get("Content-Type", "")
                data = resp.read(MAX_REF_BYTES + 1)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not download reference_audio: {exc}") from exc
        if len(data) > MAX_REF_BYTES:
            raise HTTPException(status_code=413, detail="reference_audio is too large (max 30 MB)")
        return data, _guess_ext(mime)
    mime = ""
    if raw.startswith("data:"):
        header, _, payload = raw.partition(",")
        mime = header[5:].split(";")[0]
        raw = payload
    clean = re.sub(r"\s+", "", raw)
    # Tolerate URL-safe base64 and missing padding from browser encoders.
    clean = clean.replace("-", "+").replace("_", "/")
    clean += "=" * (-len(clean) % 4)
    try:
        data = base64.b64decode(clean, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="reference_audio is not valid base64") from exc
    if len(data) < 256:
        raise HTTPException(status_code=400, detail="reference_audio is empty or too small")
    if len(data) > MAX_REF_BYTES:
        raise HTTPException(status_code=413, detail="reference_audio is too large (max 30 MB)")
    return data, _guess_ext(mime)


def _run(cmd: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)


def _probe_duration(path: Path) -> float:
    proc = _run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        timeout=60,
    )
    if proc.returncode != 0:
        raise HTTPException(status_code=400, detail="Could not read reference audio; upload WAV, MP3 or M4A")
    try:
        return float(proc.stdout.decode().strip().splitlines()[0])
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not determine reference audio duration") from exc


def _prepare_reference(data: bytes, ext: str, workdir: Path) -> tuple[Path, float, int]:
    """Convert arbitrary audio bytes to a mono 24 kHz PCM16 WAV and validate duration."""
    ext = re.sub(r"[^a-z0-9]", "", (ext or "wav").lower()) or "wav"
    src = workdir / f"reference_in.{ext}"
    src.write_bytes(data)
    duration = _probe_duration(src)
    if duration < MIN_REF_SECONDS:
        raise HTTPException(
            status_code=422,
            detail=f"Reference audio is {duration:.1f}s; minimum is {MIN_REF_SECONDS:.0f} seconds",
        )
    if duration > MAX_REF_SECONDS:
        raise HTTPException(
            status_code=422,
            detail=f"Reference audio is {duration:.1f}s; maximum is {MAX_REF_SECONDS:.0f} seconds (3 minutes)",
        )
    wav_path = workdir / "reference_24k.wav"
    proc = _run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
         "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", "-vn", str(wav_path)],
        timeout=180,
    )
    if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 44:
        detail = proc.stderr.decode(errors="replace")[-300:] or "ffmpeg conversion failed"
        raise HTTPException(status_code=400, detail=f"Could not convert reference audio: {detail}")
    try:
        with wave.open(str(wav_path), "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Converted reference WAV is invalid") from exc
    return wav_path, duration, rate


# ----------------------------------------------------------------- response
def _audio_response(
    wav_path: Path,
    *,
    payload: dict[str, Any],
    reply_format: str,
    voice_id: str,
    voice_name: str,
    voice_type: str,
    text: str,
    sample_rate: int,
    extra: dict[str, Any] | None = None,
) -> Response:
    audio_bytes = wav_path.read_bytes()
    headers = {
        "X-Voice-Id": voice_id,
        "X-Voice-Name": voice_name,
        "X-Voice-Type": voice_type,
        "X-Audio-Sample-Rate": str(sample_rate),
        "Cache-Control": "no-store",
    }
    if reply_format == "json":
        body: dict[str, Any] = {
            "voice_id": voice_id,
            "voice_name": voice_name,
            "voice_type": voice_type,
            "mime_type": "audio/wav",
            "sample_rate": sample_rate,
            "text": text,
            "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
        }
        if extra:
            body.update(extra)
        return JSONResponse(body, headers=headers)
    return Response(content=audio_bytes, media_type="audio/wav", headers=headers)


def _reply_format(payload: dict[str, Any], request: Request) -> str:
    fmt = request.query_params.get("response_format") or request.query_params.get("format") or payload.get("response_format") or "wav"
    return "json" if str(fmt).lower() == "json" else "wav"


def _sample_rate_of(wav_path: Path) -> int:
    try:
        with wave.open(str(wav_path), "rb") as w:
            return w.getframerate()
    except Exception:
        return 24000


def _save_generated(tmp_wav: Path, final_wav: Path) -> None:
    tmp_wav.replace(final_wav)


# --------------------------------------------------------------------- routes
@asynccontextmanager
async def lifespan(_: FastAPI):
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=ENGINE.preload, name="velvet-preload", daemon=True).start()
    yield


app = FastAPI(title="VelvetVoice API", version="0.4.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Voice-Id", "X-Voice-Name", "X-Voice-Type", "X-Audio-Sample-Rate",
    ],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/voices")
def list_voices() -> dict[str, Any]:
    profiles = _read_profiles()
    # Only list profiles whose audio is still present on disk.
    voices = [
        {
            "id": p.get("id"),
            "name": p.get("name"),
            "type": p.get("type"),
            "created_at": p.get("created_at"),
            "description": p.get("description", ""),
            "duration_seconds": p.get("duration_seconds"),
        }
        for p in profiles
        if (VOICES_DIR / str(p.get("file") or f"{p.get('id')}.wav")).is_file()
    ]
    return {"voices": voices, "count": len(voices), "bundle": BUNDLE, "model_loaded": ENGINE.loaded}


@app.post("/tts/clone")
async def tts_clone(request: Request) -> Response:
    payload, upload_bytes, upload_mime = await _parse_payload(request)
    text = _clean_text(payload.get("text"), "text")
    voice_name = _clean_text(payload.get("voice_name"), "voice_name", required=False) or "My Voice"
    voice_name = voice_name[:80]
    if upload_bytes is not None:
        ref_bytes, ref_ext = upload_bytes, _guess_ext(upload_mime)
    else:
        ref_bytes, ref_ext = _decode_reference(payload.get("reference_audio"))

    with tempfile.TemporaryDirectory(prefix="velvet-clone-") as tmp:
        work = Path(tmp)
        ref_wav, duration, _ = _prepare_reference(ref_bytes, ref_ext, work)
        voice_id = _new_voice_id(voice_name)
        stored_ref = VOICES_DIR / f"{voice_id}.wav"
        shutil.copyfile(ref_wav, stored_ref)
        out_wav = work / "output.wav"
        try:
            _generate(text, ref_wav, out_wav)
        except HTTPException:
            raise
        except Exception as exc:
            log.exception("clone generation failed")
            raise HTTPException(status_code=500, detail=f"VelvetVoice generation failed: {exc}") from exc

        profiles = _read_profiles()
        profile = {
            "id": voice_id,
            "name": voice_name,
            "type": "cloned",
            "file": stored_ref.name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_seconds": round(duration, 2),
        }
        profiles.append(profile)
        _write_profiles(profiles)
        sr = _sample_rate_of(out_wav)
        return _audio_response(
            out_wav,
            payload=payload,
            reply_format=_reply_format(payload, request),
            voice_id=voice_id,
            voice_name=voice_name,
            voice_type="cloned",
            text=text,
            sample_rate=sr,
            extra={"reference_duration_seconds": round(duration, 2)},
        )


@app.post("/tts/design")
async def tts_design(request: Request) -> Response:
    payload, _, _ = await _parse_payload(request)
    text = _clean_text(payload.get("text"), "text")
    description = _clean_text(payload.get("description"), "description")
    voice_name = _clean_text(payload.get("voice_name"), "voice_name", required=False)
    if not voice_name:
        voice_name = "Designed: " + " ".join(description.split()[:6])
    voice_name = voice_name[:80]
    voice_id = _new_voice_id(voice_name)
    ref_wav = VOICES_DIR / f"{voice_id}.wav"
    out_dir = Path(tempfile.mkdtemp(prefix="velvet-design-"))
    out_wav = out_dir / "output.wav"
    try:
        velvet = ENGINE.get()
        with GEN_LOCK:
            log.info("Designing voice: %s", description[:120])
            velvet.generate_voice(description=description, save_path=str(ref_wav))
            velvet.gen(text, voice=str(ref_wav), output_path=str(out_wav))
    except Exception as exc:
        log.exception("design generation failed")
        if ref_wav.exists():
            ref_wav.unlink(missing_ok=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"VelvetVoice voice design failed: {exc}") from exc
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    profiles = _read_profiles()
    profiles.append({
        "id": voice_id,
        "name": voice_name,
        "type": "designed",
        "description": description,
        "file": ref_wav.name,
        "created_at": created_at,
    })
    _write_profiles(profiles)
    sr = _sample_rate_of(out_wav)
    resp = _audio_response(
        out_wav,
        payload=payload,
        reply_format=_reply_format(payload, request),
        voice_id=voice_id,
        voice_name=voice_name,
        voice_type="designed",
        text=text,
        sample_rate=sr,
        extra={"description": description},
    )
    shutil.rmtree(out_dir, ignore_errors=True)
    return resp


@app.post("/tts/speak")
async def tts_speak(request: Request) -> Response:
    payload, _, _ = await _parse_payload(request)
    text = _clean_text(payload.get("text"), "text")
    voice_id = _clean_text(payload.get("voice_id"), "voice_id")
    profiles = _read_profiles()
    profile = next((p for p in profiles if p.get("id") == voice_id), None)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Voice profile '{voice_id}' not found; clone or design it again")
    ref_path = _profile_path(profile)
    with tempfile.TemporaryDirectory(prefix="velvet-speak-") as tmp:
        out_wav = Path(tmp) / "output.wav"
        try:
            _generate(text, ref_path, out_wav)
        except HTTPException:
            raise
        except Exception as exc:
            log.exception("speak generation failed")
            raise HTTPException(status_code=500, detail=f"VelvetVoice generation failed: {exc}") from exc
        sr = _sample_rate_of(out_wav)
        return _audio_response(
            out_wav,
            payload=payload,
            reply_format=_reply_format(payload, request),
            voice_id=voice_id,
            voice_name=str(profile.get("name") or "Voice"),
            voice_type=str(profile.get("type") or "cloned"),
            text=text,
            sample_rate=sr,
        )


@app.delete("/voices/{voice_id}")
def delete_voice(voice_id: str) -> dict[str, Any]:
    profiles = _read_profiles()
    keep = [p for p in profiles if p.get("id") != voice_id]
    if len(keep) == len(profiles):
        raise HTTPException(status_code=404, detail="Voice profile not found")
    removed = next(p for p in profiles if p.get("id") == voice_id)
    try:
        (VOICES_DIR / Path(str(removed.get("file") or f"{voice_id}.wav")).name).unlink(missing_ok=True)
    except OSError:
        pass
    _write_profiles(keep)
    return {"deleted": voice_id}
