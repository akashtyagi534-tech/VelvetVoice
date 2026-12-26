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
import gc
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
from starlette.concurrency import run_in_threadpool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("velvetvoice")

BUNDLE = os.getenv("VELVET_BUNDLE", "mini")
DEVICE = os.getenv("VELVET_DEVICE", "cpu")
CODEC = os.getenv("VELVET_CODEC", "24k")
LOAD_MODE = os.getenv("VELVET_LOAD_MODE", "tts")
CPU_THREADS = int(os.getenv("VELVET_CPU_THREADS", "2"))
FLOW_GAIN = float(os.getenv("VELVET_FLOW_GAIN", "1.1"))
MAX_CLONE_SECONDS = max(3.0, min(15.0, float(os.getenv("VELVET_MAX_CLONE_SECONDS", "5"))))
CACHE_DIR = os.getenv("VELVET_CACHE_DIR", str(Path.cwd() / "velvet_models"))
VOICES_DIR = Path(os.getenv("VOICES_DIR", str(Path.cwd() / "data" / "voices")))
PROFILES_FILE = VOICES_DIR / "profiles.json"

MIN_REF_SECONDS = 3.0
MAX_REF_SECONDS = 180.0
MAX_TEXT_CHARS = 2000
MAX_REF_BYTES = 30 * 1024 * 1024
# Raw JSON/base64 uploads sit in RAM as body + decoded copy, so keep them small.
# Mobile now sends multipart/form-data (streamed straight to a temp file).
MAX_JSON_BODY_BYTES = 12 * 1024 * 1024
MAX_JSON_REF_BYTES = 8 * 1024 * 1024
MAX_MULTIPART_BYTES = MAX_REF_BYTES + 2 * 1024 * 1024
UPLOAD_CHUNK = 512 * 1024
MODEL_WARMING_MSG = "VelvetVoice model is warming up — retry in a few seconds"
MODEL_BUSY_MSG = "VelvetVoice is busy generating another voice — retry in a few seconds"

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
                "Loading VelvetVoice load_mode=%s bundle=%s codec=%s device=%s threads=%s cache=%s",
                LOAD_MODE, BUNDLE, CODEC, DEVICE, CPU_THREADS, CACHE_DIR,
            )
            # Default load_mode="tts" skips both the llama.cpp normalizer and the
            # voice_generator tensors (references.pt + transforms.pt) so cloning
            # fits safely inside Render free tier (512 MiB RAM).
            self._model = VelvetVoice(
                load_mode=LOAD_MODE,
                bundle=BUNDLE,
                codec=CODEC,
                device=DEVICE,
                cpu_threads=CPU_THREADS,
                flow_gain=FLOW_GAIN,
                cache_dir=CACHE_DIR,
            )
            gc.collect()
            self._load_error = None
            log.info("VelvetVoice ready in %.1fs", time.time() - started)
            return self._model


ENGINE = VelvetEngine()
GEN_LOCK = threading.Lock()  # one generation at a time keeps CPU/RAM bounded
PROFILES_LOCK = threading.RLock()


def _require_engine_ready() -> None:
    """Fail fast with a JSON 503 while the model is warming up or busy."""
    if ENGINE.loaded:
        return
    if ENGINE.load_error:
        raise HTTPException(
            status_code=503,
            detail=f"VelvetVoice model failed to load: {ENGINE.load_error[:180]}",
            headers={"Retry-After": "10"},
        )
    raise HTTPException(status_code=503, detail=MODEL_WARMING_MSG, headers={"Retry-After": "5"})


def _acquire_generation_slot() -> None:
    """Reject overlapping heavy generations instead of queueing RAM-heavy work."""
    _require_engine_ready()
    if not GEN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=503, detail=MODEL_BUSY_MSG, headers={"Retry-After": "5"})


def _generate_locked(text: str, voice_source: str | Path, out_path: Path) -> None:
    """Run one generation with tight memory hygiene; caller must hold GEN_LOCK."""
    import torch

    velvet = ENGINE.get()
    gc.collect()
    try:
        with torch.inference_mode():
            result = velvet.gen(text, voice=str(voice_source), output_path=str(out_path))
    finally:
        gc.collect()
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
    with PROFILES_LOCK:
        if not PROFILES_FILE.exists():
            return []
        try:
            data = json.loads(PROFILES_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            log.warning("profiles.json was unreadable; resetting profile index")
            return []


def _write_profiles(profiles: list[dict[str, Any]]) -> None:
    with PROFILES_LOCK:
        VOICES_DIR.mkdir(parents=True, exist_ok=True)
        tmp = PROFILES_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, PROFILES_FILE)


def _append_profile(profile: dict[str, Any]) -> None:
    with PROFILES_LOCK:
        profiles = _read_profiles()
        profiles.append(profile)
        _write_profiles(profiles)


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
_KNOWN_AUDIO_EXTS = {"wav", "mp3", "m4a", "mp4", "aac", "webm", "ogg", "oga", "opus", "flac"}


def _content_length(request: Request) -> int | None:
    raw = request.headers.get("content-length")
    if raw and raw.isdigit():
        return int(raw)
    return None


async def _parse_payload(request: Request, workdir: Path) -> tuple[dict[str, Any], Path | None, str | None]:
    """Return (fields, uploaded_file_path, uploaded_ext) from JSON or multipart.

    Multipart file uploads are streamed chunk-by-chunk from the spooled upload
    to a temp file so a large clip never sits in RAM (Render free = 512 MiB).
    JSON/base64 bodies are capped tightly and streamed to a temp file too.
    """
    ctype = (request.headers.get("content-type") or "").lower()
    if ctype.startswith("multipart/form-data") or ctype.startswith("application/x-www-form-urlencoded"):
        length = _content_length(request)
        if length is not None and length > MAX_MULTIPART_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Upload is too large (max 30 MB reference audio)",
            )
        try:
            form = await request.form()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse form upload: {exc}") from exc
        fields: dict[str, Any] = {}
        try:
            for key in form.keys():
                value = form.get(key)
                if hasattr(value, "read"):
                    continue
                fields[key] = value
            upload = form.get("reference_audio") or form.get("file") or form.get("audio")
            if upload is None or not hasattr(upload, "read"):
                return fields, None, None
            mime = getattr(upload, "content_type", None) or ""
            ext = _guess_ext(mime)
            filename = getattr(upload, "filename", "") or ""
            if filename and "." in filename:
                fext = filename.rsplit(".", 1)[-1].lower()
                if fext in _KNOWN_AUDIO_EXTS and (
                    ext == "wav" or mime in ("", "application/octet-stream")
                ):
                    ext = fext
            dest = workdir / f"reference_in.{ext}"
            total = 0
            src = getattr(upload, "file", upload)
            try:
                src.seek(0)
            except Exception:
                pass
            with open(dest, "wb") as out:
                while True:
                    chunk = await run_in_threadpool(src.read, UPLOAD_CHUNK)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_REF_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="reference_audio is too large (max 30 MB)",
                        )
                    await run_in_threadpool(out.write, chunk)
            if total < 256:
                raise HTTPException(status_code=400, detail="reference_audio is empty or too small")
            return fields, dest, ext
        finally:
            try:
                await form.close()
            except Exception:
                pass

    length = _content_length(request)
    if length is not None and length > MAX_JSON_BODY_BYTES:
        raise HTTPException(
            status_code=413,
            detail="JSON upload too large — send reference_audio as multipart/form-data (max 30 MB)",
        )
    try:
        raw_body = await request.body()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read request body") from exc
    if len(raw_body) > MAX_JSON_BODY_BYTES:
        raise HTTPException(
            status_code=413,
            detail="JSON upload too large — send reference_audio as multipart/form-data (max 30 MB)",
        )
    try:
        body = json.loads(raw_body)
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


def _decode_reference_to_file(value: Any, workdir: Path) -> tuple[Path, str]:
    """Download or decode a JSON/URL reference into a temp file (bounded memory)."""
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(status_code=422, detail="'reference_audio' is required (multipart file, base64, data URL or http URL)")
    raw = value.strip()
    if raw.startswith(("http://", "https://")):
        mime = ""
        dest = workdir / "reference_url.audio"
        try:
            with urllib.request.urlopen(raw, timeout=30) as resp:  # noqa: S310 - user-supplied reference
                mime = resp.headers.get("Content-Type", "") or ""
                ext = _guess_ext(mime)
                dest = workdir / f"reference_in.{ext}"
                total = 0
                with open(dest, "wb") as out:
                    while True:
                        chunk = resp.read(UPLOAD_CHUNK)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_REF_BYTES:
                            raise HTTPException(status_code=413, detail="reference_audio is too large (max 30 MB)")
                        out.write(chunk)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not download reference_audio: {exc}") from exc
        if dest.stat().st_size < 256:
            raise HTTPException(status_code=400, detail="reference_audio is empty or too small")
        return dest, _guess_ext(mime)

    mime = ""
    if raw.startswith("data:"):
        header, _, payload = raw.partition(",")
        mime = header[5:].split(";")[0]
        raw = payload
    clean = re.sub(r"\s+", "", raw)
    # Tolerate URL-safe base64 and missing padding from browser encoders.
    clean = clean.replace("-", "+").replace("_", "/")
    clean += "=" * (-len(clean) % 4)
    if len(clean) > ((MAX_JSON_REF_BYTES + 2) // 3) * 4 + 16:
        raise HTTPException(
            status_code=413,
            detail="JSON base64 reference is too large (max 8 MB) — upload as multipart/form-data for clips up to 30 MB",
        )
    try:
        data = base64.b64decode(clean, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="reference_audio is not valid base64") from exc
    if len(data) < 256:
        raise HTTPException(status_code=400, detail="reference_audio is empty or too small")
    if len(data) > MAX_JSON_REF_BYTES:
        raise HTTPException(
            status_code=413,
            detail="JSON base64 reference is too large (max 8 MB) — upload as multipart/form-data for clips up to 30 MB",
        )
    ext = _guess_ext(mime)
    dest = workdir / f"reference_in.{ext}"
    dest.write_bytes(data)
    return dest, ext


def _run(cmd: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)


def _probe_duration(path: Path) -> float:
    proc = _run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        timeout=60,
    )
    if proc.returncode != 0:
        raise HTTPException(status_code=400, detail="Could not read reference audio; upload WAV, MP3, M4A, WebM, OGG or FLAC")
    try:
        return float(proc.stdout.decode().strip().splitlines()[0])
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not determine reference audio duration") from exc


def _prepare_reference(src: Path, ext: str, workdir: Path) -> tuple[Path, float, int]:
    """Convert an uploaded reference file to mono 24 kHz PCM16 WAV and validate duration."""
    ext = re.sub(r"[^a-z0-9]", "", (ext or "wav").lower()) or "wav"
    if src.suffix.lower() != f".{ext}":
        normalized = workdir / f"reference_src.{ext}"
        shutil.copyfile(src, normalized)
        src = normalized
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
         "-t", f"{MAX_CLONE_SECONDS:g}",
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
        "X-Voice-Id", "X-Voice-Name", "X-Voice-Type", "X-Audio-Sample-Rate", "Retry-After",
    ],
)


@app.exception_handler(MemoryError)
async def memory_error_handler(request: Request, exc: MemoryError) -> JSONResponse:
    log.error("Out of memory while handling %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=503,
        content={"detail": "VelvetVoice is low on memory right now — retry in a few seconds."},
        headers={"Retry-After": "8"},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "VelvetVoice server error — retry in a few seconds."},
        headers={"Retry-After": "5"},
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
    with tempfile.TemporaryDirectory(prefix="velvet-clone-") as tmp:
        work = Path(tmp)
        payload, upload_path, upload_ext = await _parse_payload(request, work)
        text = _clean_text(payload.get("text"), "text")
        voice_name = _clean_text(payload.get("voice_name"), "voice_name", required=False) or "My Voice"
        voice_name = voice_name[:80]
        if upload_path is not None:
            ref_src, ref_ext = upload_path, upload_ext or _guess_ext("")
        else:
            ref_src, ref_ext = await run_in_threadpool(_decode_reference_to_file, payload.get("reference_audio"), work)

        try:
            ref_wav, duration, _ = await run_in_threadpool(_prepare_reference, ref_src, ref_ext, work)
        except HTTPException:
            raise
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=504, detail="Reference audio conversion timed out — try a shorter clip") from exc

        _acquire_generation_slot()
        out_wav = work / "output.wav"
        try:
            await run_in_threadpool(_generate_locked, text, ref_wav, out_wav)
        except HTTPException:
            raise
        except MemoryError as exc:
            log.exception("clone generation ran out of memory")
            raise HTTPException(
                status_code=503,
                detail="VelvetVoice is low on memory right now — retry in a few seconds.",
                headers={"Retry-After": "8"},
            ) from exc
        except Exception as exc:
            log.exception("clone generation failed")
            raise HTTPException(status_code=500, detail=f"VelvetVoice generation failed: {exc}") from exc
        finally:
            if GEN_LOCK.locked():
                try:
                    GEN_LOCK.release()
                except RuntimeError:
                    pass

        voice_id = _new_voice_id(voice_name)
        stored_ref = VOICES_DIR / f"{voice_id}.wav"
        await run_in_threadpool(shutil.copyfile, ref_wav, stored_ref)
        profile = {
            "id": voice_id,
            "name": voice_name,
            "type": "cloned",
            "file": stored_ref.name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_seconds": round(duration, 2),
        }
        _append_profile(profile)
        sr = _sample_rate_of(out_wav)
        return await run_in_threadpool(
            _audio_response,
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


def _generate_design_locked(description: str, text: str, ref_wav: Path, out_wav: Path) -> None:
    import torch

    velvet = ENGINE.get()
    if getattr(velvet, "voices", None) is None:
        raise HTTPException(
            status_code=503,
            detail="Voice design is disabled on low-RAM mode (set VELVET_LOAD_MODE=voice_gen on a higher-RAM plan).",
        )
    log.info("Designing voice: %s", description[:120])
    gc.collect()
    try:
        with torch.inference_mode():
            velvet.generate_voice(description=description, save_path=str(ref_wav))
            velvet.gen(text, voice=str(ref_wav), output_path=str(out_wav))
    finally:
        gc.collect()


@app.post("/tts/design")
async def tts_design(request: Request) -> Response:
    req_dir = Path(tempfile.mkdtemp(prefix="velvet-req-"))
    try:
        payload, _, _ = await _parse_payload(request, req_dir)
    finally:
        shutil.rmtree(req_dir, ignore_errors=True)
    text = _clean_text(payload.get("text"), "text")
    description = _clean_text(payload.get("description"), "description")
    voice_name = _clean_text(payload.get("voice_name"), "voice_name", required=False)
    if not voice_name:
        voice_name = "Designed: " + " ".join(description.split()[:6])
    voice_name = voice_name[:80]
    _acquire_generation_slot()
    voice_id = _new_voice_id(voice_name)
    ref_wav = VOICES_DIR / f"{voice_id}.wav"
    out_dir = Path(tempfile.mkdtemp(prefix="velvet-design-"))
    out_wav = out_dir / "output.wav"
    try:
        await run_in_threadpool(_generate_design_locked, description, text, ref_wav, out_wav)
    except HTTPException:
        if ref_wav.exists():
            ref_wav.unlink(missing_ok=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    except MemoryError as exc:
        log.exception("design generation ran out of memory")
        if ref_wav.exists():
            ref_wav.unlink(missing_ok=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        raise HTTPException(
            status_code=503,
            detail="VelvetVoice is low on memory right now — retry in a few seconds.",
            headers={"Retry-After": "8"},
        ) from exc
    except Exception as exc:
        log.exception("design generation failed")
        if ref_wav.exists():
            ref_wav.unlink(missing_ok=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"VelvetVoice voice design failed: {exc}") from exc
    finally:
        if GEN_LOCK.locked():
            try:
                GEN_LOCK.release()
            except RuntimeError:
                pass
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _append_profile({
        "id": voice_id,
        "name": voice_name,
        "type": "designed",
        "description": description,
        "file": ref_wav.name,
        "created_at": created_at,
    })
    sr = _sample_rate_of(out_wav)
    try:
        return await run_in_threadpool(
            _audio_response,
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
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


@app.post("/tts/speak")
async def tts_speak(request: Request) -> Response:
    req_dir = Path(tempfile.mkdtemp(prefix="velvet-req-"))
    try:
        payload, _, _ = await _parse_payload(request, req_dir)
    finally:
        shutil.rmtree(req_dir, ignore_errors=True)
    text = _clean_text(payload.get("text"), "text")
    voice_id = _clean_text(payload.get("voice_id"), "voice_id")
    profiles = _read_profiles()
    profile = next((p for p in profiles if p.get("id") == voice_id), None)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Voice profile '{voice_id}' not found; clone or design it again")
    ref_path = _profile_path(profile)
    _acquire_generation_slot()
    with tempfile.TemporaryDirectory(prefix="velvet-speak-") as tmp:
        out_wav = Path(tmp) / "output.wav"
        try:
            await run_in_threadpool(_generate_locked, text, ref_path, out_wav)
        except MemoryError as exc:
            log.exception("speak generation ran out of memory")
            raise HTTPException(
                status_code=503,
                detail="VelvetVoice is low on memory right now — retry in a few seconds.",
                headers={"Retry-After": "8"},
            ) from exc
        except Exception as exc:
            log.exception("speak generation failed")
            raise HTTPException(status_code=500, detail=f"VelvetVoice generation failed: {exc}") from exc
        finally:
            if GEN_LOCK.locked():
                try:
                    GEN_LOCK.release()
                except RuntimeError:
                    pass
        sr = _sample_rate_of(out_wav)
        return await run_in_threadpool(
            _audio_response,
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
