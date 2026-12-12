"""Qwen3-TTS local HTTP worker (MLX, Apple GPU). Contract: /health, /load, /unload, /design, /clone on 127.0.0.1:7863.

/design: VoiceDesign model, voice from a free-text description (`instruct`).
/clone:  Base model, in-context clone from ref_audio + exact ref_text transcript.
/transcribe: mlx-whisper (large-v3-turbo) transcript of a wav, for take quality checks.
POST /load and /unload take an optional {"model": "design"|"clone"}; no body = both.
"""
import gc
import logging
import os
import re
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

MODELS = {
    "design": os.environ.get("QWEN3_DESIGN_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"),
    "clone": os.environ.get("QWEN3_CLONE_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"),
}
WHISPER = os.environ.get("QWEN3_WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
CHUNK_CHARS = int(os.environ.get("QWEN3_CHUNK_CHARS", "0"))  # 0 = no chunking (see README for the 90 s test)
GAP_S = 0.15


TTS = Path(__file__).resolve().parent.parent
ALLOWED_ROOTS = [Path(p).resolve() for p in os.environ.get("VS_ALLOWED_ROOTS", os.pathsep.join(map(str, (
    TTS / "harness" / "data", TTS / "harness" / "outputs", TTS / "DreamBox" / "repo" / "assets",
    TTS / "Qwen3TTS" / "samples")))).split(os.pathsep) if p]


def allowed_path(p, wav=False):
    """Resolve p; 400 unless it lies under ALLOWED_ROOTS (and ends in .wav when wav=True)."""
    try:
        r = Path(p).resolve()
    except (ValueError, OSError):  # NUL bytes etc.
        raise HTTPException(400, "path not allowed")
    if not any(r.is_relative_to(root) for root in ALLOWED_ROOTS) or (wav and r.suffix.lower() != ".wav"):
        raise HTTPException(400, f"path not allowed: {p}")
    return str(r)

app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])  # DNS rebinding


@app.middleware("http")
async def no_browsers(request, call_next):
    # Only the harness (server-side, no Origin header) may call workers; browsers always send Origin on POST.
    if request.headers.get("origin") is not None:
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": "browser requests not allowed"}, status_code=403)
    return await call_next(request)
_models = {}
_state = {"state": "idle", "error": None}
_lock = threading.Lock()  # ponytail: one global lock, generations are GPU-bound anyway


def health():
    return {"ok": True, "state": _state["state"], "error": _state["error"], "loaded": sorted(_models)}


def _get(kind):
    if kind not in _models:
        from mlx_audio.tts.utils import load_model
        _state.update(state="loading", error=None)
        try:
            t0 = time.time()
            _models[kind] = load_model(MODELS[kind])
            logging.info(f"worker: {kind} model loaded in {time.time() - t0:.1f}s")
        except Exception as e:
            _state.update(state="error", error=f"{type(e).__name__}: {e}")
            raise
    _state.update(state="ready", error=None)
    return _models[kind]


def chunks(text, n):
    """Split on sentence boundaries into pieces of at most ~n chars (a lone long sentence stays whole)."""
    if not n or len(text) <= n:
        return [text]
    out, cur = [], ""
    for s in re.split(r"(?<=[.!?…])\s+", text.strip()):
        if cur and len(cur) + 1 + len(s) > n:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    return out + [cur] if cur else out


class Sampling(BaseModel):
    output_path: str
    seed: int | None = None
    temperature: float | None = None  # model default 0.9
    top_k: int | None = None  # 50
    top_p: float | None = None  # 1.0
    repetition_penalty: float | None = None  # 1.05 (clone forces >= 1.5 inside mlx-audio)
    max_tokens: int | None = None  # 8192 per chunk (12 tokens = 1 s)


class DesignRequest(Sampling):
    text: str
    instruct: str
    language: str = "English"


class CloneRequest(Sampling):
    text: str
    ref_audio: str
    ref_text: str
    language: str = "English"


def _run(kind, req, call):
    req.output_path = allowed_path(req.output_path, wav=True)
    if not req.text.strip():
        raise HTTPException(500, "text is empty")
    kw = {k: getattr(req, k) for k in ("temperature", "top_k", "top_p", "repetition_penalty", "max_tokens")
          if getattr(req, k) is not None}
    try:
        with _lock:
            m = _get(kind)
            if req.seed is not None:
                mx.random.seed(int(req.seed))
            t0 = time.time()
            parts, sr = [], 24000
            for i, piece in enumerate(chunks(req.text.strip(), CHUNK_CHARS)):
                rs = list(call(m, piece, kw))
                sr = rs[0].sample_rate
                if i:
                    parts.append(np.zeros(int(sr * GAP_S), dtype=np.float32))
                parts += [np.asarray(r.audio, dtype=np.float32) for r in rs]
            audio = np.concatenate(parts)
            elapsed = time.time() - t0
            mx.clear_cache()
        os.makedirs(os.path.dirname(req.output_path), exist_ok=True)
        sf.write(req.output_path, audio, sr, subtype="PCM_16")
        return {"output_path": req.output_path, "duration": len(audio) / sr, "elapsed": elapsed, "sample_rate": sr}
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("worker: generate failed")
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.get("/health")
def get_health():
    return health()


class Which(BaseModel):
    model: str | None = None


def _which(body):
    m = (body or Which()).model
    if m not in (None, *MODELS):
        raise HTTPException(400, f"unknown model {m!r}; use one of {list(MODELS)}")
    return [m] if m else list(MODELS)


@app.post("/load")
def post_load(body: Which | None = None):
    kinds = _which(body)

    def load():
        with _lock:
            for k in kinds:
                try:
                    _get(k)
                except Exception:
                    pass  # recorded in _state
    _state.update(state="loading", error=None)
    threading.Thread(target=load, daemon=True).start()
    return health()


@app.post("/unload")
def post_unload(body: Which | None = None):
    with _lock:
        for k in _which(body):
            _models.pop(k, None)
        gc.collect()
        mx.clear_cache()
        _state.update(state="ready" if _models else "idle", error=None)
    return health()


class TranscribeRequest(BaseModel):
    path: str
    language: str = "en"
    words: bool = False  # Hush: word timings for captions


@app.post("/transcribe")
def post_transcribe(req: TranscribeRequest):
    req.path = allowed_path(req.path)
    if not os.path.isfile(req.path):
        raise HTTPException(500, f"audio not found: {req.path}")
    import mlx_whisper
    with _lock:
        t0 = time.time()
        r = mlx_whisper.transcribe(req.path, path_or_hf_repo=WHISPER, language=req.language,
                                   condition_on_previous_text=False, word_timestamps=req.words)
    out = {"text": r["text"].strip(), "elapsed": time.time() - t0}
    if req.words:
        out["words"] = [[w["word"].strip(), round(w["start"], 3), round(w["end"], 3)]
                        for seg in r.get("segments", []) for w in seg.get("words", [])]
    return out


@app.post("/design")
def post_design(req: DesignRequest):
    if not req.instruct.strip():
        raise HTTPException(500, "instruct (voice description) is empty")
    return _run("design", req, lambda m, t, kw: m.generate_voice_design(
        text=t, language=req.language, instruct=req.instruct.strip(), **kw))


@app.post("/clone")
def post_clone(req: CloneRequest):
    req.output_path = allowed_path(req.output_path, wav=True)
    req.ref_audio = allowed_path(req.ref_audio)
    if not os.path.isfile(req.ref_audio):
        raise HTTPException(500, f"ref_audio not found: {req.ref_audio}")
    if not req.ref_text.strip():
        raise HTTPException(500, "ref_text (exact transcript of ref_audio) is required")
    return _run("clone", req, lambda m, t, kw: m.generate(
        text=t, ref_audio=req.ref_audio, ref_text=req.ref_text.strip(), lang_code=req.language,
        split_pattern="", **kw))


if __name__ == "__main__":
    assert chunks("A b. C d! E f?", 6) == ["A b.", "C d!", "E f?"] and chunks("short", 0) == ["short"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("QWEN3_PORT", "7863")))
