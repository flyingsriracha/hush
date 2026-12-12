"""DramaBox local HTTP worker (MPS). Contract: /health, /load, /unload, /generate, /chat on 127.0.0.1:7862.

/load {"components": "gemma"} loads only Gemma-3-12B (AI director, ~24 GB) without the DiT/VAE; no body = full stack.
/chat reuses the Gemma instance inside DramaBox's PromptEncoder when the full stack is loaded (it is a full
Gemma3ForConditionalGeneration with lm_head tied to embed_tokens), so Gemma is never loaded twice.
"""
import gc
import logging
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "repo" / "src"))

MODEL_DIR = Path(os.environ.get("DRAMABOX_MODEL_DIR", ROOT / "model"))
GEMMA_DIR = os.environ.get("GEMMA_DIR", str(ROOT / "gemma-3-12b-it"))
WATERMARK = os.environ.get("DRAMABOX_WATERMARK", "1") == "1"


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
_state = {"state": "idle", "error": None}
_server = None
_gemma = None  # standalone GemmaTextEncoder (gemma-only mode); None while the full stack owns Gemma
_load_lock = threading.Lock()
# ponytail: one global lock, generations are GPU-bound anyway. RLock + fixed order (_gen_lock, then _load_lock)
# everywhere, so /generate loading synchronously under it and the background /load can never deadlock.
_gen_lock = threading.RLock()


def health():
    loaded = ["full", "gemma"] if _server is not None else ["gemma"] if _gemma is not None else []
    mem = torch.mps.driver_allocated_memory() / 1e9 if torch.backends.mps.is_available() else None
    return {"ok": True, "state": _state["state"], "error": _state["error"], "loaded": loaded,
            "gpu_gb": round(mem, 2) if mem is not None else None}


def _free():
    gc.collect()
    torch.mps.empty_cache()


def _load_gemma():
    """Gemma-only: build just DramaBox's text encoder (same weights + tokenizer/processor ops)."""
    global _gemma
    with _load_lock:
        if _server is not None or _gemma is not None:
            return
        _state.update(state="loading", error=None)
        try:
            import inference_server  # noqa: F401  (puts repo/ltx2 on sys.path)
            from ltx_pipelines.utils.blocks import PromptEncoder
            t0 = time.time()
            pe = PromptEncoder(checkpoint_path=str(MODEL_DIR / "dramabox-audio-components.safetensors"),
                               gemma_root=GEMMA_DIR, dtype=torch.bfloat16, device=torch.device("mps"),
                               warm=False, use_bnb_4bit=False, audio_only=True)
            _gemma = pe._text_encoder_builder.build(device=torch.device("mps"), dtype=torch.bfloat16).eval()
            logging.info(f"worker: gemma-only loaded in {time.time() - t0:.1f}s")
            _state.update(state="ready", error=None)
        except Exception as e:
            logging.exception("worker: gemma load failed")
            _state.update(state="error", error=f"{type(e).__name__}: {e}")
            raise


def _text_encoder():
    if _server is not None:
        return _server._prompt_encoder._warm_text_encoder
    if _gemma is None:
        _load_gemma()
    return _gemma


def _load():
    global _server, _gemma
    with _load_lock:
        if _server is not None:
            return
        _gemma = None  # never hold Gemma twice: the full stack builds its own (warm) copy
        _free()
        _state.update(state="loading", error=None)
        try:
            from inference_server import TTSServer
            t0 = time.time()
            _server = TTSServer(
                checkpoint=str(MODEL_DIR / "dramabox-dit-v1.safetensors"),
                full_checkpoint=str(MODEL_DIR / "dramabox-audio-components.safetensors"),
                gemma_root=GEMMA_DIR,
                device="mps", dtype="bf16", compile_model=False, bnb_4bit=False,
            )
            logging.info(f"worker: models loaded in {time.time() - t0:.1f}s")
            _state.update(state="ready", error=None)
        except Exception as e:
            logging.exception("worker: load failed")
            _state.update(state="error", error=f"{type(e).__name__}: {e}")
            raise


class GenerateRequest(BaseModel):
    prompt: str
    output_path: str
    voice_ref: str | None = None
    cfg_scale: float = 2.5
    stg_scale: float = 1.5
    duration_multiplier: float = 1.1
    seed: int = 42
    gen_duration: float = 0.0
    steps: int | None = None  # Euler steps; None = 30 (repo patched, see '# steps:' in inference_server.py)


@app.get("/health")
def get_health():
    return health()


class LoadRequest(BaseModel):
    components: str = "full"  # "full" | "gemma"


@app.post("/load")
def post_load(req: LoadRequest | None = None):
    comp = (req or LoadRequest()).components
    if comp not in ("full", "gemma"):
        raise HTTPException(400, "components must be 'full' or 'gemma'")
    if _state["state"] != "loading" and (_server is None if comp == "full" else _server is None and _gemma is None):
        _state["state"] = "loading"
        threading.Thread(target=lambda: _safe(_locked(_load if comp == "full" else _load_gemma)), daemon=True).start()
    return health()


def _locked(fn):
    """Background loads take _gen_lock too, so a full-stack load never overlaps a gemma-only /chat."""
    def run():
        with _gen_lock:
            fn()
    return run


def _safe(fn):
    try:
        fn()
    except Exception:
        pass  # already recorded in _state


@app.post("/unload")
def post_unload():
    global _server, _gemma
    with _gen_lock, _load_lock:
        _server = _gemma = None
        _free()
        _state.update(state="idle", error=None)
    return health()


class ChatRequest(BaseModel):
    messages: list[dict]
    max_new_tokens: int = 1024
    temperature: float = 0.7
    json: bool = False
    seed: int | None = None


@app.post("/chat")
def post_chat(req: ChatRequest):
    msgs = [dict(m) for m in req.messages]
    if req.json and msgs and msgs[-1].get("role") == "user":
        msgs[-1]["content"] += "\n\nReply with ONE valid JSON object only. No markdown, no prose."
    try:
        with _gen_lock:
            te = _text_encoder()
            tok = te.processor.tokenizer
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(te.model.device)
            if req.seed is not None:
                torch.manual_seed(req.seed)
            t0 = time.time()
            with torch.inference_mode():
                out = te.model.generate(**enc, max_new_tokens=req.max_new_tokens, do_sample=req.temperature > 0,
                                        temperature=req.temperature if req.temperature > 0 else None, top_p=0.95)
            gen = out[0][enc["input_ids"].shape[1]:]
            elapsed = time.time() - t0
            text = tok.decode(gen, skip_special_tokens=True).strip()
        if req.json:
            a, b = text.find("{"), text.rfind("}")
            text = text[a:b + 1] if a >= 0 and b > a else text
        return {"text": text, "elapsed": elapsed, "tokens": int(gen.shape[0]),
                "tok_per_s": round(gen.shape[0] / max(elapsed, 1e-6), 2),
                "source": "dramabox-encoder" if _server is not None else "gemma-only"}
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("worker: chat failed")
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.post("/generate")
def post_generate(req: GenerateRequest):
    req.output_path = allowed_path(req.output_path, wav=True)
    if req.voice_ref:
        req.voice_ref = allowed_path(req.voice_ref)
    if req.voice_ref and not os.path.isfile(req.voice_ref):
        raise HTTPException(500, f"voice_ref not found: {req.voice_ref}")
    try:
        with _gen_lock:
            if _server is None:
                _load()  # drops a gemma-only instance first
            t0 = time.time()
            os.makedirs(os.path.dirname(req.output_path), exist_ok=True)
            _server.generate_to_file(
                req.prompt, req.output_path, watermark=WATERMARK,
                voice_ref=req.voice_ref, cfg_scale=req.cfg_scale, stg_scale=req.stg_scale,
                duration_multiplier=req.duration_multiplier, seed=req.seed,
                gen_duration=req.gen_duration, denoise_ref=False, steps=req.steps or 30,
            )
            elapsed = time.time() - t0
        import soundfile as sf
        info = sf.info(req.output_path)
        return {"output_path": req.output_path, "duration": info.frames / info.samplerate, "elapsed": elapsed}
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("worker: generate failed")
        raise HTTPException(500, f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("DRAMABOX_PORT", "7862")))
