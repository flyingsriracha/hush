"""Shared request guards for the local model workers (Qwen3TTS, DreamBox): path allow-list, Host check, no browsers."""
import os
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

TTS = Path(__file__).resolve().parent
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


def guard(app):
    """Install the Host check, then the Origin check (added last = runs first, before any body is read)."""
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])  # DNS rebinding

    @app.middleware("http")
    async def no_browsers(request, call_next):
        # Only the harness (server-side, no Origin header) may call workers; browsers always send Origin on POST.
        if request.headers.get("origin") is not None:
            return JSONResponse({"detail": "browser requests not allowed"}, status_code=403)
        return await call_next(request)
    return app
