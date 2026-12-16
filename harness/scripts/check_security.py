"""Live probes for DNS-rebinding / CSRF / path guards. Needs the harness (:7860) and Qwen3 worker (:7863) running;
the DramaBox worker (:7862) is probed only when it is listening.
Run with .venv/bin/python scripts/check_security.py (HUSH_URL, QWEN3_URL, DRAMABOX_URL override the addresses)."""
import os
from pathlib import Path

import httpx

H = os.environ.get("HUSH_URL", "http://127.0.0.1:7860")
Q = os.environ.get("QWEN3_URL", "http://127.0.0.1:7863")
D = os.environ.get("DRAMABOX_URL", "http://127.0.0.1:7862")
ROOT = Path(__file__).resolve().parent.parent
OK_WAV = str(ROOT / "outputs" / "_security_probe.wav")  # inside the allowed roots; never written (request is refused)

# must FAIL
assert httpx.get(f"{H}/api/projects", headers={"Host": "evil.example"}).status_code == 400
assert httpx.get(f"{Q}/health", headers={"Host": "evil.example"}).status_code == 400
assert httpx.post(f"{H}/api/jobs/x/cancel", headers={"Origin": "http://evil.example"}).status_code == 403
assert httpx.post(f"{H}/api/jobs/x/cancel").status_code == 403                    # no X-Voice-Studio, no Origin
assert httpx.post(f"{H}/api/split", json={"text": "a"}).status_code == 403
for path in ("/api/projects/zz-fix-none/export.wav", "/api/projects/zz-fix-none/export.srt",
             "/api/projects/zz-fix-none/preview", "/api/projects/zz-fix-none/loudness", "/api/download?src=x"):
    assert httpx.get(H + path, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403, path
clone = {"text": "hi", "ref_audio": str(ROOT / "data" / "none.wav"), "ref_text": "hi"}
assert httpx.post(f"{Q}/clone", json={**clone, "output_path": "/tmp/x.wav"}).status_code == 400
assert httpx.post(f"{Q}/clone", json={**clone, "ref_audio": "/etc/hosts", "output_path": OK_WAV}).status_code == 400
r = httpx.post(f"{Q}/clone", json={**clone, "output_path": OK_WAV[:-4] + ".txt"})  # allowed dir, wrong suffix
assert r.status_code == 400 and "path not allowed" in r.text, r.text  # else 500 "ref_audio not found"
# Browser requests (any Origin) are refused before the body is read. The body would be refused anyway (path outside
# the allowed roots), so a worker without the Origin guard answers 400 here and never loads a model.
evil = {"Origin": "http://evil.example"}
assert httpx.post(f"{Q}/clone", json={**clone, "output_path": "/tmp/x.wav"}, headers=evil).status_code == 403
try:
    r = httpx.post(f"{D}/generate", json={"prompt": "hi", "output_path": "/tmp/x.wav"}, headers=evil)
    assert r.status_code == 403, r.text
except httpx.ConnectError:
    print(f"DramaBox worker not listening at {D}: skipped its probe")
assert not Path(OK_WAV).exists()

# must still WORK: the UI's own request shape (same origin + X-Voice-Studio header)
r = httpx.post(f"{H}/api/split", json={"text": "a\nb"},
               headers={"Origin": H, "X-Voice-Studio": "1"})
assert r.status_code == 200 and r.json() == {"parts": ["a", "b"]}, r.text
assert httpx.get(f"{H}/api/projects").status_code == 200
assert httpx.get(f"{H}/api/projects", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200  # read-only GET
for site in ("same-origin", "same-site", "none", None):   # side-effect GETs from our own page / address bar still pass
    r = httpx.get(f"{H}/api/projects/zz-fix-none/export.srt", headers={"Sec-Fetch-Site": site} if site else {})
    assert r.status_code == 404, (site, r.status_code)    # reaches the route (no such project), not refused
print("security checks ok")
