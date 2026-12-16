"""Self-check (no models) for the audit fixes: two-tab save protection (rev), Teach-a-word save after the learn run
was cleared, a take that finishes after its line was deleted, video without a duration, fingerprints over [[TERM|say]]
+ the one-time restamp, zip export keeps <id>_full.wav, MP3 downloads cleaned up. Runs on a temp data dir.
Run with .venv/bin/python scripts/check_audit.py"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
T0 = Path(tempfile.mkdtemp())  # before `import server`: importing it opens (and migrates) the data dir
os.environ["HUSH_DATA_DIR"], os.environ["HUSH_OUTPUTS_DIR"] = str(T0 / "data"), str(T0 / "outputs")
import server as S  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

assert S.DB_PATH.is_relative_to(T0.resolve())
api = TestClient(S.app, base_url="http://127.0.0.1", headers={"X-Voice-Studio": "1"})  # no `with`: lifespan stays off
tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(S.SR) / S.SR)).astype(np.float32)


def new_project(name, passage="One.\n\nTwo."):
    r = api.post("/api/projects", json={"name": name, "passage": passage})
    assert r.status_code == 200, r.text
    return r.json()


# --- A. rev: a stale tab gets 409, a save bumps rev, no rev is accepted, server-internal writes never bump
pr = new_project("zz rev")
pid = pr["id"]
assert pr["rev"] == 0 and api.get(f"/api/projects/{pid}").json()["rev"] == 0
r = api.put(f"/api/projects/{pid}", json={"rev": 0, "clips": pr["clips"]})
assert r.status_code == 200 and r.json()["rev"] == 1, r.text
r = api.put(f"/api/projects/{pid}", json={"rev": 0, "clips": pr["clips"][:1]})          # the older tab
assert r.status_code == 409 and r.json()["detail"] == "This project was changed in another tab. Reload to see the latest version."
assert len(api.get(f"/api/projects/{pid}").json()["clips"]) == 2                          # nothing deleted
r = api.put(f"/api/projects/{pid}", json={"clips": pr["clips"]})                          # no rev: accepted, bumped
assert r.status_code == 200 and r.json()["rev"] == 2
r = api.patch(f"/api/projects/{pid}", json={"name": "zz rev 2"})
assert r.status_code == 200 and r.json()["rev"] == 3
held = S.get_project(pid)                                                                   # a job read it at rev 3 ...
S.put_project(S.get_project(pid))
assert S.get_project(pid)["rev"] == 3                                                       # internal write: no bump
assert api.put(f"/api/projects/{pid}", json={"rev": 3, "clips": pr["clips"]}).json()["rev"] == 4
S.put_project(held)                                                                         # ... and writes after a save
assert S.get_project(pid)["rev"] == 4                                                       # stored rev kept
S.dbx("INSERT INTO projects(id, name, created, updated, data) VALUES('zz-old', 'old', 1, 1, '{}')")
assert api.get("/api/projects/zz-old").json()["rev"] == 0                                   # stored without rev = 0

# --- B. Teach a word: Save after "Clear finished" removed the learn run keeps the chosen spellings
jid = "c1eared0run1"
S.write_wav(S.TMP / f"lex_{jid}_sample.wav", tone[: S.SR // 2])
r = api.post("/api/lexicon", json={"word": "Zorpex", "spoken": {"qwen3": "ZOR-pex"}, "learn_job": jid})
assert r.status_code == 200 and r.json()["spoken"]["qwen3"] == "ZOR-pex", r.text
assert api.post("/api/lexicon", json={"word": "  ", "learn_job": jid}).status_code == 400   # still validated
q = S.submit("learn", {}, "learn")                                                          # a run that isn't done yet
S.write_wav(S.TMP / f"lex_{q['id']}_sample.wav", tone[: S.SR // 2])
assert api.post("/api/lexicon", json={"word": "Zorpy", "learn_job": q["id"]}).status_code == 400

# --- C. a take that finishes after its line was deleted is kept; undoing the delete shows it
HOOK = []


def fake_render(spec, text, out, job=None, lex=None):
    while HOOK:
        HOOK.pop()()
    S.write_wav(out, tone)
    return {"engine": spec.get("engine"), "params": {"seed": 1}, "plain": text}


S.render, S.qc_take = fake_render, lambda *a, **k: None
pr = new_project("zz deleted line")
pid, gone = pr["id"], pr["clips"][1]
HOOK.append(lambda: api.put(f"/api/projects/{pid}", json={"clips": pr["clips"][:1]}))      # delete line 2 mid-render
take = S.generate_clip_job(pid, gone["id"])(None)
assert [c["id"] for c in S.get_project(pid)["clips"]] == [pr["clips"][0]["id"]]
assert S.dbq("SELECT 1 FROM takes WHERE project_id=? AND clip_id=? AND id=?", (pid, gone["id"], take["id"]))
r = api.put(f"/api/projects/{pid}", json={"clips": pr["clips"]})                            # undo: same clip id back
back = r.json()["clips"][1]
assert back["id"] == gone["id"] and [t["id"] for t in back["takes"]] == [take["id"]] and back["active"] == take["id"]

# --- D. video without a duration in its header: 400 with the remux hint, no file left behind
nodur = T0 / "nodur.webm"
with open(nodur, "wb") as f:  # piped (non-seekable) output: the muxer can't go back to write the duration
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=64x48:rate=10", "-c:v",
                    "libvpx", "-f", "webm", "pipe:1"], stdout=f, check=True)
assert "duration" not in S.ffprobe(nodur).get("format", {})
r = api.post(f"/api/projects/{pid}/video", files={"file": ("rec.webm", nodur.read_bytes(), "video/webm")})
assert r.status_code == 400 and r.json()["detail"] == ("This video has no duration in its header (common for browser screen "
                                                       "recordings). Remux it first: ffmpeg -i in.webm -c copy out.webm"), r.text
assert not list(S.VIDEOS.iterdir()) and "video" not in S.get_project(pid)
fixed = T0 / "fixed.webm"
subprocess.run(["ffmpeg", "-v", "error", "-i", str(nodur), "-c", "copy", str(fixed)], check=True)  # the hint works
r = api.post(f"/api/projects/{pid}/video", files={"file": ("rec.webm", fixed.read_bytes(), "video/webm")})
assert r.status_code == 200 and r.json()["duration"] == 1.0, r.text
assert [f.name for f in S.VIDEOS.iterdir()] == [r.json()["file"]]
r = api.post("/api/projects/zz-nope/video", files={"file": ("rec.webm", fixed.read_bytes(), "video/webm")})
assert r.status_code == 404 and len(list(S.VIDEOS.iterdir())) == 1

# --- E. fingerprint: lexicon hits as rendering applies them; the one-time restamp keeps fresh takes fresh
lid = api.post("/api/lexicon", json={"word": "ETAS", "spoken": {"qwen3": "EE-tahs"}}).json()["id"]
api.post("/api/lexicon", json={"word": "percent", "spoken": {"qwen3": "per-sent"}})
pr = new_project("zz fp", "Try [[ETAS|Ee-tass]] now.\n\nWelcome to ETAS.\n\nUp 15% today.")
pid = pr["id"]
api.put(f"/api/projects/{pid}", json={"clips": pr["clips"], "normalize": True})
for c in pr["clips"]:
    S.generate_clip_job(pid, c["id"])(None)
assert [c["takes"][0]["stale"] for c in api.get(f"/api/projects/{pid}").json()["clips"]] == [False, False, False]
lex = {e["word"]: e for e in api.get("/api/lexicon").json()}
api.put(f"/api/lexicon/{lid}", json={"spoken": {"qwen3": "EH-tas"}})
api.put(f"/api/lexicon/{lex['percent']['id']}", json={"spoken": {"qwen3": "pur-cent"}})
# override line: the lexicon never reaches it; plain line: stale; "15%" is read "fifteen percent" when normalized
assert [c["takes"][0]["stale"] for c in api.get(f"/api/projects/{pid}").json()["clips"]] == [False, True, True]

LZ = [{"word": "ZEDCO", "spoken": {"qwen3": "zed-co"}}, {"word": "ETAS", "spoken": {"qwen3": "EE-tahs"}},
      {"word": "ETAS cloud", "spoken": {"qwen3": "EE-tahs klowd"}}]
resp = lambda i, say: [{**e, "spoken": {"qwen3": say}} if k == i else e for k, e in enumerate(LZ)]
dbc = S.new_clip("Hello ETAS", engine="dramabox", db_prompt='A woman says, "Welcome to ZEDCO."')
assert S.clip_fp(dbc, resp(1, "EH-tas")) == S.clip_fp(dbc, LZ) != S.clip_fp(dbc, resp(0, "zee-co"))  # scene prompt's words
seg = S.new_clip("ETAS [pause 1s] cloud")                                     # two renders: "ETAS cloud" never matches
assert S.clip_fp(seg, resp(2, "ee-tass cloud")) == S.clip_fp(seg, LZ) != S.clip_fp(seg, resp(1, "EH-tas"))

S.kv_set("fp_v3_restamped", None)  # pretend the takes were made before the upgrade: stamped with the legacy formula
pr = S.get_project(pid)
c0 = pr["clips"][0]
legacy = S.clip_fp(c0, None, True, True, S.clip_lang(c0, pr))
assert legacy != S.clip_fp(c0, None, True, lang=S.clip_lang(c0, pr))
c0["takes"][0]["fp"] = legacy
c0["takes"].append({**c0["takes"][0], "id": "zzdeleted", "deleted": True})                 # soft-deleted, undo-able
c0["takes"].append({**c0["takes"][0], "id": "zzstale", "fp": "0000000000000000"})
S.put_project(pr)
st = lambda: {t["id"]: t["stale"] for t in api.get(f"/api/projects/{pid}").json()["clips"][0]["takes"]}
assert st()[c0["takes"][0]["id"]]                                                           # stale until restamped
assert S.restamp_fps() == 2 and S.restamp_fps() == 0
assert st() == {c0["takes"][0]["id"]: False, "zzstale": True}
d = json.loads(S.dbq("SELECT data FROM takes WHERE id='zzdeleted'")[0]["data"])
assert d["fp"] == S.clip_fp(c0, None, True, lang=S.clip_lang(c0, pr)) and d["deleted"]

# --- F. zip export of a project whose id is "12" keeps 12_full.wav (the joined export), drops old numbered files
pr = new_project("12", "Only line.")
assert pr["id"] == "12"
S.generate_clip_job("12", pr["clips"][0]["id"])(None)
d = S.OUTPUTS / "12"
S.write_wav(d / "12_full.wav", tone)
S.write_wav(d / "07_old_line.wav", tone)
assert api.get("/api/projects/12/export.zip").status_code == 200
assert (d / "12_full.wav").exists() and not (d / "07_old_line.wav").exists()

# --- G. an MP3 download leaves no temp file behind
src = S.url_for(S.take_path("12", S.get_project("12")["clips"][0]["takes"][0]))
r = api.get("/api/download", params={"src": src, "fmt": "mp3"})
assert r.status_code == 200 and r.content[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3") and not list(S.TMP.glob("dl_*"))
print("audit checks ok")
