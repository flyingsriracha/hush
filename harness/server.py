"""Hush (formerly Voice Studio) harness: FastAPI app around Qwen3-TTS (HTTP worker, MLX), DramaBox (HTTP worker, MPS, also hosts the
Gemma AI director) and OmniVoice (in-process, MPS)."""
import csv
import functools
import gc
import hashlib
import html
import importlib.util
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import traceback
import uuid
import zipfile
import zlib
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
from fastapi import Body, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
VOICES = DATA / "voices"
PROJECTS = DATA / "projects"
UPLOADS = DATA / "uploads"
TMP = DATA / "tmp"
OUTPUTS = ROOT / "outputs"
for d in (VOICES, PROJECTS, UPLOADS, TMP, OUTPUTS):
    d.mkdir(parents=True, exist_ok=True)

MODEL_DIR = Path(os.environ.get("OMNIVOICE_MODEL", ROOT.parent / "OmniVoice" / "model"))
DRAMABOX_URL = os.environ.get("DRAMABOX_URL", "http://127.0.0.1:7862")
DRAMABOX_SCRIPT = ROOT.parent / "DreamBox" / "run_worker.sh"
QWEN3_URL = os.environ.get("QWEN3_URL", "http://127.0.0.1:7863")
QWEN3_SCRIPT = ROOT.parent / "Qwen3TTS" / "run_worker.sh"
SETTINGS = DATA / "settings.json"
SR = 24000
MAX_UPLOAD = 25 * 1024 * 1024
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac", ".aac", ".mp4", ".opus"}
DEFAULT_ENGINE = "qwen3"
OMNI_LIBRARY_SPEED = 0.9  # OmniVoice runs a touch slower for library voices unless the clip/voice overrides it
QC_WER = 0.15  # takes whose transcript differs more than this from the intended words get flagged

# Reference script for designed voices: pauses, a breath point, a question, a soft laugh, short + long sentences.
REF_SENTENCE = ("Okay... so, here's the thing. I didn't think I'd ever go back. But that morning, the light was so "
                "soft, and the air smelled like rain... and honestly? I just smiled.")
REF_SENTENCE_ASMR = "Hey... it's just you and me. Take a slow breath with me... in, and out. Mm... that's it. Now let everything get quiet."
QWEN_PARAMS = {  # name: (type, min, max, default) — the sampling knobs mlx-audio's Qwen3-TTS really exposes
    "temperature": (float, 0.1, 1.5, 0.9), "top_k": (int, 1, 200, 50), "top_p": (float, 0.1, 1.0, 1.0),
    "repetition_penalty": (float, 1.0, 2.0, 1.05), "max_tokens": (int, 256, 8192, 8192), "seed": (int, 0, 2**31 - 1, None)}
DB_PARAMS = {
    "cfg_scale": (float, 1.0, 6.0, 2.5), "stg_scale": (float, 0.0, 3.0, 1.5),
    "duration_multiplier": (float, 0.8, 1.6, 1.1), "seed": (int, 0, 2**31 - 1, None),
    "gen_duration": (float, 0.0, 120.0, 0.0), "steps": (int, 8, 50, 30)}
OMNI_PARAMS = {
    "num_step": (int, 8, 64, 32), "guidance_scale": (float, 1.0, 4.0, 2.0), "t_shift": (float, 0.0, 1.0, 0.1),
    "position_temperature": (float, 0.0, 10.0, 5.0), "class_temperature": (float, 0.0, 2.0, 0.0),
    "seed": (int, 0, 2**31 - 1, None), "duration": (float, 0.0, 120.0, None)}
TAGS = ["laughter", "sigh", "confirmation-en", "question-en", "question-ah", "question-oh", "question-ei",
        "question-yi", "surprise-ah", "surprise-oh", "surprise-wa", "surprise-yo", "dissatisfaction-hnn"]
GEN_KEYS = {"num_step": int, "guidance_scale": float, "t_shift": float, "denoise": bool,
            "position_temperature": float, "class_temperature": float, "layer_penalty_factor": float,
            "preprocess_prompt": bool, "postprocess_output": bool, "pad_duration": float,
            "fade_duration": float, "audio_chunk_duration": float, "audio_chunk_threshold": float}
EMOTIONS = {  # DramaBox delivery presets -> phrase appended to the speaker description
    "warm": "speaks warmly, with a gentle smile in {pos} voice",
    "joyful": "speaks joyfully, bright and full of delight",
    "excited": "speaks excitedly, fast and breathless with energy",
    "tender": "speaks tenderly, soft and affectionate",
    "sad": "speaks sadly, slow and heavy with sorrow",
    "tearful": "speaks through tears, {pos} voice trembling and cracking",
    "angry": "speaks angrily, sharp and forceful",
    "nervous": "speaks nervously, hesitant and shaky",
    "whispering": "whispers secretively, hushed and close to the listener",
    "sarcastic": "speaks sarcastically, dry and mocking",
    "tired": "speaks wearily, low and exhausted",
    "awestruck": "speaks in awe, hushed and wonder-filled",
    "playful": "speaks playfully, teasing with a grin",
    "narrator": "narrates seriously, calm, measured and authoritative",
    "in character": "speaks in character, true to {pos} own manner",
}

# ---------------------------------------------------------------- utilities
_lock = threading.RLock()  # guards project/voice JSON read-modify-write


def slugify(s, n=40):
    s = re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")
    return s[:n].strip("-") or "untitled"


def safe_id(s):
    if not s or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,80}", s):
        raise HTTPException(400, "invalid id")
    return s


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text())


# ---------------------------------------------------------------- SQLite store (projects, takes/history, lexicon, jobs)
DB_PATH = DATA / "studio.db"
SCHEMA = """
CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, name TEXT NOT NULL, created REAL, updated REAL, data TEXT);
CREATE TABLE IF NOT EXISTS clips(project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE, id TEXT NOT NULL,
  pos INTEGER, active TEXT, data TEXT, PRIMARY KEY(project_id, id));
CREATE TABLE IF NOT EXISTS takes(n INTEGER PRIMARY KEY, kind TEXT NOT NULL, project_id TEXT, clip_id TEXT, id TEXT NOT NULL,
  file TEXT NOT NULL, created REAL, data TEXT, fp TEXT, UNIQUE(project_id, id));
CREATE INDEX IF NOT EXISTS takes_created ON takes(created);
CREATE TABLE IF NOT EXISTS lexicon(id TEXT PRIMARY KEY, word TEXT NOT NULL, created REAL, data TEXT);
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, kind TEXT, label TEXT, status TEXT, pos REAL, engine TEXT,
  args TEXT, meta TEXT, result TEXT, error TEXT, phase TEXT, created REAL, started REAL, finished REAL,
  progress REAL, log TEXT, error_detail TEXT);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, pos);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS presets(name TEXT PRIMARY KEY, builtin INTEGER DEFAULT 0, data TEXT);
"""


def db():
    """One connection per call (safe across the HTTP threads and the GPU worker thread); WAL lets reads run
    while a write is open. Use `with db() as c:` for a transaction (commit on success, rollback on error)."""
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c


def dbq(sql, args=()):
    c = db()
    try:
        return c.execute(sql, args).fetchall()
    finally:
        c.close()


def dbx(sql, args=()):
    c = db()
    try:
        with c:
            return c.execute(sql, args).rowcount
    finally:
        c.close()


def kv_get(k, default=None):
    r = dbq("SELECT v FROM kv WHERE k=?", (k,))
    return json.loads(r[0]["v"]) if r else default


def kv_set(k, v):
    dbx("INSERT INTO kv(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, json.dumps(v)))


def db_backup():
    """Timestamped copy of studio.db via the sqlite backup API (consistent even while the app writes)."""
    (DATA / "backups").mkdir(exist_ok=True)
    dst = DATA / "backups" / f"studio-{time.strftime('%Y%m%d-%H%M%S')}.db"
    src, out = db(), sqlite3.connect(dst)
    try:
        src.backup(out)
    finally:
        out.close()
        src.close()
    return {"path": str(dst), "size": dst.stat().st_size}


def init_db():
    c = sqlite3.connect(DB_PATH)
    c.execute("PRAGMA journal_mode=WAL")
    has_takes = c.execute("SELECT 1 FROM sqlite_master WHERE name='takes'").fetchone()
    cols = [r[1] for r in c.execute("PRAGMA table_info(takes)")]
    jcols = [r[1] for r in c.execute("PRAGMA table_info(jobs)")]
    c.close()
    if has_takes and "fp" not in cols:  # phase 2 migration (idempotent): back up first, then add the column
        print("migration: backup ->", db_backup()["path"], flush=True)
        c = sqlite3.connect(DB_PATH)
        with c:
            c.execute("ALTER TABLE takes ADD COLUMN fp TEXT")
        c.close()
    jmiss = [x for x in ("progress REAL", "log TEXT", "error_detail TEXT") if jcols and x.split()[0] not in jcols]
    if jmiss:  # job monitor migration (idempotent): per-job progress, step log, full traceback
        print("migration: backup ->", db_backup()["path"], flush=True)
        c = sqlite3.connect(DB_PATH)
        with c:
            for x in jmiss:
                c.execute(f"ALTER TABLE jobs ADD COLUMN {x}")
        c.close()
    c = sqlite3.connect(DB_PATH)
    c.executescript(SCHEMA + "CREATE INDEX IF NOT EXISTS takes_fp ON takes(fp);")
    c.close()


init_db()


def write_wav(path, audio, sr=SR):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.wav")
    sf.write(tmp, np.clip(np.asarray(audio, dtype=np.float32), -1, 1), sr, subtype="PCM_16")
    os.replace(tmp, path)


def wav_dur(path):
    try:
        return round(sf.info(str(path)).duration, 3)
    except Exception:
        return None


def load_mono(path, sr=SR):
    a, r = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if r != sr:
        import torch, torchaudio
        a = torchaudio.functional.resample(torch.from_numpy(a), r, sr).numpy()
    return a


def url_for(path):
    p = Path(path).resolve()
    for mount, base in (("/media/outputs", OUTPUTS), ("/media/voices", VOICES), ("/media/tmp", TMP),
                        ("/media/uploads", UPLOADS), ("/media/lexicon", DATA / "lexicon")):
        if p.is_relative_to(base):
            return f"{mount}/{p.relative_to(base).as_posix()}?v={int(p.stat().st_mtime) if p.exists() else 0}"
    return None


def split_text(text, mode):
    text = (text or "").replace("\r\n", "\n").strip()
    if mode == "sentence":
        parts = re.split(r"(?<=[.!?…])[\"”']?\s+", re.sub(r"\s*\n\s*", " ", text))
    elif mode == "blank":
        parts = re.split(r"\n\s*\n", text)
    else:  # paragraph = every non-empty line
        parts = text.split("\n")
    return [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]


SPEAKER_RE = re.compile(r"^\s*(?:\[([A-Z][A-Za-z .'-]{0,30})\]|([A-Z][A-Za-z.'-]*(?: [A-Z][A-Za-z.'-]*){0,2})\s*:)\s*(\S.*)$")


def parse_script(text, mode):
    """[{text, speaker, chapter}]. `# Heading` lines start a chapter (attached to the next clip); an SRT file
    (cues with -->) becomes one clip per cue with its time slot (start, target)."""
    if SRT_TIME.search(text or ""):
        return parse_srt(text)
    lines = (text or "").replace("\r\n", "\n").split("\n")
    labelled = sum(1 for l in lines if (m := SPEAKER_RE.match(l)) and (m[1] or m[2]).lower() not in TAGS) >= 2
    out, chapter, sec = [], None, []

    def flush():
        items = _parse_section("\n".join(sec), mode, labelled)
        if items and chapter:
            items[0]["chapter"] = chapter
        out.extend(items)
    for l in lines:
        if re.match(r"^\s*#+\s+\S", l):
            flush()
            chapter, sec = re.sub(r"^\s*#+\s+", "", l).strip()[:120], []
        else:
            sec.append(l)
    flush()
    return out


SRT_TIME = re.compile(r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*-->\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[,.](\d{1,3})")


def parse_srt(text):
    """SRT/VTT cues -> [{text, speaker, start, target}] (speaker labels as in scripts). Hours are optional (VTT
    mm:ss.ttt); the cue text is the lines after the timing line (cue settings and cue ids never spoken);
    WEBVTT header, NOTE/STYLE/REGION blocks and inline tags (<c>, <00:00:01.000>) are dropped."""
    out = []
    for block in re.split(r"\n\s*\n", (text or "").replace("\r\n", "\n")):
        m = SRT_TIME.search(block)
        if not m or re.match(r"\s*(?:NOTE|STYLE|REGION)\b", block):
            continue
        g = [int(x or 0) for x in m.groups()]
        t0 = g[0] * 3600 + g[1] * 60 + g[2] + int(m[4].ljust(3, "0")) / 1000
        t1 = g[4] * 3600 + g[5] * 60 + g[6] + int(m[8].ljust(3, "0")) / 1000
        nl = block.find("\n", m.end())
        body = " ".join(l.strip() for l in (block[nl:] if nl >= 0 else "").split("\n") if l.strip())
        body = html.unescape(re.sub(r"<[^>]+>", "", body)).strip()
        if body and t1 > t0:
            out.append({"text": body, "speaker": None, "start": round(t0, 3), "target": round(t1 - t0, 3)})
    hits = [SPEAKER_RE.match(x["text"]) for x in out]
    if sum(1 for h in hits if h) >= 2:
        for x, h in zip(out, hits):
            if h:
                x["speaker"], x["text"] = (h[1] or h[2]).strip(), h[3]
    return out


def _parse_section(text, mode, labelled):
    """[{text, speaker}]. Speaker labels (`NAME: text` / `[NAME] text`) count only when >= 2 lines carry one; an
    unlabeled line continues the last speaker. Split mode applies inside each speaker turn."""
    lines = (text or "").replace("\r\n", "\n").split("\n")
    hits = [SPEAKER_RE.match(l) for l in lines]
    hits = [m if m and (m[1] or m[2]).lower() not in TAGS else None for m in hits]
    if not labelled:
        return [{"text": t, "speaker": None} for t in split_text(text, mode)]
    names, turns, spk = {}, [], None
    for line, m in zip(lines, hits):
        if m:
            spk = names.setdefault((m[1] or m[2]).strip().lower(), (m[1] or m[2]).strip())
            turns.append([spk, [m[3]]])
        elif not line.strip():
            if turns and turns[-1][1]:
                turns.append([spk, []])
        elif turns:
            turns[-1][1].append(line)
        else:
            turns.append([None, [line]])
    out = []
    for spk, ls in turns:
        for t in (ls if mode == "paragraph" else split_text(" ".join(ls), "sentence" if mode == "sentence" else "blank")):
            if t.strip():
                out.append({"text": re.sub(r"\s+", " ", t).strip(), "speaker": spk})
    return out


# ---------------------------------------------------------------- OmniVoice
class Omni:
    model = None
    error = None
    loading = False
    asr_loaded = False
    _prompts = {}  # path -> (mtime, VoiceClonePrompt)

    @classmethod
    def get(cls):
        if cls.model is None:
            cls.loading = True
            try:
                import torch
                from omnivoice import OmniVoice
                dev = "mps" if torch.backends.mps.is_available() else "cpu"
                cls.model = OmniVoice.from_pretrained(str(MODEL_DIR), device_map=dev,
                                                      dtype=torch.float16 if dev == "mps" else torch.float32)
                cls.device = dev
                cls.error = None
            except Exception as e:
                cls.error = f"{type(e).__name__}: {e}"
                raise
            finally:
                cls.loading = False
        return cls.model

    @classmethod
    def unload(cls):
        import torch
        cls.model = None
        cls._prompts.clear()
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return {"unloaded": True}

    @classmethod
    def prompt_from_file(cls, path):
        from omnivoice import VoiceClonePrompt
        path = str(path)
        m = os.path.getmtime(path)
        hit = cls._prompts.get(path)
        if hit and hit[0] == m:
            return hit[1]
        p = VoiceClonePrompt.load(path)
        cls._prompts[path] = (m, p)
        return p

    @classmethod
    def build_prompt(cls, ref_wav, ref_text=None, preprocess=True, save_to=None):
        m = cls.get()
        ref_text = (ref_text or "").strip() or None
        if ref_text is None:
            cls.asr_loaded = True
        p = m.create_voice_clone_prompt(str(ref_wav), ref_text=ref_text, preprocess_prompt=preprocess)
        if save_to:
            tmp = Path(save_to).with_suffix(".part")
            p.save(str(tmp))
            os.replace(tmp, save_to)
        return p


def normalize_available():
    if importlib.util.find_spec("tn") is None:
        return False
    try:
        from omnivoice.utils.text import _get_en_normalizer
        _get_en_normalizer()
        return True
    except Exception:
        return False


def omni_generate(text, *, voice_clone_prompt=None, instruct=None, params=None, speed=None):
    """Run one OmniVoice generation. params: whitelisted advanced params. Returns float32 np array @24k."""
    import torch
    params = params or {}
    m = Omni.get()
    kw = {k: t(params[k]) for k, t in GEN_KEYS.items() if params.get(k) not in (None, "")}
    if params.get("seed") not in (None, ""):
        torch.manual_seed(int(params["seed"]))
    dur = params.get("duration")
    sp = params.get("speed") if params.get("speed") not in (None, "") else speed
    lang = params.get("language") or "English"
    audio = m.generate(text=text, language=None if lang == "auto" else lang,
                       voice_clone_prompt=voice_clone_prompt, instruct=(instruct or None),
                       duration=float(dur) if dur not in (None, "", 0) else None,
                       speed=float(sp) if sp not in (None, "") else None,
                       normalize_text=bool(params.get("normalize_text")) and normalize_available(), **kw)
    return audio[0]


def resolve_omni_source(spec):
    """spec: {mode: voice|design|auto|clone, voice_id, instruct, upload_id, ref_text} -> (prompt, instruct, voice)."""
    mode = spec.get("mode") or "voice"
    if mode == "voice":
        v = get_voice(spec.get("voice_id"))
        return Omni.prompt_from_file(VOICES / v["id"] / "clone_prompt.pt"), None, v
    if mode == "design":
        return None, (spec.get("instruct") or "").strip() or None, None
    if mode == "clone":
        uid = safe_id(spec.get("upload_id") or "")
        wav = UPLOADS / f"{uid}.wav"
        if not wav.exists():
            raise ValueError("reference upload not found")
        ref_text = (spec.get("ref_text") or "").strip()
        pt = UPLOADS / f"{uid}.{hashlib.md5(ref_text.encode()).hexdigest()[:8] if ref_text else 'asr'}.pt"
        if pt.exists():
            return Omni.prompt_from_file(pt), None, None
        return Omni.build_prompt(wav, ref_text or None, save_to=pt), None, None
    return None, None, None  # auto


# ---------------------------------------------------------------- params
def clean_params(params, spec, strict=False):
    """Coerce + clamp params to spec {name: (type, lo, hi, default)}. strict: return (clean, rejected) and
    reject unknown names / non-numeric values instead of silently dropping them."""
    out, rejected = {}, []
    for k, v in (params or {}).items():
        if v in (None, ""):
            continue
        if k not in spec:
            rejected.append(f"{k}: not a parameter of this engine")
            continue
        t, lo, hi, _ = spec[k]
        try:
            x = t(float(v)) if t is int else t(v)
        except (TypeError, ValueError):
            rejected.append(f"{k}: {v!r} is not a number")
            continue
        if not lo <= x <= hi:
            rejected.append(f"{k}: {x} clamped to [{lo}, {hi}]")
            x = max(lo, min(hi, x))
        out[k] = x
    return (out, rejected) if strict else out


LOG_LINES, LOG_CHARS, DETAIL_CHARS = 200, 300, 20000


def job_log(jid, text):
    """Append one timestamped line to a job's bounded log (newest 200 lines, 300 chars each)."""
    r = dbq("SELECT log FROM jobs WHERE id=?", (jid,))
    if r:
        log = (json.loads(r[0]["log"] or "[]") + [{"t": round(time.time(), 3), "text": str(text)[:LOG_CHARS]}])[-LOG_LINES:]
        dbx("UPDATE jobs SET log=? WHERE id=?", (json.dumps(log, ensure_ascii=False), jid))


def set_progress(job, done, total):
    """Explicit step progress done/total in 0..1. Never goes backwards inside one job (refine loops revisit steps)."""
    if job is None or not total:
        return
    p = max(job.get("progress") or 0.0, min(1.0, max(0.0, done / total)))
    job["progress"] = p
    if job.get("id"):
        dbx("UPDATE jobs SET progress=? WHERE id=?", (p, job["id"]))


def set_phase(job, text, done=None, total=None):
    if job is not None:
        job["phase"] = text
        if job.get("id"):
            dbx("UPDATE jobs SET phase=? WHERE id=?", (text, job["id"]))
            if text:
                job_log(job["id"], text)
        if total:
            set_progress(job, done, total)


# ---------------------------------------------------------------- worker processes (Qwen3, DramaBox)
def footprint_gb(pid):
    """macOS physical footprint (includes Metal/unified GPU memory, unlike RSS)."""
    if not pid:
        return None
    try:
        r = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=5)
        m = re.search(r"Footprint:\s*([\d.]+)\s*([KMG])B", r.stdout)
        return round(float(m[1]) * {"K": 1e-6, "M": 1e-3, "G": 1}[m[2]], 2) if m else None
    except Exception:
        return None


class Worker:
    def __init__(self, name, label, url, script):
        self.name, self.label, self.url, self.script = name, label, url, script
        self.port = int(url.rsplit(":", 1)[1])
        self.proc = None

    def health(self, timeout=1.5):
        try:
            return {"online": True, **httpx.get(f"{self.url}/health", timeout=timeout).json()}
        except Exception:
            starting = self.proc is not None and self.proc.poll() is None
            return {"online": False, "ok": False, "state": "starting" if starting else "offline", "loaded": [],
                    "error": None if starting else f"{self.label} worker not reachable"}

    def pid(self):
        r = subprocess.run(["lsof", "-ti", f"tcp:{self.port}", "-sTCP:LISTEN"], capture_output=True, text=True)
        return int(r.stdout.split()[0]) if r.stdout.strip() else None

    def start(self):
        if self.health()["online"]:
            return {"started": False, "pid": self.pid()}
        if not self.script.exists():
            raise HTTPException(404, f"start script not found: {self.script}")
        if not (self.proc and self.proc.poll() is None):
            log = open(DATA / f"{self.name}.log", "ab")
            self.proc = subprocess.Popen(["bash", str(self.script)], cwd=self.script.parent, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
        return {"started": True, "pid": self.proc.pid}

    def owns(self, pid):
        """True if pid runs this worker's worker.py (command line + cwd), not some other app on the port."""
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
        cwd = subprocess.run(["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout
        return "worker.py" in cmd and f"n{self.script.parent.resolve()}" in cwd.splitlines()

    def stop(self):
        pid = self.pid()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        elif pid:
            if not self.owns(pid):
                raise HTTPException(409, f"port {self.port} is held by PID {pid}, which is not the {self.label} "
                                         f"worker ({self.script.parent / 'worker.py'}); refusing to kill it")
            os.kill(pid, 15)
        return {"stopped": bool(pid or self.proc)}

    def ensure(self, job=None, wait=240):
        """Make sure the worker answers; start it (and wait) if not. Raises with a clear message on failure."""
        if self.health()["online"]:
            return
        set_phase(job, f"starting {self.label} worker…")
        self.start()
        t0 = time.time()
        while time.time() - t0 < wait:
            if self.health()["online"]:
                return
            if self.proc and self.proc.poll() is not None:
                break
            time.sleep(1)
        tail = (DATA / f"{self.name}.log").read_text(errors="replace")[-300:] if (DATA / f"{self.name}.log").exists() else ""
        raise RuntimeError(f"{self.label} worker did not come up. {tail}")

    def post(self, path, body=None, timeout=3600):
        r = httpx.post(f"{self.url}{path}", json=body, timeout=timeout)
        if r.status_code != 200:
            try:
                detail = r.json().get("detail")
            except Exception:
                detail = r.text[:300]
            raise RuntimeError(f"{self.label} error: {detail}")
        return r.json()


QWEN = Worker("qwen3", "Qwen3-TTS", QWEN3_URL, QWEN3_SCRIPT)
DBOX = Worker("dramabox", "DramaBox", DRAMABOX_URL, DRAMABOX_SCRIPT)
WORKERS = {"qwen3": QWEN, "dramabox": DBOX}


# ---------------------------------------------------------------- Qwen3-TTS
def qwen3_generate(kind, body, out_path, params, job=None):
    """kind: design {text, instruct} | clone {text, ref_audio, ref_text}. Writes 24 kHz mono to out_path."""
    QWEN.ensure(job)
    model = "design" if kind == "design" else "clone"
    if model not in QWEN.health().get("loaded", []):
        set_phase(job, f"loading Qwen3 {'VoiceDesign' if model == 'design' else 'Base'} model…")
    else:
        set_phase(job, "generating…")
    res = QWEN.post(f"/{kind}", {**body, **clean_params(params, QWEN_PARAMS), "output_path": str(out_path)})
    set_phase(job, None)
    return res


def qwen3_clone_voice(v, text, out_path, params=None, job=None, lang=None):
    d = VOICES / v["id"]
    if not (v.get("ref_text") or "").strip():
        raise RuntimeError(f"voice {v['name']} has no reference transcript (ref_text), needed for Qwen3 cloning")
    return qwen3_generate("clone", {"text": text, "ref_audio": str(d / "ref.wav"), "ref_text": v["ref_text"],
                                    "language": QWEN_LANG[lang or detect_lang(text)]}, out_path, params, job)


# ---------------------------------------------------------------- DramaBox
def speaker_description(voice):
    """DramaBox speaker description: the voice's description + its one-line persona (kept concise; the backstory is
    director context only). Without a description, the persona chips (first two sentences) stand in."""
    v = voice or {}
    desc = (v.get("description") or "").strip()
    if not desc and v.get("persona_attrs"):
        desc = " ".join(re.split(r"(?<=\.)\s+", compose_instruct(v["persona_attrs"], "en")["text"])[:2])
    desc = desc or "A young American woman with a clear, natural voice"
    p = " ".join(str(v.get("persona") or "").split()).rstrip(". ")
    words = re.findall(r"[a-z']+", p.lower())
    known = set(re.findall(r"[a-z']+", desc.lower()))
    if p and sum(w in known for w in words) < 0.7 * len(words):  # skip a persona the description already says
        lead = p[0].lower() + p[1:] if len(p) > 1 and p[1].islower() else p
        desc = f"{desc.rstrip('. ')}. {p[0].upper() + p[1:]}" if re.search(r"\.\s+\S", desc.rstrip(". ")) else f"{desc.rstrip('. ')}, {lead}"
    return desc


def character_context(*voices):
    """Character notes for the Gemma director (persona + backstory + description per voice): context for delivery
    choices, never words to speak."""
    out = []
    for v in voices:
        if not v:
            continue
        bits = [f"Name: {v.get('name')}"] + [f"{k}: {str(v[f]).strip()}" for k, f in
                                             (("Persona", "persona"), ("Description", "description"), ("Backstory", "backstory"))
                                             if str(v.get(f) or "").strip()]
        out.append("\n".join(bits))
    return ("\n\nCharacter context (shape the delivery to fit this character; never add these words to the "
            "dialogue):\n" + "\n---\n".join(out)) if out else ""


def with_character(messages, *voices):
    """Append character context to the system message."""
    ctx = character_context(*voices)
    if not ctx:
        return messages
    m = [dict(x) for x in messages]
    m[0]["content"] += ctx
    return m


def dramabox_prompt(voice, emotion, text, scene=None):
    desc = speaker_description(voice)
    female = (voice or {}).get("gender", "female") != "male"
    pos = "her" if female else "his"
    phrase = EMOTIONS.get(emotion or "warm", EMOTIONS["warm"]).format(pos=pos)
    text = (text or "").replace('"', "'").strip()
    where = f" {scene.strip().rstrip('.')}," if (scene or "").strip() else ""
    if re.search(r"\.\s+\S", desc.rstrip(". ")):  # several sentences: the delivery becomes its own sentence
        return f'{desc.rstrip(". ")}.{where} {"She" if female else "He"} {phrase}, "{text}"'
    return f'{desc.rstrip(". ")}{where} {phrase}, "{text}"'


def dramabox_generate(prompt, out_path, voice_ref, params, job=None):
    DBOX.ensure(job)
    if "full" not in DBOX.health().get("loaded", []):
        set_phase(job, "loading DramaBox (~35 GB, first time ~1 to 2 min)…")
    else:
        set_phase(job, "generating…")
    body = {"prompt": prompt, "output_path": str(out_path), "voice_ref": str(voice_ref) if voice_ref else None,
            **{k: s[3] for k, s in DB_PARAMS.items() if s[3] is not None}, **clean_params(params, DB_PARAMS)}
    res = DBOX.post("/generate", body)
    set_phase(job, None)
    return res


# ---------------------------------------------------------------- analysis + quality check
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
SOUND_WORDS = re.compile(r"^(?:(?:ha|he|hi)h?){2,}h?$|^m+$|^hm+$|^mm+h?m*$|^u+gh+$|^a+h+$|^o+h+$|^aw+$|^pff+t?$|^shh+$")


def _num(w):
    if not w.isdigit() or len(w) > 2:
        return [w]
    n = int(w)
    return [_ONES[n]] if n < 20 else [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])


def norm_words(s):
    """Lowercase words without punctuation, digits spelled out, vocal sounds (Hahaha, Mmm, Hmm…) removed."""
    words = re.findall(r"[a-z0-9']+", (s or "").lower().replace("’", "'").replace("-", " "))
    return [x for w in words for x in _num(w.strip("'")) if x and not SOUND_WORDS.match(x)]


def wer(ref, hyp, lex=()):
    """Word error rate. lex: normalized lexicon words — such a word in ref matches any 1–3 transcript words at no
    cost, because Whisper writes a taught word as whatever it hears ("Etas", "E-TAS", "Ask Mo")."""
    r, h = norm_words(ref), norm_words(hyp)
    flex = [w in lex or re.sub(r"'?s'?$", "", w) in lex for w in r]
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw),
                         *(prev[j - k] for k in (1, 2, 3) if flex[i - 1] and j >= k))
        prev = cur
    return round(prev[-1] / max(1, len(r)), 3)


def quoted(prompt):
    return re.findall(r'"([^"]*)"', (prompt or "").replace("“", '"').replace("”", '"'))


def transcribe(path, words=False, language="en"):
    if not QWEN.health()["online"]:
        return None
    r = QWEN.post("/transcribe", {"path": str(Path(path).resolve()), "words": words,
                                  "language": "zh" if language == "zh" else "en"}, timeout=600)
    return r if words else r["text"]


def qc_take(path, intended, normalized=False, lang="en"):
    """Transcript check after each generation (+ Whisper word timings for captions). Never fails the job.
    normalized: `intended` is the normalized text the engine got, so Whisper's digits are normalized the same way.
    lang zh: Whisper transcribes Chinese and the error rate is per character (CER)."""
    try:
        r = transcribe(path, words=True, language=lang)
        if r is None:
            return None
        t = r["text"]
        w = wer_l(intended, normalize_en(t) if normalized and lang != "zh" else t, lex_tokens(), lang)
        return {"wer": w, "transcript": t, "flag": w > QC_WER, **({"unit": "char"} if lang == "zh" else {}),
                **({"words": r["words"]} if r.get("words") else {})}
    except Exception as e:
        return {"error": str(e)[:200]}


def analyze(path, intended, with_transcript=True, normalized=False, lang="en"):
    """Duration, words/min (Chinese: characters/s), pauses (energy-based silence scan), median pitch, transcript +
    WER. normalized / lang: compared exactly like qc_take (normalized digits, character-level for Chinese)."""
    import torch, torchaudio
    a = load_mono(path)
    dur = len(a) / SR
    hop = int(SR * 0.02)
    frames = a[: len(a) // hop * hop].reshape(-1, hop)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    voiced = db > max(db.max() - 35, -55)
    idx = np.flatnonzero(voiced)
    pauses = []
    if len(idx):
        run = 0
        for v in voiced[idx[0]: idx[-1] + 1]:
            if not v:
                run += 1
            else:
                if run * 0.02 >= 0.25:
                    pauses.append(run * 0.02)
                run = 0
    f = torchaudio.functional.detect_pitch_frequency(torch.from_numpy(a).unsqueeze(0), SR).squeeze().numpy()
    f = f[(f > 60) & (f < 500)]
    words = len(units(intended, lang))
    out = {"duration": round(dur, 2), "words": words, "wpm": round(words / dur * 60, 1) if dur else None,
           **({"chars_per_s": round(words / dur, 2) if dur else None, "unit": "char"} if lang == "zh" else {}),
           "pauses": len(pauses), "pause_total_s": round(sum(pauses), 2),
           "longest_pause_s": round(max(pauses), 2) if pauses else 0.0,
           "median_pitch_hz": round(float(np.median(f)), 1) if len(f) else None}
    if with_transcript:
        q = qc_take(path, intended, normalized, lang) or {}
        out.update({k: q[k] for k in ("wer", "transcript") if k in q})
    return out


def intended_text(clip, take=None):
    """The words a take should contain: DramaBox = quoted dialogue of the prompt, else the clip text (no [tags]).
    Inline markup never counts: [[TERM|say]] -> TERM, [pause]/[emotion]/[slow] removed."""
    if (take or {}).get("plain"):
        return re.sub(r"\[[^\]]*\]", " ", take["plain"])
    if (take or clip).get("engine") == "dramabox":
        q = " ".join(quoted((take or {}).get("prompt") or clip.get("db_prompt")))
        if q.strip():
            return q
    return re.sub(r"\[[^\]]*\]", " ", parse_markup((take or {}).get("text") or clip.get("text", ""))["plain"])


# ---------------------------------------------------------------- pronunciation lexicon ("Teach a word")
LEXDIR = DATA / "lexicon"
LEXDIR.mkdir(parents=True, exist_ok=True)
LEX_ENGINES = ("qwen3", "dramabox", "omnivoice")
ENGINE_LABEL = {"qwen3": "Qwen3", "dramabox": "DramaBox", "omnivoice": "OmniVoice"}
CARRIER = "Welcome to {w}, let's get started."


def lex_entries(enabled_only=False):
    es = [{**json.loads(r["data"]), "id": r["id"], "word": r["word"], "created_at": r["created"]}
          for r in dbq("SELECT * FROM lexicon ORDER BY lower(word)")]
    return [e for e in es if e.get("enabled", True)] if enabled_only else es


def get_lex(lid):
    e = [x for x in lex_entries() if x["id"] == safe_id(lid)]
    if not e:
        raise HTTPException(404, "word not found")
    return e[0]


def put_lex(e, c=None):
    (c.execute if c is not None else dbx)("INSERT INTO lexicon(id, word, created, data) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET word=excluded.word, "
        "data=excluded.data", (e["id"], e["word"], e.get("created_at") or time.time(),
                               json.dumps({k: v for k, v in e.items() if k not in ("id", "word", "created_at")},
                                          ensure_ascii=False)))


def lex_tokens(entries=None):
    return {t for e in (lex_entries(True) if entries is None else entries) for t in norm_words(e.get("word"))}


def lex_spoken(e, engine, voice_id=None):
    """Per-voice override (optional) > per-engine spelling > the Qwen3 spelling."""
    sp = e.get("spoken") or {}
    return ((e.get("spoken_voice") or {}).get(voice_id or "") or sp.get(engine) or sp.get("qwen3") or "").strip()


def _with_suffix(spoken, suf):
    """ETAS's / ASCMOs: keep the suffix; inside a CMU bracket add it as phonemes instead."""
    if not suf:
        return spoken
    if spoken.startswith("[") and spoken.endswith("]"):
        ph = spoken[1:-1].split()
        sib = ph and re.sub(r"\d", "", ph[-1]) in ("S", "Z", "SH", "ZH", "CH", "JH")
        return "[" + " ".join(ph + (["IH0", "Z"] if sib else ["Z"])) + "]"
    return spoken + suf


def apply_lexicon(text, engine, entries=None, voice_id=None, lang=None):
    """Whole-word replacement of lexicon words by their per-engine spoken form. Returns (text, [words hit]).
    Punctuation around the word stays; possessive/plural suffixes ('s, s, s') are kept; [tags]/[CMU] are skipped.
    lang: only entries without a language or with this language apply."""
    es = [e for e in (lex_entries(True) if entries is None else entries)
          if (e.get("word") or "").strip() and lex_spoken(e, engine, voice_id)
          and (not lang or not e.get("lang") or e.get("lang") == lang)]
    if not es or not text:
        return text, []
    es.sort(key=lambda e: -len(e["word"]))  # longest first: "ETAS cloud" wins over "ETAS"
    alts = "|".join(f"(?P<w{i}>{re.escape(e['word'].strip()) if e.get('case_sensitive', True) else '(?i:' + re.escape(e['word'].strip()) + ')'})"
                    for i, e in enumerate(es))
    rx = re.compile(rf"(?<![^\W\u3400-\u9fff])(?:{alts})(?P<suf>['’]s|s'?)?(?![^\W\u3400-\u9fff])"
                    if lang == "zh" else rf"(?<!\w)(?:{alts})(?P<suf>['’]s|s'?)?(?!\w)")
    hits = []

    def sub(m):
        e = es[int(next(k for k, v in m.groupdict().items() if v is not None and k != "suf")[1:])]
        hits.append(e["word"])
        return _with_suffix(lex_spoken(e, engine, voice_id), m["suf"])
    parts = re.split(r"(\[[^\]]*\])", text)
    out = "".join(p if i % 2 else rx.sub(sub, p) for i, p in enumerate(parts))
    return out, sorted(set(hits))


def lex_quoted(prompt, entries=None, voice_id=None):
    """DramaBox: apply the lexicon only inside the quoted dialogue, never to the speaker description/directions."""
    hits = []

    def sub(m):
        t, h = apply_lexicon(m[1], "dramabox", entries, voice_id)
        hits.extend(h)
        return f'"{t}"'
    return re.sub(r'"([^"]*)"', sub, prompt.replace("“", '"').replace("”", '"')), sorted(set(hits))


def clean_spoken(s, engine):
    s = " ".join(str(s or "").replace('"', "").replace("“", "").replace("”", "").split())[:120]
    if engine != "omnivoice" or not re.fullmatch(r"[^\[\]]*(?:\[[A-Z0-9 ]+\][^\[\]]*)*", s):
        s = re.sub(r"[\[\]]", "", s)  # only OmniVoice reads [CMU PHONEMES]
    return s


def clean_lex(body, e):
    if "word" in body:
        w = " ".join(str(body["word"] or "").split())[:60]
        if not re.search(r"\w", w):
            raise HTTPException(400, "type the word first")
        e["word"] = w
    for k in ("case_sensitive", "enabled"):
        if k in body:
            e[k] = bool(body[k])
    if "hint" in body:
        e["hint"] = str(body["hint"] or "").strip()[:200]
    if "spoken" in body:
        sp = body["spoken"] or {}
        e["spoken"] = {k: clean_spoken(sp.get(k), k) for k in LEX_ENGINES}
    if "spoken_voice" in body:
        e["spoken_voice"] = {safe_id(k): clean_spoken(v, "qwen3") for k, v in (body["spoken_voice"] or {}).items()
                             if clean_spoken(v, "qwen3")}
    if "phonemes" in body:
        e["phonemes"] = [str(x)[:8] for x in (body["phonemes"] or [])][:80]
    if "lang" in body:
        e["lang"] = body["lang"] if body["lang"] in LANGS else None
    return e


def lex_public(e):
    p = LEXDIR / e["id"] / "sample.wav"
    return {**e, "sample_url": url_for(p) if p.exists() else None, "sample_duration": wav_dur(p) if p.exists() else None}


# Phoneme recognizer: wav2vec2 CTC fine-tuned on espeak IPA. Decoded straight from vocab.json (no phonemizer/espeak).
class Phonemes:
    REPO = "facebook/wav2vec2-lv-60-espeak-cv-ft"
    model = vocab = None
    loading = False
    error = None

    @classmethod
    def get(cls):
        if cls.model is None:
            cls.loading = True
            try:
                from huggingface_hub import snapshot_download
                from transformers import Wav2Vec2ForCTC
                d = Path(snapshot_download(cls.REPO, allow_patterns=["*.json", "*.bin"]))
                cls.vocab = {i: t for t, i in json.loads((d / "vocab.json").read_text()).items()}
                cls.model = Wav2Vec2ForCTC.from_pretrained(str(d)).eval()  # CPU: ~0.2 s per word, GPU stays free
                cls.error = None
            except Exception as e:
                cls.error = f"{type(e).__name__}: {e}"
                raise
            finally:
                cls.loading = False
        return cls.model

    @classmethod
    def unload(cls):
        cls.model = None
        gc.collect()
        return {"unloaded": True}


def phonemes(path):
    """IPA phoneme list for an audio file (greedy CTC, repeats collapsed, specials dropped)."""
    import torch
    m = Phonemes.get()
    a = load_mono(path, 16000)
    a = (a - a.mean()) / (a.std() + 1e-7)
    with torch.no_grad():
        ids = m(torch.from_numpy(a)[None]).logits.argmax(-1)[0].tolist()
    out, prev = [], None
    for i in ids:
        if i != prev:
            out.append(Phonemes.vocab.get(i, ""))
        prev = i
    return [t for t in out if t and not t.startswith("<") and t.strip() and t != "|" and not t.isdigit()]


def _ph_norm(p):
    return [x for x in (re.sub("[ːˑˈˌ0-9.ʲ\u032a]", "", t) for t in p) if x]  # length/stress/tone marks off


def ph_cost(x, y):
    """Substitution cost: same sound class (a/ɑ, o/oʊ) 0, two different vowels 0.5, else 1 — the recognizer's
    vowel choice varies between speakers more than consonants do."""
    if x == y:
        return 0
    ax, ay = IPA_ARPA.get(x), IPA_ARPA.get(y)
    if ax and ax == ay:
        return 0
    return 0.5 if ax in ARPA_VOWELS and ay in ARPA_VOWELS else 1


def ph_align(a, b, local=False):
    """Edit distance of phoneme lists a vs b (length marks ignored). local=True: best match of a anywhere in b.
    Returns (distance / len(a), (start, end) of the matched span in b)."""
    a, b = _ph_norm(a), _ph_norm(b)
    prev = [(0 if local else j, j) for j in range(len(b) + 1)]  # (cost, start)
    for i in range(1, len(a) + 1):
        cur = [(i, 0)]
        for j in range(1, len(b) + 1):
            cur.append(min((prev[j][0] + 1, prev[j][1]), (cur[j - 1][0] + 1, cur[j - 1][1]),
                           (prev[j - 1][0] + ph_cost(a[i - 1], b[j - 1]), prev[j - 1][1] if i > 1 else j - 1)))
        prev = cur
    j = min(range(len(b) + 1), key=lambda k: prev[k][0]) if local else len(b)
    return round(prev[j][0] / max(1, len(a), 0 if local else len(b)), 3), (prev[j][1], j)


IPA_ARPA = {"i": "IY", "ɪ": "IH", "ᵻ": "IH", "e": "EY", "eɪ": "EY", "ɛ": "EH", "æ": "AE", "a": "AA", "ɑ": "AA",
            "ɒ": "AA", "ɔ": "AO", "o": "OW", "oʊ": "OW", "əʊ": "OW", "ʊ": "UH", "u": "UW", "ʌ": "AH", "ə": "AH",
            "ɐ": "AH", "ɚ": "ER", "ɜ": "ER", "ɝ": "ER", "aɪ": "AY", "aʊ": "AW", "ɔɪ": "OY", "p": "P", "b": "B",
            "t": "T", "d": "D", "k": "K", "ɡ": "G", "g": "G", "f": "F", "v": "V", "θ": "TH", "ð": "DH", "s": "S",
            "z": "Z", "ʃ": "SH", "ʒ": "ZH", "h": "HH", "tʃ": "CH", "dʒ": "JH", "m": "M", "n": "N", "ŋ": "NG",
            "l": "L", "ɫ": "L", "ɹ": "R", "r": "R", "ɾ": "T", "j": "Y", "w": "W", "x": "K", "ç": "HH"}
ARPA_VOWELS = {"IY", "IH", "EY", "EH", "AE", "AA", "AO", "OW", "UH", "UW", "AH", "ER", "AY", "AW", "OY"}
ARPA_SPELL = {"IY": "ee", "IH": "ih", "EY": "ay", "EH": "eh", "AE": "a", "AA": "ah", "AO": "aw", "OW": "oh",
              "UH": "uu", "UW": "oo", "AH": "uh", "ER": "ur", "AY": "eye", "AW": "ow", "OY": "oy", "TH": "th",
              "DH": "th", "SH": "sh", "ZH": "zh", "HH": "h", "CH": "ch", "JH": "j", "NG": "ng", "Y": "y"}


def ipa_arpa(ph):
    out = []
    for t in _ph_norm(ph):  # multi-char tokens like "ɑɹ", "əl", "ts": greedy longest known prefix
        t = t.replace("\u0303", "")
        while t:
            k = next((k for k in (2, 1) if t[:k] in IPA_ARPA), None)
            if k is None:
                t = t[1:]
                continue
            if not out or out[-1] != IPA_ARPA[t[:k]]:  # CTC sometimes splits one sound in two ("a a")
                out.append(IPA_ARPA[t[:k]])
            t = t[k:]
    first = next((i for i, x in enumerate(out) if x in ARPA_VOWELS), None)  # ponytail: stress = first vowel
    return [x + ("1" if i == first else "0") if x in ARPA_VOWELS else x for i, x in enumerate(out)]


def arpa_respell(arpa):
    """[AA1 S K IH0 M OW0] -> AHS-kih-moh: syllables split before the last consonant between vowels, stressed in caps."""
    syl, cur, cons = [], [], []
    for x in arpa:
        base = re.sub(r"\d", "", x)
        if base in ARPA_VOWELS:
            if cur:
                cur += cons[:-1]
                syl.append(cur)
                cur = cons[-1:]
            else:
                cur = cons
            cur = cur + [x]
            cons = []
        else:
            cons.append(x)
    if cur:
        syl.append(cur + cons)
    spell = lambda s: "".join(ARPA_SPELL.get(re.sub(r"\d", "", x), re.sub(r"\d", "", x).lower()) for x in s)
    return "-".join(spell(s).upper() if any(x.endswith("1") for x in s) else spell(s) for s in syl)


def cmu_ok(s):
    toks = str(s or "").strip("[] ").split()
    return bool(toks) and all(re.sub(r"[012]$", "", t) in set(IPA_ARPA.values()) for t in toks)


def rule_candidates(word, hint):
    """Cheap respellings from the hint ("EE-tahs", "like Eskimo but with Ah") plus the word as written."""
    out, h = [], (hint or "").strip().strip('"')
    like = re.search(r"\blike\s+[\"'“]?([A-Za-z][A-Za-z-]*)", h, re.I)
    if h and len(h.split()) <= 3 and not like:
        out += [(h, "your hint"), (h.replace("-", "").replace(" ", "").capitalize(), "hint, joined")]
    if like:
        out.append((like[1], "hint: sounds like"))
        start = re.search(r"(?:with|starting with)\s+(?:an?\s+)?[\"'“]?([A-Za-z]+)", h[like.end():], re.I)
        if start and re.match(r"[aeiou]", like[1], re.I):
            out.append((re.sub(r"^[aeiouAEIOU]+", start[1].capitalize(), like[1]), "hint: sounds like, new start"))
    out.append((word, "as written"))
    if word.isupper() and len(word) > 1:
        out.append((word.capitalize(), "as a name"))
    return out


LEX_SYSTEM = """You help a text-to-speech app pronounce a word the way the user wants. TTS models read ordinary English spelling, so the word is replaced by a phonetic respelling that any English reader would pronounce the intended way. Return ONE JSON object:
{"respellings": [5 different respellings], "cmu": "<the intended pronunciation in CMU ARPAbet with stress digits, e.g. IY1 T AA0 S>"}
Rules for respellings: plain Latin letters, hyphens between syllables allowed, CAPITALS for the stressed syllable in some of them (e.g. "EE-tahs"), plain readable spellings in others (e.g. "Eetahs"). Never spell the word letter by letter unless the user wants that."""


def lex_director(word, hint, target=None):
    user = f"Word: {word}\nHow it should sound: {hint or '(no hint)'}" + \
        (f"\nPhonemes heard in the user's recording (IPA, from a phoneme recognizer): {' '.join(target)}" if target else "")
    raw, src = director_chat([{"role": "system", "content": LEX_SYSTEM}, {"role": "user", "content": user}],
                             json_mode=True, temperature=0.5, max_new_tokens=250)
    p = parse_json(raw)
    resp = [clean_spoken(x, "qwen3") for x in (p.get("respellings") or []) if isinstance(x, str)]
    cmu = " ".join(str(p.get("cmu") or "").upper().strip("[] ").split())
    return [x for x in resp if x][:6], (cmu if cmu_ok(cmu) else None), src


def trim_silence(src, dst):
    """Cut leading/trailing silence (energy scan, 20 ms frames, keep 60 ms margins). Returns the new duration."""
    a = load_mono(src)
    hop = int(SR * 0.02)
    fr = a[: len(a) // hop * hop].reshape(-1, hop)
    db_ = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-9)
    idx = np.flatnonzero(db_ > max(db_.max() - 40, -60))
    if len(idx):
        a = a[max(0, idx[0] - 3) * hop: min(len(a), (idx[-1] + 4) * hop)]
    write_wav(dst, a)
    return round(len(a) / SR, 2)


def plain_phonemes(ph):
    """IPA -> readable "EE · t · ah · s" (stressed vowel in capitals)."""
    return " · ".join((ARPA_SPELL.get(re.sub(r"\d", "", x), re.sub(r"\d", "", x).lower())).upper() if x.endswith("1")
                      else ARPA_SPELL.get(re.sub(r"\d", "", x), re.sub(r"\d", "", x).lower()) for x in ipa_arpa(ph))


VOWEL_SWAPS = [("ee", "i"), ("ee", "ea"), ("ah", "a"), ("ah", "aa"), ("ah", "o"), ("oh", "o"), ("oh", "oe"),
               ("ih", "i"), ("ih", "e"), ("uh", "u"), ("ay", "ai"), ("oo", "u"), ("eh", "e")]


def mutations(t):
    """Refine-loop variants of a respelling: stress (capitalized syllable), hyphenation on/off, vowel swaps on whole
    vowel groups, a doubled consonant, an added 'h' after a syllable-final vowel."""
    out, low = [], t.lower()
    syl = [x for x in low.split("-") if x]
    if len(syl) > 1:
        out += ["-".join(x.upper() if k == i else x for k, x in enumerate(syl)) for i in range(len(syl))]  # stress
        out.append("".join(syl).capitalize())                                                             # unhyphenate
    elif len(low) > 3:
        m = re.search(r"[aeiouy]+h?(?=[^aeiouy-][aeiouy])", low)                                           # hyphenate
        if m:
            out.append(low[:m.end()].upper() + "-" + low[m.end():])
    keys = {x for pair in VOWEL_SWAPS for x in pair}
    for a, b in VOWEL_SWAPS:
        for x, y in ((a, b), (b, a)):
            for m in re.finditer(re.escape(x), low):
                k, e = m.start(), m.end()
                if (k and low[k - 1] in "aeiou") or (e < len(low) and low[e] in "aeiou") or \
                        any(len(z) > len(x) and low.startswith(z, k) for z in keys):
                    continue  # only whole vowel groups ("ih" is not "i" + h)
                seg = t[k:e]
                yy = y.upper() if seg.isupper() and len(seg) > 1 else y.capitalize() if seg[:1].isupper() else y
                out.append(t[:k] + yy + t[e:])
                break
    m = re.search(r"[aeiou]([bcdfgklmnprstvz])(?=[aeiou])", low)                                           # double
    if m:
        out.append(t[:m.end()] + t[m.start(1)] + t[m.end():])
    m = re.search(r"[aeo](?=-|$)", low)                                                                     # add h
    if m:
        out.append(t[:m.end()] + ("H" if t[m.start()].isupper() else "h") + t[m.end():])
    seen, res = {t}, []
    for x in out:
        if x and x not in seen and re.fullmatch(r"[A-Za-z][A-Za-z -]*", x):
            seen.add(x)
            res.append(x)
    return res


def learn(job, a):
    """One-click "learn this word from my voice": trim -> phonemes -> candidates (phonemes + rules + optional
    director) -> bare-word synthesis -> phoneme edit distance to the recording -> refine loop (mutate the best 2,
    up to 3 rounds, stop at 100 % or when it stops improving) -> top 3 with carrier audio + a generalization check
    (other voices, inside a sentence). Without a recording: candidates are synthesized unranked."""
    word, hint = a["word"], a.get("hint") or ""
    engines = [e for e in a.get("engines") or ["qwen3"] if e in LEX_ENGINES] or ["qwen3"]
    voice_id = a.get("voice_id") or next((v["id"] for v in list_voices() if v.get("ref_text")), None)
    res = {"word": word, "hint": hint, "voice_id": voice_id, "notes": [], "engines": {}, "steps": []}
    at = {"e": 0}  # engine index: progress = (engine index x 7 + step - 1) / (7 x engines), never backwards

    def step(s, k):
        res["steps"].append(s)
        set_phase(job, s, at["e"] * 7 + k - 1, 7 * len(engines))
    target, sample = None, None
    src = (UPLOADS / f"{safe_id(a['upload_id'])}.wav") if a.get("upload_id") else \
        (LEXDIR / safe_id(a["lexicon_id"]) / "sample.wav") if a.get("lexicon_id") else None
    if src is not None:
        if not src.exists():
            raise RuntimeError("recording not found, record the word again")
        step("1/7 trimming silence", 1)
        sample = TMP / f"lex_{job['id']}_sample.wav"
        res["sample_duration"] = trim_silence(src, sample)
        res["sample_url"] = url_for(sample)
        step("2/7 recognizing phonemes", 2)
        target = phonemes(sample)
        if not target:
            raise RuntimeError("no speech found in the recording, record again, a bit louder")
        res.update(sample_phonemes=target, sample_plain=plain_phonemes(target), sample_ipa="".join(_ph_norm(target)))
    step("3/7 building candidate spellings", 3)
    cands, cmus = [], []
    if target:
        arpa = ipa_arpa(target)
        if arpa:
            cands.append((arpa_respell(arpa), "from your recording"))
            cmus.append((f"[{' '.join(arpa)}]", "from your recording · CMU"))
    for t, s in (a.get("previous") or []):  # "Improve match": continue from what was tried before
        cands.append((t, s))
    if a.get("director"):
        try:
            resp, cmu, srcname = lex_director(word, hint, target)
            cands += [(x, "AI director") for x in resp]
            cmus += [(f"[{cmu}]", "AI director · CMU")] if cmu else []
            res["notes"].append(f"director: {srcname}")
        except Exception as e:
            res["notes"].append(f"director unavailable ({str(e)[:120]}), rule-based candidates only")
    cands += rule_candidates(word, hint)
    seen, uniq = set(), []
    for t, s in cands:
        if t and t.lower() not in seen:
            seen.add(t.lower())
            uniq.append((t, s))
    spec_for = lambda engine, vid: {"engine": engine, "mode": "voice", "voice_id": vid, "qwen": {"seed": 7},
                                    "params": {"seed": 7}, "db": {"seed": 7, "steps": 16}, "emotion": "narrator"}

    def synth(engine, t, tag, vid=voice_id, text=None):
        out = TMP / f"lex_{job['id']}_{engine}_{tag}.wav"
        render(spec_for(engine, vid), text or f"{t}.", out, None, lex=[])  # job=None: keep the step text visible
        return out

    def score(ph, local=False):
        if not target:
            return None
        return round(1 - min(1.0, ph_align(target, ph, local=True)[0] if local else ph_align(ph, target)[0]), 3)

    for ei, engine in enumerate(engines):
        at["e"] = ei
        pool = (cmus + uniq) if engine == "omnivoice" else uniq
        tried, n = [], 0

        def run(batch, rnd):
            nonlocal n
            for i, (t, s) in enumerate(batch):
                n += 1
                step(f"4/7 {ENGINE_LABEL[engine]} · round {rnd} · synthesizing “{t}”", 4 + i / len(batch))
                f, fc = synth(engine, t, f"{n}b"), synth(engine, t, f"{n}c", text=CARRIER.format(w=t))
                ph, phc = phonemes(f), phonemes(fc)
                sb, sc = score(ph), score(phc, local=True)
                # score = mean of the bare word and the word inside the carrier sentence (bare TTS words are noisy)
                tried.append({"text": t, "source": s, "round": rnd, "phonemes": ph, "plain": plain_phonemes(ph),
                              "score_bare": sb, "score_sentence": sc, "score": round((sb + sc) / 2, 3) if target else None,
                              "heard_in_sentence": "".join(_ph_norm(phc)[slice(*ph_align(target, phc, local=True)[1])]) if target else None,
                              "bare_url": url_for(f), "carrier_url": url_for(fc)})
        run(pool[:8], 0)
        rounds = [{"round": 0, "best": max((c["score"] or 0) for c in tried)}]
        if target:
            step("5/7 scoring against your recording", 5)
            for rnd in (1, 2, 3):  # 6/7 refine loop
                ranked = sorted(tried, key=lambda c: (-c["score"], -c["score_sentence"]))
                best = ranked[0]["score"]
                if best >= 0.999:
                    break
                have = {c["text"].lower() for c in tried}
                new = [(m, f"refined from “{p['text']}”") for p in ranked[:2] if not p["text"].startswith("[")
                       for m in mutations(p["text"]) if m.lower() not in have][:6]
                if not new:
                    break
                step(f"6/7 refining · round {rnd}: {len(new)} variants of the best two", 6)
                run(new, rnd)
                now = max(c["score"] for c in tried)
                rounds.append({"round": rnd, "best": now, "tried": len(new)})
                if now <= best:
                    break
            tried.sort(key=lambda c: (-c["score"], -c["score_sentence"]))  # tie: the word as used in a sentence wins
        top = tried[:3] if target else tried
        if target and top:  # 7/7 generalization of the winner: two other voices, bare word + inside a new sentence
            c, gen = top[0], {"voices": {}}
            others = [v["id"] for v in list_voices() if v.get("ref_text") and v["id"] != voice_id][:2]
            for vid in others:
                step(f"7/7 checking “{c['text']}” with {get_voice(vid)['name']}", 7)
                sent = f"Our team at {c['text']} builds tools for engineers."
                gen["voices"][vid] = {"name": get_voice(vid)["name"],
                                      "bare": score(phonemes(synth(engine, c["text"], f"gen_{vid}_b", vid))),
                                      "sentence": score(phonemes(synth(engine, c["text"], f"gen_{vid}_s", vid, sent)), True)}
            c["generalization"] = gen
        res["engines"][engine] = {"top": top, "tried": tried, "rounds": rounds,
                                  "best": top[0]["text"] if top else None,
                                  "best_score": top[0]["score"] if top and target else None}
    return res


def pron_check(path, hits):
    """Approximate per-word check: best fuzzy match of each taught word's phonemes inside the take's phonemes."""
    ph = phonemes(path)
    out = []
    for e in lex_entries():
        if e["word"] in hits and e.get("phonemes"):
            d, (a, b) = ph_align(e["phonemes"], ph, local=True)
            out.append({"word": e["word"], "expected": "".join(e["phonemes"]), "heard": "".join(_ph_norm(ph)[a:b]),
                        "score": round(1 - min(1, d), 3)})
    return {"phonemes": "".join(ph), "words": out}


# ---------------------------------------------------------------- settings + AI director (Gemma in DramaBox)
def get_settings():
    s = {"director": "gemma"}  # Gemma 3 12B (bundled with DramaBox) is the only director
    if SETTINGS.exists():
        s.update(read_json(SETTINGS))
    return s


def director_chat(messages, json_mode=False, max_new_tokens=700, temperature=0.6):
    """Returns (text, source). Always Gemma 3 12B inside the DramaBox worker (auto-starts/loads it)."""
    DBOX.ensure()
    r = DBOX.post("/chat", {"messages": messages, "json": json_mode, "max_new_tokens": max_new_tokens,
                            "temperature": temperature}, timeout=900)
    return r["text"], f"gemma-3-12b ({r['source']}, {r['tok_per_s']} tok/s)"


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        raise ValueError(f"director did not return JSON: {text[:200]}")
    return json.loads(text[a:b + 1])


DIRECTIONS = {  # mild stage directions used by the rule-based splitter, per emotion
    "warm": ["{P} takes a breath.", "{P} smiles softly.", "A short pause."],
    "joyful": ["{P} laughs softly, \"Hehehe.\"", "{P} takes a quick breath.", "{P} grins."],
    "excited": ["{P} gasps for breath.", "{P} laughs, \"Hahaha.\"", "{P} speeds up."],
    "tender": ["{P} takes a soft breath.", "{Pp} voice softens.", "A gentle pause."],
    "sad": ["{P} sighs deeply.", "A long pause.", "{Pp} voice cracks."],
    "tearful": ["{P} sniffles.", "{Pp} voice cracks.", "A long, shaky breath."],
    "angry": ["{P} exhales sharply.", "A tense pause.", "{Pp} voice rises."],
    "nervous": ["{P} swallows.", "A hesitant pause.", "{P} takes a shaky breath."],
    "whispering": ["{Pp} voice drops to a whisper.", "A soft breath.", "A long pause."],
    "sarcastic": ["{P} scoffs.", "A dry pause.", "{P} chuckles, \"Heh.\""],
    "tired": ["{P} sighs.", "A slow pause.", "{P} yawns softly."],
    "awestruck": ["{P} breathes in slowly.", "A hushed pause.", "{Pp} voice drops to a whisper."],
    "playful": ["{P} giggles, \"Hehehe.\"", "{P} takes a breath.", "{P} teases."],
    "narrator": ["A measured pause.", "{P} takes a breath.", "A short pause."],
}


def split_dialogue(text, k=3):
    """Split dialogue into 2..k parts at sentence boundaries (comma or middle word as last resort)."""
    sents = [s for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s]
    if len(sents) < 2:
        words = text.split()
        if len(words) < 4:
            return [text.strip()]
        commas = [i for i, w in enumerate(words[:-1]) if w.endswith(",")]
        cut = min(commas, key=lambda i: abs(i - len(words) / 2)) + 1 if commas else len(words) // 2
        return [" ".join(words[:cut]), " ".join(words[cut:])]
    k = min(k, len(sents))
    size = len(sents) / k
    return [" ".join(sents[round(i * size): round((i + 1) * size)]) for i in range(k)]


def rule_based_scene(start, text, emotion, female=True):
    parts = split_dialogue(text.replace('"', "'"))
    dirs = [d.format(P="She" if female else "He", Pp="Her" if female else "His")
            for d in DIRECTIONS.get(emotion or "warm", DIRECTIONS["warm"])]
    out = f'{start}, "{parts[0]}"'
    for i, p in enumerate(parts[1:]):
        out += f' {dirs[i % len(dirs)]} "{p}"'
    return out


def dialogue_ok(prompt, text):
    """>=2 quoted segments with words, and the quoted words equal the passage words (sounds ignored)."""
    segs = [q for q in quoted(prompt) if norm_words(q)]
    return len(segs) >= 2 and norm_words(" ".join(quoted(prompt))) == norm_words(text)


DB_SYSTEM = """You are a voice director for DramaBox, an expressive text-to-speech model that acts out a scene prompt.
Rewrite the passage as ONE scene prompt in this format:
<speaker description>, "<dialogue part 1>" <stage direction> "<dialogue part 2>" <stage direction> "<dialogue part 3>"
Rules:
- Begin with exactly this speaker description: {start}
- Split the dialogue into 2 to 4 quoted parts at natural sentence boundaries.
- Between parts add one short stage direction OUTSIDE quotes, third person: She takes a breath. / She laughs softly, "Hehehe." / Her voice drops to a whisper. / She sighs. / A long pause. / Her voice cracks.
- Inside quotes copy the passage words EXACTLY and in order. Never add, drop, reorder or change a word. The only extra things allowed inside quotes are sounds: "Hahaha", "Hehehe", "Mmm", "Hmm".
- Never put Ahem, Pfft, Sigh, Gasp or Cough inside quotes.
- Output only the prompt on one line, nothing else.

Example passage: I can't believe it. You actually came back. I thought I'd never see you again.
Example output: A young American woman in her early twenties with a soft, warm voice speaks tenderly, soft and affectionate, "I can't believe it." She takes a breath. "You actually came back." She laughs softly, "Hehehe." Her voice drops to a whisper. "I thought I'd never see you again." """


def direct_dramabox(text, voice, emotion, arc="", scene=""):
    """Director-written DramaBox scene prompt with a deterministic check; rule-based fallback when it fails."""
    female = (voice or {}).get("gender", "female") != "male"
    start = dramabox_prompt(voice, emotion, "", scene).rsplit(",", 1)[0]
    user = f"Emotion / delivery: {emotion}." + (f" Emotional arc: {arc}." if arc else "") + f"\n\nPassage: {text}"
    src, raw = "rule-based", ""
    try:
        raw, src = director_chat(with_character([{"role": "system", "content": DB_SYSTEM.format(start=start)},
                                                 {"role": "user", "content": user}], voice), temperature=0.4, max_new_tokens=600)
        out = " ".join(raw.replace("“", '"').replace("”", '"').strip().strip("`").split())
        if not out.startswith(start) and '"' in out:
            out = f"{start}, {out[out.index(chr(34)):]}"
    except Exception as e:
        out, raw = "", f"(director unavailable: {e})"
    if dialogue_ok(out, text):
        return {"result": out, "source": src, "checked": True, "fallback": False}
    return {"result": rule_based_scene(start, text, emotion, female), "source": src, "checked": True,
            "fallback": True, "director_raw": raw[:1500]}


def direct_qwen3(text, voice, emotion, arc=""):
    base = (voice or {}).get("qwen3_description") or (voice or {}).get("description") or \
        "A young American woman in her early twenties with a natural, warm voice"
    sys_ = ("You write voice descriptions for Qwen3-TTS VoiceDesign, which voices text from a free-text description "
            "of the speaker and delivery. Keep the speaker identity from the base description and add delivery for "
            "this passage: pace (relaxed, unhurried), breaths, pauses, emotion, smiles or sighs. One paragraph, at "
            "most 70 words, plain prose, no quotes. Output only the description.")
    out, src = director_chat(with_character([{"role": "system", "content": sys_}, {"role": "user", "content":
                              f"Base description: {base}\nEmotion: {emotion}." + (f" Arc: {arc}." if arc else "") +
                              f"\nPassage: {text}"}], voice), temperature=0.6, max_new_tokens=200)
    return {"result": out.strip().strip('"'), "source": src}


def direct_omni(text, emotion, arc="", voice=None):
    sys_ = ("You prepare text for an expressive TTS model. Insert a few non-verbal tags where they fit the delivery "
            "(at least one, at most three). Allowed tags only: " + " ".join(f"[{t}]" for t in TAGS) + ". Do not "
            "change, add or remove any other word or punctuation. Use at most one tag per sentence. Output only "
            "the resulting text.")
    out, src = director_chat(with_character([{"role": "system", "content": sys_}, {"role": "user", "content":
                              f"Emotion / delivery: {emotion}." + (f" Emotional arc: {arc}." if arc else "") +
                              f"\n\nPassage:\n{text}"}], voice), temperature=0.4, max_new_tokens=600)
    return {"result": out.strip().strip("`").strip(), "source": src}


PROFILE_SYSTEM = """You design voice profiles for a narration studio. The user gives a loose idea. Unless the idea says otherwise the speaker is a young adult American woman (early twenties). Return ONE JSON object with exactly these keys:
"name": a short memorable first name,
"qwen3_description": 40-80 words for a voice-design TTS model: age, American accent, timbre (warm/husky/airy/bright...), pitch, pace (relaxed, unhurried), natural breaths, pauses, little laughs or sighs where fitting, emotional colour, and "not like a narrator" unless narration is the idea,
"dramabox_description": one sentence like "A young American woman in her early twenties with a warm, slightly husky voice",
"reference_script": 26-34 spoken words (10-12 seconds) the voice reads as its reference: include an ellipsis pause "...", a question, a breath point, a soft laugh written as "haha" or a smile moment, mixed short and long sentences. Only words that are spoken: no brackets, no parentheses, no stage directions,
"preview_line": 6-10 spoken words introducing the voice by name, e.g. "Hey... I'm Nova. Let's tell your story.",
"tags": 3-5 lowercase tags."""


def voice_profile(idea, voice=None):
    raw, src = director_chat(with_character([{"role": "system", "content": PROFILE_SYSTEM},
                                             {"role": "user", "content": f"Idea: {idea}"}], voice), json_mode=True,
                             temperature=0.7, max_new_tokens=500)
    p = parse_json(raw)
    strip = lambda s: re.sub(r"\s+", " ", re.sub(r"[\(\[\*][^\)\]\*]*[\)\]\*]", "", str(s or ""))).strip()
    name = strip(p.get("name")).split()[0][:24] if strip(p.get("name")) else "Nova"
    out = {"name": name,
           "qwen3_description": strip(p.get("qwen3_description"))[:700],
           "dramabox_description": strip(p.get("dramabox_description")).rstrip(".")[:240],
           "reference_script": strip(p.get("reference_script"))[:400] or REF_SENTENCE,
           "preview_line": strip(p.get("preview_line"))[:120] or f"Hey... I'm {name}. Let's tell your story.",
           "tags": [str(t).strip().lower()[:20] for t in (p.get("tags") or []) if str(t).strip()][:6]}
    n = len(out["reference_script"].split())
    warn = None if 20 <= n <= 40 else f"reference_script has {n} words (aim for 26 to 34 for ~10 to 12 s)"
    return {"profile": out, "source": src, "warning": warn, "raw": raw[:2000]}


TUNE_SYSTEM = """You are a TTS tuning assistant. You get the engine, its current settings, an automatic analysis of the latest take and the user's feedback. Propose the smallest set of changes that addresses the feedback. Return ONE JSON object:
{{"changes": {{<param>: <value>}}, {extra}"explanation": "<one or two sentences>"}}
Only these params exist for this engine (name: min..max, default): {params}.
Never invent other params. Use {{}} for changes if no parameter helps.
{notes}"""


def tune_proposal(clip, take, feedback):
    engine = take.get("engine") or clip.get("engine") or DEFAULT_ENGINE
    path = OUTPUTS / take["_pid"] / "takes" / take["file"]
    metrics = analyze(path, intended_text(clip, take), True, take.get("normalized"), take.get("lang") or "en")
    if engine == "dramabox":
        spec = {**DB_PARAMS, "emotion": None}
        cur = {**{k: s[3] for k, s in DB_PARAMS.items() if s[3] is not None}, **clip.get("db", {}),
               "emotion": clip.get("emotion")}
        extra = '"revised_prompt": "<full revised scene prompt, same quoted words>", '
        notes = ("emotion must be one of: " + ", ".join(EMOTIONS) + ". In revised_prompt keep every quoted word "
                 "unchanged; change only the speaker description and stage directions (breaths, sighs, pauses, "
                 "laughs). More steps = cleaner, slower; duration_multiplier > 1 = slower, more pauses.")
        ctx = f"Current scene prompt: {take.get('prompt') or clip.get('db_prompt')}"
    elif engine == "qwen3":
        spec = dict(QWEN_PARAMS)
        cur = {**{k: s[3] for k, s in QWEN_PARAMS.items() if s[3] is not None}, **clip.get("qwen", {})}
        design = clip.get("mode") == "design"
        extra = ('"revised_description": "<revised voice + delivery description>", ' if design else "") + \
            '"revised_text": "<same words, only punctuation changed: commas, ellipses, full stops for pauses>", '
        notes = ("Qwen3 has NO speed parameter: pace and pauses come from punctuation (ellipses, commas, sentence "
                 "breaks) " + ("and from the description (e.g. 'slow, unhurried pace with natural breaths'). " if
                               design else "and from the voice's reference recording (library voice, clone mode). ") +
                 "Lower temperature = steadier, less expressive; higher = more varied. A new seed gives a different "
                 "take. For feedback about speed, rushing, pauses or breaths, ALWAYS return revised_text: the same "
                 "words with added ellipses (...) and commas at natural breath points and full stops between "
                 "thoughts; that is the strongest lever. revised_text must keep every word identical.")
        ctx = (f"Current description: {clip.get('instruct')}\n" if design else "") + f"Current text: {clip.get('text')}"
    else:
        spec = {**OMNI_PARAMS, "speed": (float, 0.5, 1.5, 1.0)}
        cur = {**{k: s[3] for k, s in OMNI_PARAMS.items() if s[3] is not None}, **clip.get("params", {}),
               "speed": clip.get("speed") or OMNI_LIBRARY_SPEED}
        extra = ""
        notes = "speed < 1 is slower. More num_step = cleaner. Higher guidance_scale = closer to the voice prompt."
        ctx = f"Text: {clip.get('text')}"
    plist = ", ".join(f"{k}: {s[1]}..{s[2]} (default {s[3]})" if s else f"{k}: one of the emotions" for k, s in spec.items())
    user = (f"Engine: {engine}\nCurrent settings: {json.dumps(cur)}\n{ctx}\n"
            f"Analysis of the take: {json.dumps(metrics)}\n(wpm = words per minute; relaxed narration is ~130-150 wpm; "
            f"wer = transcript word error rate vs intended words)\nUser feedback: {feedback}")
    cv = get_voice(clip["voice_id"]) if clip.get("voice_id") and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,80}", clip["voice_id"]) \
        and (VOICES / clip["voice_id"] / "voice.json").exists() else None
    raw, src = director_chat(with_character([{"role": "system", "content": TUNE_SYSTEM.format(params=plist, extra=extra, notes=notes)},
                                             {"role": "user", "content": user}], cv), json_mode=True, temperature=0.3, max_new_tokens=600)
    p = parse_json(raw)
    changes = dict(p.get("changes") or {})
    rejected = []
    emo = changes.pop("emotion", None)
    if emo is not None:
        if engine == "dramabox" and emo in EMOTIONS:
            pass
        else:
            rejected.append(f"emotion: {emo!r} not allowed")
            emo = None
    num_spec = {k: s for k, s in spec.items() if s}
    clean, rej = clean_params(changes, num_spec, strict=True)
    rejected += rej
    if emo:
        clean["emotion"] = emo
    out = {"engine": engine, "changes": clean, "current": {k: cur.get(k) for k in clean},
           "explanation": str(p.get("explanation") or "")[:600], "rejected": rejected, "metrics": metrics,
           "source": src}
    rp = (p.get("revised_prompt") or "").strip()
    if engine == "dramabox" and rp:
        rp = " ".join(rp.replace("“", '"').replace("”", '"').split())
        if dialogue_ok(rp, intended_text(clip, take)):
            out["revised_prompt"] = rp
        else:
            rejected.append("revised_prompt: changed the dialogue words, dropped")
    if engine == "qwen3" and clip.get("mode") == "design" and (p.get("revised_description") or "").strip():
        out["revised_description"] = p["revised_description"].strip()[:700]
    rt = (p.get("revised_text") or "").strip()
    if engine == "qwen3" and rt and rt != clip.get("text"):
        if norm_words(rt) == norm_words(clip.get("text")):
            out["revised_text"] = rt
        else:
            rejected.append("revised_text: changed words, dropped")
    return out


DIRECT_ALL_SYSTEM = """You are the voice director for a narrated video. You get numbered clips of one passage and the user's intent. For EVERY clip choose:
- "engine": "qwen3" (natural, breathy narration) or "dramabox" (acted emotion: laughs, sighs, crying, whispering, big emotion shifts). Prefer qwen3 for calm narration and dramabox only where the emotion really needs acting.
- "emotion": one of {emotions}
- for dramabox clips "prompt": a scene prompt in the format  {start_hint}, "<dialogue part>" <stage direction> "<dialogue part>"  with 2-4 quoted parts that contain the clip words EXACTLY and in order, stage directions outside quotes (She takes a breath. / She sighs. / Her voice drops to a whisper. / She laughs softly, "Hehehe.").
- for qwen3 clips "note": a few words on delivery.
Return ONE JSON object: {{"clips": [{{"n": 1, "engine": "...", "emotion": "...", "prompt": "...", "note": "..."}}, ...]}}"""


def direct_all(pr, intent):
    clips = pr["clips"]
    v = next((get_voice(c["voice_id"]) for c in clips if c.get("voice_id") and (VOICES / c["voice_id"]).exists()), None)
    start = dramabox_prompt(v, "<emotion phrase>", "").rsplit(",", 1)[0]
    listing = "\n".join(f"{i + 1}. {(c.get('speaker') or '') + ': ' if c.get('speaker') else ''}{c['text']}" for i, c in enumerate(clips))
    cast = [get_voice(x) for x in dict.fromkeys(c.get("voice_id") for c in clips if c.get("voice_id"))
            if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,80}", x) and (VOICES / x / "voice.json").exists()]
    raw, src = director_chat(with_character([{"role": "system", "content": DIRECT_ALL_SYSTEM.format(
        emotions=", ".join(EMOTIONS), start_hint=start)}, {"role": "user", "content":
        f"Intent: {intent or 'natural, emotionally honest narration'}\n\nClips:\n{listing}"}], *cast),
        json_mode=True, temperature=0.4, max_new_tokens=min(3000, 250 * len(clips) + 200))
    got = {int(x.get("n", 0)): x for x in (parse_json(raw).get("clips") or []) if isinstance(x, dict)}
    out = []
    for i, c in enumerate(clips):
        x = got.get(i + 1, {})
        eng = x.get("engine") if x.get("engine") in ("qwen3", "dramabox", "omnivoice") else "qwen3"
        emo = x.get("emotion") if x.get("emotion") in EMOTIONS else "warm"
        item = {"clip": c["id"], "n": i + 1, "engine": eng, "emotion": emo, "note": str(x.get("note") or "")[:200]}
        if eng == "dramabox":
            cv = get_voice(c["voice_id"]) if c.get("voice_id") and (VOICES / c["voice_id"]).exists() else v
            st = dramabox_prompt(cv, emo, "").rsplit(",", 1)[0]
            p = " ".join(str(x.get("prompt") or "").replace("“", '"').replace("”", '"').split())
            if '"' in p:
                p = f"{st}, {p[p.index(chr(34)):]}"
            ok = dialogue_ok(p, c["text"])
            item.update(prompt=p if ok else rule_based_scene(st, c["text"], emo,
                                                             (cv or {}).get("gender", "female") != "male"),
                        fallback=not ok)
        out.append(item)
    return {"proposals": out, "source": src}


# ---------------------------------------------------------------- style sliders (generation-side, engine-aware)
STYLE_KEYS = ("pace", "energy", "warmth", "breathiness", "pitch", "expressiveness", "pauses")  # each -1..+1, 0 = neutral
STYLE_WORDS = {  # (negative phrase, positive phrase) for descriptions (Qwen3 VoiceDesign, DramaBox speaker description)
    "pace": ("a slow, unhurried pace", "a brisk, quick pace"),
    "energy": ("calm, low-key energy", "lively, high energy"),
    "warmth": ("a cool, neutral tone", "a warm, friendly tone"),
    "breathiness": ("a clear, crisp voice with no breathiness", "a breathy, airy voice with audible breaths"),
    "pitch": ("a lower-pitched voice", "a higher-pitched voice"),
    "expressiveness": ("even, restrained intonation", "highly expressive, animated intonation"),
    "pauses": ("few pauses, a flowing delivery", "long, thoughtful pauses between phrases"),
}
CLONE_REASON = "a cloned library voice keeps the timbre of its reference, use “Make a variant voice”, or the Finish sliders"


def clean_style(st):
    out = {}
    for k in STYLE_KEYS:
        try:
            x = round(max(-1.0, min(1.0, float((st or {}).get(k) or 0))), 2)
        except (TypeError, ValueError):
            continue
        if x:
            out[k] = x
    return out


def style_phrases(st, keys=STYLE_KEYS):
    return ", ".join(("slightly " if abs(v) < 0.5 else "") + STYLE_WORDS[k][v > 0] for k in keys
                     if (v := st.get(k)) and k in STYLE_WORDS)


def repunctuate(text, pauses):
    """Pause length via punctuation: + turns commas/full stops into ellipses, - turns ellipses into commas."""
    if pauses >= 0.6:
        return re.sub(r"(?<=\w)([,.;:])(?=\s)", "...", text)
    if pauses >= 0.25:
        return re.sub(r"(?<=\w),(?=\s)", "...", text)
    if pauses <= -0.25:
        return re.sub(r"\s*(\.\.\.|…)\s*", ", ", text).replace(", ,", ",")
    return text


def style_plan(engine, mode, st, base=""):
    """What the sliders really do for this engine/mode: {description, params, text_rule, tempo, disabled{k: reason}}."""
    st = clean_style(st)
    plan = {"engine": engine, "mode": mode, "params": {}, "disabled": {}, "tempo": 1.0, "description": None,
            "text_rule": None}
    pace, expr, pauses = st.get("pace", 0), st.get("expressiveness", 0), st.get("pauses", 0)
    if engine == "qwen3" and mode == "design":
        ph = style_phrases(st)
        plan["description"] = ". ".join(x for x in ((base or "").strip().rstrip("."), "Delivery: " + ph if ph else "") if x) + "." if (base or ph) else ""
        plan["params"]["temperature"] = round(0.9 + 0.25 * expr, 2)
    elif engine == "qwen3":
        plan["tempo"] = round(1 + 0.2 * pace, 3)
        plan["params"].update(temperature=round(0.9 + 0.25 * expr, 2), top_p=round(1.0 - 0.15 * max(0, -expr), 2))
        plan["text_rule"] = "pauses" if pauses else None
        for k in ("energy", "warmth", "breathiness", "pitch"):
            plan["disabled"][k] = CLONE_REASON
    elif engine == "dramabox":
        ph = style_phrases(st, ("energy", "warmth", "breathiness", "pitch"))
        plan["description"] = ph or None
        plan["params"].update(duration_multiplier=round(1.1 - 0.25 * pace, 3), cfg_scale=round(2.5 - 0.8 * expr, 2),
                              stg_scale=round(1.5 + 0.6 * expr, 2))
        plan["text_rule"] = "stage pauses" if pauses > 0.25 else None
        if pauses < 0:
            plan["disabled"]["pauses"] = "DramaBox adds pauses from stage directions; below 0 there is nothing to remove"
    else:  # omnivoice
        plan["params"].update(position_temperature=round(5.0 + 3 * expr, 2), class_temperature=round(max(0.0, 0.4 * expr), 2))
        plan["speed_factor"] = round(1 + 0.25 * pace, 3)
        plan["text_rule"] = "pauses" if pauses else None
        if mode == "design":
            plan["disabled"].update(energy="OmniVoice design has no energy attribute",
                                    warmth="OmniVoice design has no warmth attribute")
            if st.get("breathiness", 0) < 0.6:
                plan["disabled"]["breathiness"] = "only the far right does something here: it switches to the whisper style"
        else:
            for k in ("energy", "warmth", "breathiness", "pitch"):
                plan["disabled"][k] = "a library voice keeps its reference timbre, use the Finish sliders for pitch/warmth"
    plan["style"] = {k: v for k, v in st.items() if k not in plan["disabled"]}
    return plan


def style_attrs(instruct, st):
    """OmniVoice design attributes from Pitch / Breathiness."""
    a = [x.strip() for x in (instruct or "").split(",") if x.strip() and not x.strip().endswith("pitch")
         and x.strip() != "whisper"]
    p = st.get("pitch", 0)
    if p:
        a.append({-2: "very low pitch", -1: "low pitch", 1: "high pitch", 2: "very high pitch"}[
            (-2 if p <= -0.75 else -1) if p < 0 else (2 if p >= 0.75 else 1)])
    if st.get("breathiness", 0) >= 0.6:
        a.append("whisper")
    return ", ".join(a)


# ---------------------------------------------------------------- finish sliders (ffmpeg post-processing, non-destructive)
FINISH = {  # key: (min, max, default, recommended (lo, hi))
    "tempo": (0.8, 1.2, 1.0, (0.92, 1.08)), "pitch": (-3.0, 3.0, 0.0, (-1.5, 1.5)),
    "warmth": (-6.0, 6.0, 0.0, (-3, 4)), "air": (-6.0, 6.0, 0.0, (-3, 4)), "deess": (0.0, 1.0, 0.0, (0, 0.6)),
    "loudness": (-30.0, -12.0, 0.0, (-19, -14)), "room": (0.0, 1.0, 0.0, (0, 0.35)),
    "max_pause": (0.15, 2.0, 0.0, (0.3, 1.0)),
}  # loudness 0 / max_pause 0 = off. No breath slider: no credible ffmpeg-only way to find breaths.


def clean_finish(f):
    out = {}
    for k, (lo, hi, d, _) in FINISH.items():
        try:
            x = float((f or {}).get(k, d) or 0)
        except (TypeError, ValueError):
            continue
        if k in ("loudness", "max_pause") and not x:
            continue  # 0 = off
        x = round(max(lo, min(hi, x)), 3)
        if x != d:
            out[k] = x
    return out


def finish_chain(f):
    """ffmpeg -af chain for the Finish sliders (order: tighten, tempo/pitch, EQ, de-ess, room, loudness)."""
    f, ch = clean_finish(f), []
    if f.get("max_pause"):
        g = f["max_pause"]
        ch.append(f"silenceremove=start_periods=1:start_threshold=-50dB:stop_periods=-1:stop_duration={g}:"
                  f"stop_threshold=-45dB:stop_silence={g}")
    ratio = 2 ** (f.get("pitch", 0) / 12)
    if f.get("pitch"):  # resample trick: pitch moves with formants (no rubberband in this ffmpeg build)
        ch += [f"asetrate={round(SR * ratio)}", f"aresample={SR}"]
    tempo = f.get("tempo", 1.0) / ratio
    if abs(tempo - 1) > 1e-3:
        ch.append(f"atempo={tempo:.4f}")
    if f.get("warmth"):
        ch.append(f"lowshelf=f=220:g={f['warmth']}")
    if f.get("air"):
        ch.append(f"highshelf=f=6500:g={f['air']}")
    if f.get("deess"):
        ch.append(f"deesser=i={f['deess']}:m=0.5:f=0.5:s=o")
    if f.get("room"):
        r = f["room"]
        ch.append(f"aecho=0.85:0.9:23|41|67:{0.35 * r:.3f}|{0.25 * r:.3f}|{0.15 * r:.3f}")
    if f.get("loudness"):
        ch.append(f"loudnorm=I={f['loudness']}:TP=-1.5:LRA=11")
    return ch


def apply_finish(src, f):
    """Derived file next to the raw take (takes/fx/<stem>.<hash>.wav); the raw take is never touched."""
    ch = finish_chain(f)
    if not ch:
        return Path(src)
    h = hashlib.md5(";".join(ch).encode()).hexdigest()[:10]
    out = Path(src).parent / "fx" / f"{Path(src).stem}.{h}.wav"
    if not out.exists() or out.stat().st_mtime < Path(src).stat().st_mtime:
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_name(out.stem + ".part.wav")
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", ",".join(ch), "-ar", str(SR), "-ac", "1",
                            str(tmp)], capture_output=True, text=True)
        if r.returncode:
            raise HTTPException(500, "ffmpeg: " + r.stderr[-300:])
        os.replace(tmp, out)
    return out


def measure(path):
    """duration, integrated loudness (EBU R128), median pitch — for before/after."""
    import torch, torchaudio
    r = subprocess.run(["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.findall(r"^\s+I:\s+(-?[\d.]+) LUFS", r.stderr, re.M)
    a = load_mono(path)
    f0 = torchaudio.functional.detect_pitch_frequency(torch.from_numpy(a).unsqueeze(0), SR).squeeze().numpy()
    f0 = f0[(f0 > 60) & (f0 < 500)]
    return {"duration": round(len(a) / SR, 2), "lufs": float(m[-1]) if m else None,
            "pitch_hz": round(float(np.median(f0)), 1) if len(f0) else None}


def effective(clip, key):
    """Voice-level defaults (voice.json style/finish) overridden per clip."""
    vid = clip.get("voice_id")
    v = get_voice(vid) if vid and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,80}", vid) and (VOICES / vid / "voice.json").exists() else {}
    return {**(v.get(key) or {}), **(clip.get(key) or {})}


# ---------------------------------------------------------------- job queue (single GPU worker, persisted in SQLite)
RUNNERS = {}  # kind -> fn(job, args): jobs are stored as (kind, JSON args) so queued work survives a restart
FINISHED = ("done", "error", "cancelled", "interrupted")
WAKE = threading.Event()
LAST = {"engine": None}
DEFAULT_RTF = {"qwen3": 1.0, "omnivoice": 0.3, "dramabox": 1.5}  # seconds of compute per second of audio (guess)


def runner(kind):
    def deco(fn):
        RUNNERS[kind] = fn
        return fn
    return deco


def job_dict(r):
    d = dict(r)
    meta = json.loads(d.pop("meta") or "{}")
    d.pop("args", None)
    d.pop("log", None)  # big: served by /api/jobs/{id}/log only
    d.pop("error_detail", None)
    d["result"] = json.loads(d["result"]) if d["result"] else None
    d["duration_s"] = round(d["finished"] - d["started"], 1) if d.get("finished") and d.get("started") else None
    return {**meta, **d}


def get_job(jid):
    r = dbq("SELECT * FROM jobs WHERE id=?", (jid,))
    return job_dict(r[0]) if r else None


def submit(kind, args=None, label="", engine=None, **meta):
    jid = uuid.uuid4().hex[:12]
    with _lock:
        pos = (dbq("SELECT max(pos) m FROM jobs")[0]["m"] or 0) + 1
        dbx("INSERT INTO jobs(id, kind, label, status, pos, engine, args, meta, created) VALUES(?,?,?,?,?,?,?,?,?)",
            (jid, kind, label[:120], "queued", pos, engine, json.dumps(args or {}), json.dumps(meta), time.time()))
    WAKE.set()
    return get_job(jid)


def next_job():
    """First queued item by position. Smart order: prefer the next item on the engine that is already warm, but never
    jump ahead of an earlier queued item of the same project (clip order inside a project is kept)."""
    if kv_get("queue_paused", False):
        return None
    rows = dbq("SELECT id, engine, meta FROM jobs WHERE status='queued' ORDER BY pos")
    if not rows:
        return None
    if kv_get("smart_order", True) and LAST["engine"] and rows[0]["id"] != kv_get("manual_head"):  # user's pick wins
        seen = set()
        for r in rows:
            proj = json.loads(r["meta"] or "{}").get("project")
            if r["engine"] == LAST["engine"] and not (proj and proj in seen):
                return r["id"]
            if proj:
                seen.add(proj)
    return rows[0]["id"]


def queue_finished():
    if kv_get("unload_when_done", False):
        for w in WORKERS.values():
            if w.health()["online"]:
                _quiet(lambda: w.post("/unload", None, timeout=60))
        Omni.unload()
        Phonemes.unload()
    if kv_get("notify", False):
        subprocess.run(["osascript", "-e", 'display notification "Generation queue finished" with title "Hush"'],
                       capture_output=True, timeout=10)


def run_one(jid):
    """Claim one queued job and run it to done / error. False if someone else claimed (or cancelled) it first."""
    if not dbx("UPDATE jobs SET status='running', started=?, phase=NULL, progress=NULL WHERE id=? AND status='queued'",
               (time.time(), jid)):
        return False
    r = dbq("SELECT * FROM jobs WHERE id=?", (jid,))[0]
    job = job_dict(r)
    job_log(jid, "started")
    try:
        res = RUNNERS[r["kind"]](job, json.loads(r["args"] or "{}"))
        dbx("UPDATE jobs SET status='done', result=?, phase=NULL, progress=1, finished=? WHERE id=?",
            (json.dumps(res, default=str, ensure_ascii=False), time.time(), jid))
        job_log(jid, "done")
    except Exception as e:
        msg = (str(e) or type(e).__name__).strip()
        dbx("UPDATE jobs SET status='error', error=?, error_detail=?, phase=NULL, finished=? WHERE id=?",
            (msg.splitlines()[0][:300] if msg else type(e).__name__, traceback.format_exc()[-DETAIL_CHARS:], time.time(), jid))
        job_log(jid, f"error: {msg}")
    LAST["engine"] = r["engine"] or LAST["engine"]
    return True


def worker():
    busy = False
    while True:
        try:  # the single GPU thread must never die
            jid = next_job()
            if not jid:
                if busy:
                    busy = False
                    _bg(queue_finished)
                WAKE.wait(1)
                WAKE.clear()
                continue
            if not run_one(jid):
                continue
            busy = True
            # ponytail: keep the newest 500 finished jobs; history of generations lives in the takes table anyway
            dbx("DELETE FROM jobs WHERE status IN ('done','error','cancelled','interrupted') AND id NOT IN "
                "(SELECT id FROM jobs WHERE status IN ('done','error','cancelled','interrupted') ORDER BY finished DESC LIMIT 500)")
        except Exception as e:
            print("job worker:", repr(e), flush=True)
            time.sleep(1)


def recover_jobs():
    """A job that was running when the server stopped: re-queue it (default) or mark it interrupted."""
    mode = kv_get("on_restart", "requeue")
    dbx("UPDATE jobs SET status=?, phase=NULL, started=NULL WHERE status='running'",
        ("queued" if mode == "requeue" else "interrupted",))


def rtf_by_engine():
    out = {}
    for r in dbq("SELECT engine, started, finished, result FROM jobs WHERE status='done' AND kind IN ('clip','quick') "
                 "ORDER BY finished DESC LIMIT 60"):
        d = (json.loads(r["result"] or "{}") or {}).get("duration")
        if d and r["engine"]:
            out.setdefault(r["engine"], []).append((r["finished"] - r["started"]) / d)
    return {e: round(float(np.median(out[e])), 2) if out.get(e) else DEFAULT_RTF.get(e, 1.0)
            for e in set(DEFAULT_RTF) | set(out)}


# ---------------------------------------------------------------- voices
def voice_dir(vid):
    return VOICES / safe_id(vid)


def get_voice(vid):
    p = voice_dir(vid or "") / "voice.json"
    if not p.exists():
        raise HTTPException(404, f"voice not found: {vid}")
    return read_json(p)


def voice_public(v):
    d = VOICES / v["id"]
    out = dict(v)
    out["preview_url"] = url_for(d / "preview.wav") if (d / "preview.wav").exists() else None
    out["ref_url"] = url_for(d / "ref.wav") if (d / "ref.wav").exists() else None
    out["preview_duration"] = wav_dur(d / "preview.wav")
    out["ref_duration"] = wav_dur(d / "ref.wav")
    out["ready"] = (d / "clone_prompt.pt").exists()
    return out


def list_voices():
    vs = [read_json(p) for p in VOICES.glob("*/voice.json")]
    return sorted(vs, key=lambda v: v.get("created_at", 0))


def preview_line(v):
    first = (v.get("name") or "your narrator").split()[0]
    return v.get("preview_line") or f"Hey... I'm {first}. Let's tell your story."


def make_preview(v, prompt=None, text=None, job=None, force=False):
    """2-3.5 s preview rendered with the voice's default_engine from its reference (= what Studio produces).
    A locked persona preview (voice.json preview_locked) is never overwritten unless force (explicit Replace preview)."""
    d = VOICES / v["id"]
    if v.get("preview_locked") and not force and (d / "preview.wav").exists():
        return wav_dur(d / "preview.wav")
    text = text or preview_line(v)
    if v.get("default_engine") == "qwen3":
        best = None
        for seed in (11, 12, 13, 14):
            tmp = TMP / f"preview_{v['id']}_{seed}.wav"
            r = qwen3_clone_voice(v, text, tmp, {"seed": seed, "max_tokens": int(12 * max(20, 2 * len(text) / (3 if CJK_RE.search(text) else 12)))}, job)  # 2x the expected length (12 tokens/s): no runaway previews
            dist = 0 if 2.0 <= r["duration"] <= 3.5 else abs(r["duration"] - 2.75)
            if best is None or dist < best[0]:
                best = (dist, tmp)
            if dist == 0:
                break
        put_preview(d, best[1], force)
        for f in TMP.glob(f"preview_{v['id']}_*.wav"):
            f.unlink()
        return wav_dur(d / "preview.wav")
    prompt = prompt or Omni.prompt_from_file(d / "clone_prompt.pt")
    speed = v.get("default_speed") or OMNI_LIBRARY_SPEED
    a = omni_generate(text, voice_clone_prompt=prompt, speed=speed)
    if not 2.0 <= len(a) / SR <= 3.5:  # pin preview length to stay snappy
        a = omni_generate(text, voice_clone_prompt=prompt, params={"duration": 2.8})
    tmp = TMP / f"preview_{v['id']}_omni.wav"
    write_wav(tmp, a)
    put_preview(d, tmp, force)
    tmp.unlink(missing_ok=True)
    return wav_dur(d / "preview.wav")


def put_preview(d, tmp, force=False):
    """Final write of a rendered preview: the lock is re-read under _lock, so a take set as the locked persona
    preview while this one rendered (set_persona_preview) is never overwritten unless force."""
    with _lock:
        if not force and read_json(d / "voice.json").get("preview_locked"):
            return False
        os.replace(tmp, d / "preview.wav")
        return True


def finalize_voice(vid, src_wav, ref_text=None, job=None):
    """Copy reference into the voice folder, build + save the OmniVoice clone prompt, render preview."""
    d = VOICES / vid
    new = {d / "ref.wav": d / "ref.new.wav", d / "clone_prompt.pt": d / "clone_prompt.new.pt",
           d / "voice.json": d / "voice.new.json"}
    try:  # build everything beside the live files, then swap them in only after all succeeded
        write_wav(new[d / "ref.wav"], load_mono(src_wav))
        set_phase(job, "encoding OmniVoice clone prompt…")
        p = Omni.build_prompt(new[d / "ref.wav"], ref_text, save_to=new[d / "clone_prompt.pt"])
        with _lock:
            v = read_json(d / "voice.json")
            v["ref_text"] = p.ref_text
            write_json(new[d / "voice.json"], v)
            for live, tmp in new.items():
                os.replace(tmp, live)
    finally:
        for tmp in new.values():
            tmp.unlink(missing_ok=True)
    set_phase(job, "rendering preview…")
    make_preview(v, p, job=job)
    return voice_public(get_voice(vid))


def resolve_source(src):
    """src: {candidate: token} or {upload_id: id} -> wav path."""
    if src.get("candidate"):
        tok = src["candidate"]
        if not CAND_RE.fullmatch(tok):
            raise HTTPException(400, "bad candidate token")
        p = TMP / f"{tok}.wav"
    elif src.get("upload_id"):
        p = UPLOADS / f"{safe_id(src['upload_id'])}.wav"
    else:
        raise HTTPException(400, "need candidate or upload_id")
    if not p.exists():
        raise HTTPException(404, "source audio not found (expired?)")
    if src.get("upload_id"):
        d = wav_dur(p) or 0
        if not 3.0 <= d <= 20.5:
            raise HTTPException(400, f"reference must be 3-20 s (got {d:.1f} s)")
    return p


def design_candidates(job, instruct, text, n, seed=None, params=None, engine="qwen3", language=None, measure=False):
    """n takes of `text` in a voice designed from `instruct` (Qwen3: free-text description; OmniVoice: attributes).
    measure: add pitch / range / rate / opening slope per take (Voices designer)."""
    out = []
    for i in range(n):
        tok = f"{job['id']}_{i}"
        set_phase(job, f"take {i + 1} of {n}…", i, n)
        if engine == "qwen3":
            pr = {**(params or {}), "seed": int(seed) + i if seed not in (None, "") else int(time.time() * 1000 + i) % 2**31}
            r = qwen3_generate("design", {"text": text, "instruct": instruct,
                                          "language": QWEN_LANG.get(language or detect_lang(text), "English")},
                               TMP / f"{tok}.wav", pr, job)
            dur = r["duration"]
        else:
            pr = dict(params or {})
            if seed not in (None, ""):
                pr["seed"] = int(seed) + i
            a = omni_generate(text, instruct=instruct, params=pr)
            write_wav(TMP / f"{tok}.wav", a)
            dur = len(a) / SR
        out.append({"token": tok, "url": url_for(TMP / f"{tok}.wav"), "duration": round(dur, 2),
                    **({"seed": pr.get("seed")} if engine == "qwen3" else {})})
    if measure:
        set_phase(job, "measuring pitch and pace…")
        for c in out:
            c["metrics"] = voice_metrics(TMP / f"{c['token']}.wav", text, language or detect_lang(text))
    set_phase(job, None)
    return {"candidates": out, "instruct": instruct, "text": text, "engine": engine, "ref_max_s": REF_MAX_S}


# ---------------------------------------------------------------- projects
PROJ_KEYS = ("id", "name", "created", "updated", "clips")


def project_exists(pid):
    return bool(dbq("SELECT 1 FROM projects WHERE id=?", (safe_id(pid),)))


def get_project(pid, c=None):
    """Assemble the project dict (same shape as the old JSON) from projects + clips + takes."""
    own = c is None
    c = c or db()
    try:
        row = c.execute("SELECT * FROM projects WHERE id=?", (safe_id(pid),)).fetchone()
        if not row:
            raise HTTPException(404, "project not found")
        takes = {}
        for t in c.execute("SELECT clip_id, data FROM takes WHERE project_id=? ORDER BY created, n", (pid,)):
            d = json.loads(t["data"])
            if not d.get("deleted"):  # soft-deleted (undo-able) takes stay in the table, out of the project
                takes.setdefault(t["clip_id"], []).append(d)
        clips = [{**json.loads(r["data"]), "id": r["id"], "active": r["active"], "takes": takes.get(r["id"], [])}
                 for r in c.execute("SELECT * FROM clips WHERE project_id=? ORDER BY pos", (pid,))]
        return {**json.loads(row["data"] or "{}"), "id": row["id"], "name": row["name"], "created": row["created"],
                "updated": row["updated"], "clips": clips}
    finally:
        if own:
            c.close()


def put_project(pr, c=None):
    """Write the whole project in ONE transaction: project row, clip order/settings, active takes, new takes."""
    def run(c):
        c.execute("INSERT INTO projects(id, name, created, updated, data) VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                  "name=excluded.name, updated=excluded.updated, data=excluded.data",
                  (pr["id"], pr["name"], pr.get("created"), pr.get("updated"),
                   json.dumps({k: v for k, v in pr.items() if k not in PROJ_KEYS}, ensure_ascii=False)))
        c.execute("DELETE FROM clips WHERE project_id=?", (pr["id"],))
        for i, cl in enumerate(pr["clips"]):
            c.execute("INSERT INTO clips(project_id, id, pos, active, data) VALUES(?,?,?,?,?)",
                      (pr["id"], cl["id"], i, cl.get("active"), json.dumps(
                          {k: v for k, v in cl.items() if k not in ("id", "active", "takes")}, ensure_ascii=False)))
            for t in cl.get("takes", []):
                t = {k: v for k, v in t.items() if k not in ("url", "stale")}
                c.execute("INSERT INTO takes(kind, project_id, clip_id, id, file, created, data, fp) VALUES('studio',?,?,?,?,?,?,?) "
                          "ON CONFLICT(project_id, id) DO UPDATE SET data=excluded.data, clip_id=excluded.clip_id, fp=excluded.fp",
                          (pr["id"], cl["id"], t["id"], f"{pr['id']}/takes/{t['file']}", t.get("created"),
                           json.dumps(t, ensure_ascii=False), t.get("fp")))
    if c is not None:
        return run(c)
    c = db()
    try:
        with c:
            run(c)
    finally:
        c.close()


def migrate_json():
    """One-time, idempotent: data/projects/*.json -> SQLite, then rename to *.json.bak (voices stay JSON files)."""
    for p in sorted(PROJECTS.glob("*.json")):
        pr = read_json(p)
        if not dbq("SELECT 1 FROM projects WHERE id=?", (pr["id"],)):
            put_project(pr)
            n_db = dbq("SELECT (SELECT count(*) FROM clips WHERE project_id=?) a, (SELECT count(*) FROM takes WHERE project_id=?) b",
                       (pr["id"], pr["id"]))[0]
            n_js = (len(pr["clips"]), sum(len(c.get("takes", [])) for c in pr["clips"]))
            if (n_db["a"], n_db["b"]) != n_js:
                raise RuntimeError(f"migration mismatch for {pr['id']}: json {n_js} vs db {tuple(n_db)}")
            print(f"migrated project {pr['id']}: {n_js[0]} clips, {n_js[1]} takes", flush=True)
        os.replace(p, p.with_suffix(".json.bak"))


migrate_json()


def new_clip(text="", **kw):
    c = {"id": uuid.uuid4().hex[:8], "text": text, "engine": DEFAULT_ENGINE, "mode": "voice", "voice_id": None,
         "instruct": "", "upload_id": None, "ref_text": "", "emotion": "warm", "db_prompt": "", "scene": "",
         "speed": None, "params": {}, "qwen": {}, "db": {}, "takes": [], "active": None, "speaker": None,
         "target": None, "start": None, "gap_after": None, "chapter": None}
    c.update(kw)
    return c


def clip_filename(idx, clip, ext="wav"):
    """<NN>_<speaker-or-voice>_<slug>.<ext>"""
    words = re.sub(r"\[[^\]]*\]", "", parse_markup(clip.get("text") or "")["plain"]).split()[:6]
    vid = clip.get("voice_id")
    who = clip.get("speaker") or (read_json(VOICES / vid / "voice.json").get("name") if vid and re.fullmatch(
        r"[a-z0-9][a-z0-9_-]{0,80}", vid) and (VOICES / vid / "voice.json").exists() else None) or \
        ("designed" if clip.get("mode") == "design" else clip.get("engine") or "voice")
    return f"{idx + 1:02d}_{slugify(who, 20)}_{slugify(' '.join(words), 40)}.{ext}"


def is_stale(clip, t, fp=None, pr=None):
    """A take is stale when the fingerprint of what would be generated now differs from the one it was made with.
    Takes from before fingerprints existed: text, engine or voice changed. Without fp, pr (the clip's project) gives
    the language + normalize setting, so the answer matches Studio."""
    if not t:
        return False
    if t.get("fp"):
        return t["fp"] != (fp or clip_fp(clip, None, (pr or {}).get("normalize"), lang=clip_lang(clip, pr)))
    return (t.get("text") or "") != (clip.get("text") or "") or (t.get("engine") or DEFAULT_ENGINE) != (
        clip.get("engine") or DEFAULT_ENGINE) or ("voice_id" in t and t["voice_id"] != clip.get("voice_id")
                                                 and (clip.get("mode") or "voice") == "voice")


def active_take(clip):
    for t in clip.get("takes", []):
        if t["id"] == clip.get("active"):
            return t
    return clip["takes"][-1] if clip.get("takes") else None


def take_path(pid, t):
    return OUTPUTS / pid / "takes" / t["file"]


def project_public(pr):
    es = lex_entries(True)
    for c in pr["clips"]:
        fp = clip_fp(c, es, pr.get("normalize"), lang=clip_lang(c, pr))
        c["fp"] = fp
        for t in c.get("takes", []):
            t["url"] = url_for(take_path(pr["id"], t))
            t["stale"] = is_stale(c, t, fp)
    return pr


def project_summary(pr):
    actives = [(c, active_take(c)) for c in pr["clips"]]
    return {"id": pr["id"], "name": pr["name"], "updated": pr.get("updated"), "created": pr.get("created"),
            "clips": len(pr["clips"]), "generated": sum(1 for _, t in actives if t),
            "duration": round(sum((t or {}).get("duration") or 0 for _, t in actives), 2),
            "engines": sorted({t.get("engine") for c in pr["clips"] for t in c.get("takes", []) if t.get("engine")}),
            "speakers": sorted(pr.get("speakers") or {}), "video": bool(pr.get("video")),
            "stale": sum(1 for c, t in actives if is_stale(c, t, clip_fp(c, None, pr.get("normalize"), lang=clip_lang(c, pr))))}


def render_one(spec, text, out, job=None, lex=None):
    """Generate `text` with the engine/voice settings in `spec` (a clip or a Quick request) into `out`.
    Returns take metadata. Seeds are always made explicit so every take can be reproduced or re-rolled.
    lex: lexicon entries to apply (None = all enabled, [] = none). Only the text sent to the engine changes;
    the metadata keeps the original prompt/text so QC and the director's word check compare against it."""
    engine = spec.get("engine") or DEFAULT_ENGINE
    vid = spec.get("voice_id")
    v = get_voice(vid) if vid and (VOICES / vid / "voice.json").exists() else None
    st = clean_style({**((v or {}).get("style") or {}), **(spec.get("style") or {})})
    plan = style_plan(engine, spec.get("mode") or "voice", st, spec.get("instruct") or "")
    if engine == "dramabox":
        if vid and not (v and (VOICES / v["id"] / "ref.wav").exists()):
            raise RuntimeError(f"voice {vid!r} is missing or has no reference audio, pick another library voice")
        vd = {**(v or {}), "persona": None, "description": speaker_description(v).rstrip(". ") +
              (f", {plan['description']}" if plan["description"] else "")} if plan["description"] else v
        prompt = (spec.get("db_prompt") or "").strip()
        if not prompt and plan["text_rule"]:  # Pause length: stage pauses between dialogue parts
            start = dramabox_prompt(vd, spec.get("emotion"), "", spec.get("scene")).rsplit(",", 1)[0]
            gap = " A long pause. " if st.get("pauses", 0) >= 0.6 else " A short pause. "
            prompt = f'{start}, ' + gap.join(f'"{x}"' for x in split_dialogue(text.replace('"', "'"), 4))
        prompt = prompt or dramabox_prompt(vd, spec.get("emotion"), text, spec.get("scene"))
        sent, hits = lex_quoted(prompt, lex, vid)
        db = {"seed": int.from_bytes(os.urandom(3)), **plan["params"], **clean_params(spec.get("db"), DB_PARAMS)}
        res = dramabox_generate(sent, out, (VOICES / v["id"] / "ref.wav") if v else None, db, job)
        if Path(res.get("output_path", out)) != out and Path(res["output_path"]).exists():
            shutil.move(res["output_path"], out)
        return {"engine": "dramabox", "prompt": prompt, "voice_id": vid, "emotion": spec.get("emotion"), "params": db,
                **({"spoken": sent, "lexicon": hits} if hits else {}), **({"style": st} if st else {})}
    said, hits = apply_lexicon(text, engine, lex, vid, spec.get("_lang"))
    if plan["text_rule"]:
        said = repunctuate(said, st.get("pauses", 0))
    extra = {**({"spoken": said} if said != text else {}), **({"lexicon": hits} if hits else {})}
    meta = {**render_plain(spec, engine, v, vid, said, out, job, plan), **extra}
    if plan["tempo"] != 1.0:  # Qwen3 has no speed parameter: pace = pitch-preserving tempo after generation
        tmp = out.with_name(out.stem + ".tempo.wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out), "-af", f"atempo={plan['tempo']}", str(tmp)], check=True)
        os.replace(tmp, out)
        meta["tempo"] = plan["tempo"]
    return {**meta, **({"style": st} if st else {})}


def render_plain(spec, engine, v, vid, text, out, job, plan):
    if engine == "qwen3":
        q = {"seed": int.from_bytes(os.urandom(3)), **plan["params"], **clean_params(spec.get("qwen"), QWEN_PARAMS)}
        if spec.get("mode") == "design":
            instruct = (plan["description"] or spec.get("instruct") or "").strip()
            if not instruct:
                raise RuntimeError("describe the voice first (Qwen3 › Describe)")
            qwen3_generate("design", {"text": text, "instruct": instruct,
                                      "language": QWEN_LANG[spec.get("_lang") or detect_lang(text)]}, out, q, job)
            return {"engine": "qwen3", "mode": "design", "instruct": instruct, "params": q}
        if not v:
            raise RuntimeError("pick a library voice (or switch to Describe)")
        qwen3_clone_voice(v, text, out, q, job, spec.get("_lang"))
        return {"engine": "qwen3", "mode": "voice", "voice_id": vid, "params": q}
    if Omni.model is None:
        set_phase(job, "loading OmniVoice…")
    vcp, instruct, v = resolve_omni_source(spec)
    if spec.get("mode") == "design":
        instruct = style_attrs(instruct, plan["style"]) or None
    speed = spec.get("speed") or (v or {}).get("default_speed") or (OMNI_LIBRARY_SPEED if v else None)
    if plan.get("speed_factor", 1) != 1:
        speed = round((speed or 1.0) * plan["speed_factor"], 3)
    params = {"seed": int.from_bytes(os.urandom(3)), **plan["params"], **(spec.get("params") or {})}
    if spec.get("_lang") and not params.get("language"):
        params["language"] = QWEN_LANG[spec["_lang"]]
    set_phase(job, "generating…")
    write_wav(out, omni_generate(text, voice_clone_prompt=vcp, instruct=instruct, params=params, speed=speed))
    return {"engine": "omnivoice", "mode": spec.get("mode"), "voice_id": vid, "instruct": instruct,
            "speed": speed, "params": params}


def generate_clip_job(pid, cid, reseed=False, draft=False):
    def run(job):
        pr = get_project(pid)
        idx, clip = next(((i, c) for i, c in enumerate(pr["clips"]) if c["id"] == cid), (None, None))
        if clip is None:
            raise RuntimeError("clip was deleted")
        # snapshot BEFORE rendering, from the saved clip: a one-off new seed is still "this clip as saved", and an
        # edit (lexicon, voice, text) made while it renders must leave the take stale, not stamped with the new state
        lang = clip_lang(clip, pr)
        fp = clip_fp(clip, None, pr.get("normalize"), lang=lang)
        if reseed:  # one-off fresh seed for this take; the clip's pinned seed (if any) stays saved
            clip = {**clip, **{k: {p: x for p, x in (clip.get(k) or {}).items() if p != "seed"}
                               for k in ("qwen", "db", "params")}}
        if not (clip.get("text") or "").strip():
            raise RuntimeError("clip has no text")
        draft_ = draft and (clip.get("engine") or DEFAULT_ENGINE) in DRAFT
        if draft_:  # a draft never matches the clip's fingerprint: it stays stale until a full render replaces it
            clip, fp = draft_clip(clip), fp + "~draft"
        n = len(clip.get("takes", [])) + 1
        tid = f"{cid}_{n:02d}_{uuid.uuid4().hex[:4]}"
        out = OUTPUTS / pid / "takes" / f"{tid}.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        clip["_normalize"], clip["_lang"] = pr.get("normalize"), lang
        meta = render(clip, clip["text"], out, job)
        elapsed = round(time.time() - t0, 2)
        set_phase(job, "checking transcript…")
        d = wav_dur(out)
        take = {"id": tid, "file": out.name, "created": time.time(), "duration": d,
                "elapsed": elapsed, "text": clip["text"], **meta, "seed": meta["params"].get("seed"),
                "fp": fp, "lang": lang, **({"rtf": round(elapsed / d, 3)} if d else {}), **({"draft": True} if draft_ else {})}
        take["qc"] = qc_take(out, intended_text(clip, take), take.get("normalized"), lang)
        take["warnings"] = quality(out)
        with _lock:
            pr = get_project(pid)
            for i, c in enumerate(pr["clips"]):
                if c["id"] == cid:
                    c.setdefault("takes", []).append(take)
                    c["active"] = tid
                    shutil.copyfile(out, OUTPUTS / pid / clip_filename(i, c))
            pr["updated"] = time.time()
            put_project(pr)
        return {**take, "url": url_for(out)}
    return run


def materialize(pr):
    """Write numbered copies of all active takes (Finish, fit/tighten, loudness applied; slot padded with room tone);
    drop stale numbered files. Returns ([paths], [skipped clip nos])."""
    d = OUTPUTS / pr["id"]
    d.mkdir(parents=True, exist_ok=True)
    keep, skipped = [], []
    for it in project_clips(pr)[0]:
        c = pr["clips"][it["i"]]
        name = clip_filename(it["i"], c)
        prof = tone_profile([it["a"]]) if pr.get("room_tone", True) else None
        pad = lambda n, k: synth_tone(int(n * SR), prof, k, pr.get("room_tone_db", 0))
        write_wav(d / name, np.concatenate([pad(it["pre"], 1), it["a"], pad(it["post"], 2)]))
        keep.append(d / name)
    skipped = [i + 1 for i, c in enumerate(pr["clips"]) if not (active_take(c) and take_path(pr["id"], active_take(c)).exists())]
    for f in d.glob("[0-9][0-9]_*.wav"):
        if f not in keep:
            f.unlink()
    return keep, skipped


# ---------------------------------------------------------------- inline markup (one grammar, parsed here only)
OVR_RE = re.compile(r"\[\[([^\[\]|]+)\|([^\[\]]+)\]\]")
MARK_RE = re.compile(r"\[\[([^\[\]|]+)\|([^\[\]]+)\]\]|\[pause\s+(\d+(?:\.\d+)?)\s*(ms|s)\]|\[emotion:\s*([^\[\]]*)(?:\]|$)"
                     r"|\[(/?)(slow|fast)\]", re.I)
RATE = {"slow": 0.85, "fast": 1.15}
MAX_PAUSE_S = 10.0
MAX_EMOTION = 40  # longer [emotion: ...] directions are parsed (never spoken) and cut to this length


def parse_markup(text):
    """Inline markup of a clip's text -> {tokens (for highlighting), segments [{text, rate, pause}], emotion, plain}.
    [[TERM|say]] stays inside segment text (resolved per engine by engine_text); plain = what QC/captions compare."""
    text = text or ""
    tokens, segs, emotion, cur, rate, pos = [], [], None, [], 1.0, 0
    cut_note = None

    def close(pause=0.0):
        t = re.sub(r"\s+", " ", "".join(cur)).strip()
        cur.clear()
        if t:
            segs.append({"text": t, "rate": rate, "pause": pause})
        elif pause:
            if segs:
                segs[-1]["pause"] = round(segs[-1]["pause"] + pause, 3)
            else:
                segs.append({"text": "", "rate": rate, "pause": pause})
    for m in MARK_RE.finditer(text):
        cur.append(text[pos:m.start()])
        pos = m.end()
        tk = {"start": m.start(), "end": m.end()}
        if m[1]:
            tokens.append({**tk, "kind": "say", "term": m[1].strip(), "say": m[2].strip()})
            cur.append(m[0])
        elif m[3]:
            sec = round(min(MAX_PAUSE_S, float(m[3]) / (1000 if m[4].lower() == "ms" else 1)), 3)
            tokens.append({**tk, "kind": "pause", "seconds": sec})
            close(sec)
        elif m[5] is not None:  # any length, even unterminated: parsed, never spoken
            full = " ".join(m[5].split()).lower()
            emotion = full[:MAX_EMOTION].strip() or None
            if len(full) > MAX_EMOTION:
                cut_note = f"[emotion] direction cut to {MAX_EMOTION} characters ({len(full)} given)"
            tokens.append({**tk, "kind": "emotion", "emotion": emotion})
        else:
            close()
            rate = 1.0 if m[6] else RATE[m[7].lower()]
            tokens.append({**tk, "kind": "rate", "rate": m[7].lower(), "close": bool(m[6])})
    cur.append(text[pos:])
    close()
    plain = re.sub(r"\s+", " ", " ".join(OVR_RE.sub(lambda x: x[1].strip(), s["text"]) for s in segs)).strip()
    n_emo = sum(1 for t in tokens if t["kind"] == "emotion")
    return {"tokens": tokens, "segments": segs, "emotion": emotion, "plain": plain,
            "pause_total": round(sum(s["pause"] for s in segs), 3),
            "note": f"{n_emo} [emotion] tags: only the last one ({emotion}) is used" if n_emo > 1 else None,
            "emotion_cut": cut_note}


def engine_text(t, engine, vid=None, entries=None, normalize=False, lang=None):
    """Text sent to an engine: optional normalization, then the lexicon, but never inside a [[TERM|say]] override
    (the override wins over the dictionary). Returns (text, lexicon words hit)."""
    parts, out, hits = OVR_RE.split(t or ""), [], []
    for i in range(0, len(parts), 3):
        s = normalize_en(parts[i]) if normalize else parts[i]
        s, h = apply_lexicon(s, engine, entries, vid, lang)
        out.append(s)
        hits += h
        if i + 2 < len(parts):
            out.append(parts[i + 2].strip())
    return re.sub(r"\s+", " ", "".join(out)).strip(), sorted(set(hits))


def render(spec, text, out, job=None, lex=None):
    """render_one() per markup segment: [pause] = room tone between segments, [slow]/[fast] = pitch-preserving tempo,
    [emotion: x] routed to the engine's delivery control, [[TERM|say]] overrides the lexicon."""
    engine = spec.get("engine") or DEFAULT_ENGINE
    mk = parse_markup(text)
    if engine == "dramabox" and (spec.get("db_prompt") or "").strip():
        meta = render_one(spec, text, out, job, lex)
        if mk["tokens"]:
            meta["notes"] = ["inline markup is ignored when a custom DramaBox scene prompt is set"]
        return meta
    entries = lex_entries(True) if lex is None else lex
    vid, notes, sp = spec.get("voice_id"), [x for x in (mk["note"], mk["emotion_cut"]) if x], dict(spec)
    lang = spec.get("_lang") or detect_lang(text)
    sp["_lang"] = lang
    norm = bool(spec.get("_normalize")) and lang == "en"  # text normalization is English only
    if mk["emotion"]:
        e = mk["emotion"]
        if engine == "dramabox":
            sp["emotion"] = e
        elif engine == "qwen3" and spec.get("mode") == "design":
            sp["instruct"] = ". ".join(x for x in ((spec.get("instruct") or "").strip().rstrip("."), f"Delivery: {e}") if x) + "."
        else:
            notes.append(f"[emotion: {e}] ignored: {ENGINE_LABEL[engine]} "
                         f"{'library voices have' if (spec.get('mode') or 'voice') == 'voice' else 'has'} no delivery control")
    segs = [s for s in mk["segments"]]
    said_all, hits, meta = [], [], None
    if len(segs) == 1 and segs[0]["rate"] == 1 and not segs[0]["pause"]:
        said, hits = engine_text(segs[0]["text"], engine, vid, entries, norm, lang)
        meta = render_one(sp, said, out, job, [])
        said_all = [said]
    else:
        pieces, raws = [], []
        for k, s in enumerate(segs):
            if s["text"]:
                said, h = engine_text(s["text"], engine, vid, entries, norm, lang)
                said_all.append(said)
                hits += h
                tmp = out.with_name(f"{out.stem}.seg{k}.wav")
                m = render_one(sp, said, tmp, job, [])
                meta = meta or m
                a = load_mono(tmp)
                tmp.unlink(missing_ok=True)
                if s["rate"] != 1:
                    a = atempo(a, s["rate"])
                raws.append(a)
                pieces.append(fade(trim_edges(a)[0]))
            more = any(x["text"] for x in segs[k + 1:])
            pieces.append(s["pause"] if s["pause"] else (0.12 if s["text"] and more else 0.0))
        if meta is None:
            raise RuntimeError("clip has no words, only pauses")
        auds = [p for p in pieces if not isinstance(p, float)]
        prof = tone_profile(raws)  # untrimmed: the segments' own lead-in/tail silence is the room
        a = np.concatenate([synth_tone(int(p * SR), prof, i) if isinstance(p, float) else p for i, p in enumerate(pieces)])
        write_wav(out, a)
        meta["segments"] = len(auds)
    plain = normalize_en(mk["plain"]) if norm else mk["plain"]  # QC compares what the engine got
    meta = {k: v for k, v in meta.items() if k not in ("spoken", "lexicon")}
    spoken = " | ".join(said_all)
    meta.update(plain=plain, **({"spoken": spoken} if spoken != plain else {}), **({"lexicon": sorted(set(hits))} if hits else {}),
                **({"notes": notes} if notes else {}), **({"markup": True} if mk["tokens"] else {}),
                **({"normalized": True} if norm else {}))
    return meta


def voice_token(v, engine, mode):
    """The voice fields that change audio for this engine (render_one / render_plain): the reference recording
    (size + mtime) and its transcript for clone engines, default_speed for OmniVoice, description + gender in the
    DramaBox prompt. Qwen3 Describe and OmniVoice design/clone/auto don't read the library voice (style aside)."""
    if not v.get("id"):
        return None
    ref = VOICES / v["id"] / "ref.wav"
    st = ref.stat() if ref.exists() else None
    wav = [st.st_size, st.st_mtime_ns] if st else None
    if engine == "qwen3" and mode == "voice":
        return {"ref": wav, "rt": v.get("ref_text")}
    if engine == "omnivoice" and mode == "voice":
        return {"ref": wav, "rt": v.get("ref_text"), "ds": v.get("default_speed")}
    if engine == "dramabox":  # the speaker description reads description + persona (backstory: director only)
        sd = speaker_description(v)  # only when persona / persona_attrs actually change the prompt
        return {"ref": wav, "desc": v.get("description"), "g": v.get("gender"),
                **({"sd": sd} if sd != (v.get("description") or "") else {})}
    return None


def clip_fp(c, entries=None, normalize=False, v1=False, lang=None):
    """Fingerprint of what generating this clip now would produce: text (+ the lexicon spellings of the words it
    hits), engine, mode, voice (+ the voice fields the engine reads, see voice_token), delivery, effective style,
    other params, pinned seed, normalization. v1: the formula before voice_token (only for the one-time restamp)."""
    engine, mode, vid = c.get("engine") or DEFAULT_ENGINE, c.get("mode") or "voice", c.get("voice_id")
    try:
        v = get_voice(vid) if vid and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,80}", vid) else {}
    except HTTPException:
        v = {}
    pk = {"qwen3": "qwen", "dramabox": "db", "omnivoice": "params"}.get(engine, "params")
    es = lex_entries(True) if entries is None else entries
    text = c.get("text") or ""
    lang = lang or clip_lang(c)
    _, hits = apply_lexicon(parse_markup(text)["plain"], engine, es, vid, lang)
    lexv = {e["word"]: lex_spoken(e, engine, vid) for e in es if e["word"] in hits}
    d = {"t": text, "e": engine, "m": mode, "v": vid, "lex": lexv, "n": bool(normalize),
         "st": clean_style({**(v.get("style") or {}), **(c.get("style") or {})}),
         "seed": (c.get(pk) or {}).get("seed"), "p": {k: x for k, x in (c.get(pk) or {}).items() if k != "seed"}}
    if engine == "dramabox":
        d.update(emo=c.get("emotion"), dbp=(c.get("db_prompt") or "").strip(), sc=(c.get("scene") or "").strip())
    if mode == "design":
        d["i"] = (c.get("instruct") or "").strip()
    if engine == "omnivoice":
        d.update(sp=c.get("speed"), up=c.get("upload_id"), rt=c.get("ref_text"))
    if not v1 and (vt := voice_token(v, engine, mode)):
        d["vt"] = vt
    if lang != "en":  # English stays out, so fingerprints from before languages existed still match
        d["lang"] = lang
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- text: cleaner + English normalization
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\U0001F1E6-\U0001F1FF]")
CLEAN_RULES = [  # (what, pattern, replacement, flags) applied in order
    ("code block", r"```.*?(?:```|$)", "", re.S),
    ("image", r"!\[[^\]]*\]\([^)]*\)", "", 0),
    ("link", r"\[([^\]\[]+)\]\((?:https?://|www\.|/|#)[^)]*\)", r"\1", 0),
    ("URL", r"<?\b(?:https?://|www\.)[^\s<>]+?>?(?=[.,;:!?)\]]*(?:\s|$))", "", 0),
    ("HTML tag", r"</?[a-zA-Z][^>\n]*>", "", 0),
    ("citation", r"\s?\[(?:\d+(?:\s*[-\u2013,]\s*\d+)*|citation needed)\]", "", re.I),
    ("bold", r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", r"\2", 0),
    ("italic", r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])", r"\1", 0),
    ("italic", r"(?<![\w_])_(?=\S)([^_\n]+?)(?<=\S)_(?![\w_])", r"\1", 0),
    ("inline code", r"`([^`\n]+)`", r"\1", 0),
    ("heading", r"^[ \t]*#{2,6}[ \t]+", "# ", re.M),
    ("list marker", r"^[ \t]*(?:[-*+\u2022]|\d{1,3}[.)])[ \t]+", "", re.M),
    ("quote marker", r"^[ \t]*>[ \t]?", "", re.M),
    ("rule", r"^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$", "", re.M),
    ("emoji", EMOJI_RE.pattern, "", 0),
    ("extra spaces", r"[ \t]{2,}", " ", 0),
    ("trailing spaces", r"[ \t]+$", "", re.M),
    ("blank lines", r"\n{3,}", "\n\n", 0),
]


def clean_script(text):
    """Clean for speech: strip markdown, code, URLs, emoji, citations, repeated whitespace. Returns the text and
    a list of what changed ({what, count, examples})."""
    s, changes = text or "", []
    for what, pat, rep, fl in CLEAN_RULES:
        found = [m[0] for m in re.finditer(pat, s, fl)]
        if found:
            s = re.sub(pat, rep, s, flags=fl)
            ex = [f.strip()[:60] for f in found if f.strip()][:3]
            prev = next((c for c in changes if c["what"] == what), None)
            if prev:
                prev["count"] += len(found)
            else:
                changes.append({"what": what, "count": len(found), "examples": ex})
    return {"text": s.strip(), "changes": changes}


_O = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_T = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def num_words(n):
    n = int(n)
    if n < 0:
        return "minus " + num_words(-n)
    if n < 20:
        return _O[n]
    if n < 100:
        return _T[n // 10] + ("-" + _O[n % 10] if n % 10 else "")
    if n < 1000:
        return _O[n // 100] + " hundred" + (" " + num_words(n % 100) if n % 100 else "")
    for p, w in ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= p:
            return num_words(n // p) + " " + w + (" " + num_words(n % p) if n % p else "")


def ordinal_words(n):
    w = num_words(n)
    head, _, last = w.rpartition("-") if "-" in w.split()[-1] else w.rpartition(" ")
    sep = "-" if "-" in w.split()[-1] else " "
    last = _ORD.get(last, (last[:-1] + "ieth") if last.endswith("y") else last + "th")
    return (head + sep if head else "") + last


def year_words(y):
    if 2000 <= y <= 2009:
        return num_words(y)
    hi, lo = divmod(y, 100)
    return num_words(hi) + (" hundred" if lo == 0 else " oh " + _O[lo] if lo < 10 else " " + num_words(lo))


ABBR = {"Dr.": "Doctor", "Mr.": "Mister", "Mrs.": "Missus", "Ms.": "Miz", "Prof.": "Professor", "e.g.": "for example",
        "i.e.": "that is", "etc.": "et cetera", "vs.": "versus", "approx.": "approximately", "Jr.": "Junior",
        "Sr.": "Senior", "No.": "number", "min.": "minutes", "&": "and"}
CUR = {"$": ("dollar", "dollars", "cent", "cents"), "€": ("euro", "euros", "cent", "cents"),
       "£": ("pound", "pounds", "penny", "pence")}


def normalize_en(s):
    """Conservative English normalization: currency, percent, times, ordinals, years, decimals, integers,
    common abbreviations. Not handled (left as written): dates like 12/05, phone numbers, units, roman numerals."""
    if not s or not re.search(r"\d|[$€£&]|\b(?:Dr|Mr|Mrs|Ms|Prof|Jr|Sr|No|vs|etc|approx|min|e\.g|i\.e)\.", s):
        return s
    for k, v in ABBR.items():
        s = re.sub(rf"(?<!\w){re.escape(k)}(?=\s|$|[,;:])" if k != "No." else r"\bNo\.(?=\s*\d)", v, s)
    keep = []  # spans left exactly as written (versions, impossible times): later number rules must not touch them

    def hold(m):
        keep.append(m[0])
        return "\ue000" + chr(0xe100 + len(keep) - 1)
    s = re.sub(r"(?<![\w.])[A-Za-z]*\d+(?:\.\d+){2,}(?![\w.]*\d)", hold, s)  # 2.0.1, v1.2.3, 10.0.0.1

    def cur(m):
        sym, whole, cents, scale = m[1], int(m[2].replace(",", "")), m[3], m[4]
        one, many, c1, cn = CUR[sym]
        frac = " point " + " ".join(_O[int(d)] for d in cents) if cents else ""
        if scale:
            return f"{num_words(whole)}{frac} {scale} {many}"
        if cents and len(cents) != 2:  # $5.5 = five point five dollars
            return f"{num_words(whole)}{frac} {many}"
        out = f"{num_words(whole)} {one if whole == 1 else many}"
        if cents and int(cents):
            out += f" and {num_words(int(cents))} {c1 if int(cents) == 1 else cn}"
        return out
    s = re.sub(r"([$€£])\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s?(thousand|million|billion))?\b", cur, s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s?%", lambda m: m[1] + " percent", s)

    def tm(m):
        h, mi, ap = int(m[1]), int(m[2]), (m[3] or "").lower()
        words = num_words(h) + ("" if mi == 0 and ap else " o'clock" if mi == 0 else " oh " + _O[mi] if mi < 10 else " " + num_words(mi))
        return words + (f" {ap[0]} m" if ap else "")
    s = re.sub(r"\b(\d{1,2}):(\d{2})(?:\s?([ap])\.?m\.?\b)?", lambda m: tm(m) if int(m[1]) < 24 and int(m[2]) < 60 else hold(m), s, flags=re.I)
    s = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: ordinal_words(int(m[1])), s)
    def yr(m):
        w = year_words(int(m[1]))
        return w if not m[2] else w[:-1] + "ies" if w.endswith("y") else w + "s"
    s = re.sub(r"(?<![\d.,])(1[1-9]\d\d|20\d\d)(?![\d.,]\d)(s?)\b", yr, s)
    s = re.sub(r"\b(\d+)\.(\d+)\b", lambda m: num_words(int(m[1])) + " point " + " ".join(_O[int(d)] for d in m[2]), s)
    s = re.sub(r"\b\d{1,3}(?:,\d{3})+\b|\b\d+\b", lambda m: num_words(int(m[0].replace(",", ""))) if len(m[0]) <= 16 else m[0], s)
    return re.sub("\ue000(.)", lambda m: keep[ord(m[1]) - 0xe100], s)


# ---------------------------------------------------------------- audio helpers (numpy, 24 kHz mono float32)
def frame_db(a, hop):
    n = len(a) // hop
    if n == 0:
        return np.array([-120.0])
    f = a[: n * hop].reshape(n, hop)
    return 20 * np.log10(np.sqrt((f.astype(np.float64) ** 2).mean(axis=1)) + 1e-9)


def speech_mask(a, rel=40.0):
    """10 ms frames louder than (loudest frame - rel dB), floor -70 dBFS."""
    hop = SR // 100
    db = frame_db(a, hop)
    return db > max(db.max() - rel, -70.0), hop


def trim_edges(a, pad=0.03):
    """Trim leading/trailing silence (RMS in 10 ms frames vs a threshold relative to the peak) keeping a 30 ms pad.
    Returns (audio, lead_s, tail_s)."""
    m, hop = speech_mask(a)
    idx = np.flatnonzero(m)
    if not len(idx):
        return a, 0.0, 0.0
    s = max(0, idx[0] * hop - int(pad * SR))
    e = min(len(a), (idx[-1] + 1) * hop + int(pad * SR))
    return a[s:e], s / SR, (len(a) - e) / SR


def tighten(a, max_pause=0.3, xf=0.01):
    """Shorten internal pauses longer than max_pause to max_pause (the middle is cut, 10 ms crossfade).
    Returns (audio, removed_s, n_pauses, kept [(start, end) samples of the input])."""
    m, hop = speech_mask(a)
    idx = np.flatnonzero(m)
    if len(idx) < 2:
        return a, 0.0, 0, [(0, len(a))]
    cuts, run = [], None
    for i in range(idx[0], idx[-1] + 1):
        if not m[i]:
            run = i if run is None else run
        elif run is not None:
            if (i - run) * hop > max_pause * SR:
                keep = int(max_pause * SR) // 2
                cuts.append((run * hop + keep, i * hop - keep))
            run = None
    if not cuts:
        return a, 0.0, 0, [(0, len(a))]
    kept, s = [], 0
    for c0, c1 in cuts:
        kept.append((s, c0))
        s = c1
    kept.append((s, len(a)))
    x = int(xf * SR)
    out = a[kept[0][0]:kept[0][1]].copy()
    ramp = np.linspace(0, 1, x, dtype=np.float32)
    for s0, s1 in kept[1:]:
        nxt = a[s0:s1]
        if len(out) > x and len(nxt) > x:
            out[-x:] = out[-x:] * (1 - ramp) + nxt[:x] * ramp
            nxt = nxt[x:]
        out = np.concatenate([out, nxt])
    return out, round(sum(c1 - c0 for c0, c1 in cuts) / SR, 3), len(cuts), kept


def fade(a, ms=10):
    n = min(len(a) // 2, int(SR * ms / 1000))
    if n:
        a = a.copy()
        r = np.linspace(0, 1, n, dtype=np.float32)
        a[:n] *= r
        a[-n:] *= r[::-1]
    return a


def ff_af(a, af):
    """Run an ffmpeg -af chain on a numpy array (24 kHz mono)."""
    tok = uuid.uuid4().hex[:8]
    src, dst = TMP / f"af_{tok}.wav", TMP / f"af_{tok}_o.wav"
    write_wav(src, a)
    try:
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", af, "-ar", str(SR), "-ac", "1", str(dst)],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("ffmpeg: " + r.stderr[-300:])
        return load_mono(dst)
    finally:
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)


def atempo(a, f):
    return a if abs(f - 1) < 1e-3 else ff_af(a, f"atempo={f:.4f}")


def tone_profile(arrs):
    """Room tone model: mean spectrum + RMS of the quietest 100 ms windows (lowest 10 %) of the given audio.
    None if those windows are digital silence."""
    W = SR // 10
    wins = [a[k: k + W] for a in arrs if a is not None and len(a) >= W for k in range(0, len(a) - W + 1, W // 2)]
    if not wins:
        return None
    w = np.stack(wins).astype(np.float64)
    rms = np.sqrt((w ** 2).mean(axis=1))
    sel = w[np.argsort(rms)[: max(3, len(w) // 10)]]
    # never louder than 45 dB under the speech peak: short, edge-trimmed audio has no true pauses to sample
    lvl = min(float(np.sqrt((sel ** 2).mean())), float(np.abs(w).max()) * 10 ** (-45 / 20))
    if lvl < 1e-5:  # below -100 dBFS: nothing to imitate
        return None
    spec = np.abs(np.fft.rfft(sel * np.hanning(W), axis=1)).mean(axis=0)
    return spec, lvl


def synth_tone(n, prof, seed=0, gain_db=0.0):
    """Deterministic (seeded) noise shaped by the room-tone spectrum at its level. Zeros if no profile."""
    if n <= 0:
        return np.zeros(0, np.float32)
    if prof is None:
        return np.zeros(n, np.float32)
    spec, lvl = prof
    X = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    X *= np.interp(np.linspace(0, 1, len(X)), np.linspace(0, 1, len(spec)), spec)
    y = np.fft.irfft(X, n)
    y *= lvl * 10 ** (gain_db / 20) / (np.sqrt((y ** 2).mean()) + 1e-12)
    return y.astype(np.float32)


def quality(path):
    """Audio warnings in 100 ms windows: clipping, very quiet stretches, long silences, loud/quiet imbalance.
    [{kind, t, end, msg}] with times in seconds."""
    try:
        a = load_mono(path)
    except Exception:
        return []
    W = SR // 10
    n = len(a) // W
    if n < 3:
        return []
    f = a[: n * W].reshape(n, W)
    db = 20 * np.log10(np.sqrt((f.astype(np.float64) ** 2).mean(axis=1)) + 1e-9)
    out = []

    def runs(mask, min_len):
        r, s = [], None
        for i, v in enumerate(list(mask) + [False]):
            if v and s is None:
                s = i
            elif not v and s is not None:
                if i - s >= min_len:
                    r.append((s, i))
                s = None
        return r
    for s, e in runs((np.abs(f) >= 0.99).sum(axis=1) >= 3, 1):
        out.append({"kind": "clipping", "t": s / 10, "end": e / 10, "msg": f"clipping at {s / 10:.1f}-{e / 10:.1f} s"})
    for s, e in runs((db < -60), 15):
        out.append({"kind": "silence", "t": s / 10, "end": e / 10, "msg": f"long silence {(e - s) / 10:.1f} s at {s / 10:.1f} s"})
    for s, e in runs((db >= -60) & (db < -38), 10):
        out.append({"kind": "quiet", "t": s / 10, "end": e / 10,
                    "msg": f"very quiet {s / 10:.1f}-{e / 10:.1f} s (about {np.median(db[s:e]):.0f} dBFS)"})
    secs = [(k, float(np.sqrt((a[k * SR:(k + 1) * SR] ** 2).mean()))) for k in range(len(a) // SR)]
    secs = [(k, 20 * np.log10(r + 1e-9)) for k, r in secs if 20 * np.log10(r + 1e-9) > -45]
    if len(secs) >= 3:
        lo, hi = min(secs, key=lambda x: x[1]), max(secs, key=lambda x: x[1])
        if hi[1] - lo[1] > 15:
            out.append({"kind": "imbalance", "t": float(lo[0]), "end": float(lo[0] + 1),
                        "msg": f"loud/quiet imbalance: {hi[1] - lo[1]:.0f} dB between {hi[0]} s and {lo[0]} s"})
    return sorted(out, key=lambda w: w["t"])


# ---------------------------------------------------------------- loudness (EBU R128, two-pass loudnorm)
_LOUD = {}


def loudness(path):
    """{lufs, tp} of a file (integrated loudness, true peak), cached by mtime."""
    p = Path(path)
    key = (str(p), p.stat().st_mtime)
    if key not in _LOUD:
        r = subprocess.run(["ffmpeg", "-nostats", "-i", str(p), "-af", "ebur128=peak=true", "-f", "null", "-"],
                           capture_output=True, text=True)
        i = re.findall(r"^\s+I:\s+(-?[\d.]+|-inf) LUFS", r.stderr, re.M)
        tp = re.findall(r"True peak:\s+Peak:\s+(-?[\d.]+|-inf) dBFS", r.stderr, re.S)
        f = lambda x: None if not x or x[-1] == "-inf" else float(x[-1])
        _LOUD[key] = {"lufs": f(i), "tp": f(tp)}
    return _LOUD[key]


def loudnorm_file(src, dst, target=-16.0, tp=-1.0, _limited=False):
    """Two-pass loudnorm (measure, then linear gain with the measured values) to `target` LUFS, true peak <= tp.
    If the gain needed would push peaks past tp, the peaks are limited first so linear gain still reaches target."""
    base = f"loudnorm=I={target}:TP={tp}:LRA=20"
    r = subprocess.run(["ffmpeg", "-nostats", "-i", str(src), "-af", base + ":print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    js = r.stderr[r.stderr.rfind("{"): r.stderr.rfind("}") + 1]
    m = json.loads(js) if js else {}
    if not m or m.get("input_i") in ("-inf", None) or float(m["input_i"]) < -70:
        shutil.copyfile(src, dst)
        return dst
    if float(m["input_i"]) > -0.5:  # outside loudnorm's measured range (e.g. full-scale square waves): plain gain
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", f"volume={target - float(m['input_i']):.2f}dB",
                            "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(dst)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("gain: " + r.stderr[-200:])
        tp_guard(dst, tp)
        return dst
    over = float(m["input_tp"]) + target - float(m["input_i"]) - tp
    if over > 0.1 and not _limited:
        lim = Path(dst).with_name(Path(dst).stem + ".lim.wav")
        level = max(0.0625, 10 ** ((float(m["input_tp"]) - over - 0.5) / 20))  # alimiter floor is -24 dB
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af",
                            f"aresample=96000,alimiter=limit={level:.5f}:attack=5:release=50:level=false,aresample={SR}",
                            "-ac", "1", str(lim)], capture_output=True, text=True)
        if not r.returncode:
            try:
                return loudnorm_file(lim, dst, target, tp, True)
            finally:
                lim.unlink(missing_ok=True)
    af = (f"{base}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
          f"measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    tmp = Path(dst).with_name(Path(dst).stem + ".part.wav")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", af, "-ar", str(SR), "-ac", "1", str(tmp)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("loudnorm: " + r.stderr[-300:])
    os.replace(tmp, dst)
    tp_guard(dst, tp)
    return dst


def tp_guard(path, tp=-1.0, tries=3):
    """Hard ceiling: if the true peak still exceeds tp (pathological, peaky input), turn the whole file down until it
    does not, even if that lands under the LUFS target (the shortfall shows in the loudness readout)."""
    for _ in range(tries):
        m = loudness(path)
        if m["tp"] is None or m["tp"] <= tp:
            return m
        tmp = Path(path).with_name(Path(path).stem + ".tp.wav")
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-af", f"volume={tp - m['tp'] - 0.2:.2f}dB",
                            "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(tmp)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("true-peak guard: " + r.stderr[-200:])
        os.replace(tmp, path)
    return loudness(path)


# ---------------------------------------------------------------- fit to time slot
FIT_MAX = 1.35
FIT_PLACES = ("after", "before", "centre")


def fit_class(need):
    return "fits" if need <= 1.0 else "fits with speed-up" if need <= 1.15 else "tight" if need <= FIT_MAX else "overflow"


def clip_base(pr, c, t):
    """Raw take with the clip's Finish applied (the starting point for every export step)."""
    return load_mono(apply_finish(take_path(pr["id"], t), effective(c, "finish")))


def fit_plan(pr):
    """Per slotted clip: trim edges -> shorten pauses > 0.3 s -> need = length / slot. Consecutive slotted clips of one
    speaker share one speed factor (max of their needs, capped at 1.35); never slowed down."""
    rows = []
    for i, c in enumerate(pr["clips"]):
        t, tgt = active_take(c), c.get("target")
        if not (t and tgt and take_path(pr["id"], t).exists()):
            rows.append(None)
            continue
        a = clip_base(pr, c, t)
        a1, lead, tail = trim_edges(a)
        a2, removed, n, kept = tighten(a1)
        need = len(a2) / SR / tgt
        rows.append({"i": i, "id": c["id"], "speaker": c.get("speaker") or c.get("voice_id") or "", "raw_s": round(len(a) / SR, 3),
                     "trim_lead_s": round(lead, 3), "trim_tail_s": round(tail, 3), "pauses_cut_s": removed,
                     "pauses_cut": n, "after_trim_s": round(len(a2) / SR, 3), "target_s": tgt, "need": round(need, 3),
                     "class": fit_class(need), "_a": a2, "_map": (lead, kept)})
    g, prev = 0, None
    for r in rows:
        if r is None:
            prev = None
            continue
        g += prev is None or prev["speaker"] != r["speaker"]
        r["group"] = g
        prev = r
    for gid in {r["group"] for r in rows if r}:
        grp = [r for r in rows if r and r["group"] == gid]
        f = round(min(FIT_MAX, max(1.0, max(r["need"] for r in grp))), 4)
        for r in grp:
            r["tempo"] = f
            r["group_size"] = len(grp)
            r["out_s"] = round(r["after_trim_s"] / f, 3)
            r["overflow_s"] = round(max(0.0, r["out_s"] - r["target_s"]), 3)
    return rows


def fit_public(r):
    return {k: v for k, v in r.items() if not k.startswith("_")} if r else None


def raw_to_out(t, lead, kept, tempo):
    """Map a time in the raw take to the processed (trimmed, pause-tightened, sped-up) audio."""
    s = t * SR - lead * SR
    pos = 0
    for k0, k1 in kept:
        if s < k0:
            break
        if s <= k1:
            pos += s - k0
            break
        pos += k1 - k0
    return pos / SR / tempo


def clip_audio(pr, c, t, fit=None):
    """Export audio of one clip: Finish -> fit (or tighten edges) -> 10 ms edge fades -> loudness target (two-pass,
    cached). Returns {a, pre, post, words} (pre/post = slack in the slot, filled with room tone by the caller)."""
    target = float(pr.get("lufs", -16))
    lead, kept, tempo, pre = 0.0, None, 1.0, 0.0
    if fit:
        a, (lead, kept), tempo = fit["_a"], fit["_map"], fit["tempo"]
        a = atempo(a, tempo)
    else:
        a = clip_base(pr, c, t)
        if pr.get("tighten_edges"):
            a, lead, _ = trim_edges(a)
    a = fade(a)
    h = hashlib.md5(a.tobytes()[:: max(1, len(a) // 4000)] + f"{len(a)}{target}lim2".encode()).hexdigest()[:10]
    cache = OUTPUTS / pr["id"] / "takes" / "exp" / f"{Path(t['file']).stem}.{h}.wav"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + ".in.wav")
        write_wav(tmp, a)
        loudnorm_file(tmp, cache, target)
        tmp.unlink(missing_ok=True)
    a = load_mono(cache)
    slack = max(0.0, (c.get("target") or 0) - len(a) / SR) if fit else 0.0
    place = pr.get("fit_place", "after")
    pre = slack if place == "before" else slack / 2 if place == "centre" else 0.0
    words = None
    fin = effective(c, "finish")
    ws = ((t.get("qc") or {}).get("words")) or []
    if ws and not any(fin.get(k) for k in ("tempo", "pitch", "max_pause")):
        km = kept or [(0, 10 ** 12)]
        words = [[w, round(raw_to_out(s0, lead, km, tempo), 3), round(raw_to_out(s1, lead, km, tempo), 3)] for w, s0, s1 in ws]
    return {"a": a, "pre": pre, "post": slack - pre, "words": words}


_proj_locks = {}


def proj_lock(pid):
    """Per-project lock: one builder at a time for a project's export caches, joined file, preview and encodes."""
    with _lock:
        return _proj_locks.setdefault(pid, threading.RLock())


def project_clips(pr):
    """[{i, id, a, pre, post, words, fit}] for every clip with an active take, plus the fit plan."""
    with proj_lock(pr["id"]):
        return _project_clips(pr)


def _project_clips(pr):
    plan = fit_plan(pr)
    out = []
    for i, c in enumerate(pr["clips"]):
        t = active_take(c)
        if not (t and take_path(pr["id"], t).exists()):
            continue
        out.append({"i": i, "id": c["id"], **clip_audio(pr, c, t, plan[i]), "fit": fit_public(plan[i])})
    return out, plan


# ---------------------------------------------------------------- joined export: layout, room tone, bed, timeline
XF = 0.04  # room tone fades in/out over 40 ms overlapping the take edges


def duck_gain(voice, duck_db=-15.0, attack=0.05, release=0.3):
    """Per-sample gain for a bed under `voice`: duck_db while speech is present (50 ms lookahead), one-pole
    smoothing with ~50 ms attack, 250 ms hold and ~300 ms release."""
    m, hop = speech_mask(voice, 45)
    look = int(attack * 100)
    m = m | np.concatenate([m[look:], np.zeros(look, bool)])
    m = np.convolve(m.astype(float), np.ones(26))[: len(m)] > 0  # 250 ms hold: no pumping between words
    lo = 10 ** (duck_db / 20)
    ca, cr = np.exp(-1 / (attack * 100)), np.exp(-1 / (release * 100))
    g, cur = np.empty(len(m), np.float32), 1.0
    for k, sp in enumerate(m):
        tgt = lo if sp else 1.0
        c = ca if tgt < cur else cr
        cur = tgt + (cur - tgt) * c
        g[k] = cur
    g = np.repeat(g, hop)
    return np.concatenate([g, np.full(max(0, len(voice) - len(g)), g[-1] if len(g) else 1.0, np.float32)])[: len(voice)]


def mix_under(voice, other, gain_db, loop=True, duck_db=-15.0):
    """voice + other (looped or padded to the voice length, 2 s fade out) ducked under speech."""
    n = len(voice)
    if loop and len(other):
        other = np.tile(other, int(np.ceil(n / len(other))))[:n]
    else:
        other = np.concatenate([other, np.zeros(max(0, n - len(other)), np.float32)])[:n]
    fo = min(n, 2 * SR)
    other = other.copy()
    if loop and fo:
        other[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
    return voice + other * (10 ** (gain_db / 20)) * duck_gain(voice, duck_db)


def join_project(pr, gap_ms=None, bed=True):
    """Joined file: clips placed on their slots (SRT start times) or one after another with "gap after"; everything
    between filled with room tone (or digital silence); two-pass loudness to the project target; optional ducked bed.
    Writes <pid>_full.wav + <pid>_full.json (timeline for captions, chapters, video markers); without the bed of a
    project that has one: <pid>_full.nobed.*, so a caption export never replaces the joined file with a bed-less one."""
    with proj_lock(pr["id"]):
        return _join_project(pr, gap_ms, bed)


def _join_project(pr, gap_ms=None, bed=True):
    clips, _ = project_clips(pr)
    if not clips:
        raise HTTPException(400, "no generated clips yet")
    default_gap = max(0, min(10000, gap_ms if gap_ms is not None else pr.get("gap_ms", 400))) / 1000
    timeline_mode = all(pr["clips"][it["i"]].get("start") is not None for it in clips)
    cur, place, warns = 0.0, [], []
    for it in clips:
        c = pr["clips"][it["i"]]
        slot0 = float(c["start"]) if timeline_mode else cur
        if timeline_mode and place and slot0 + it["pre"] < place[-1][2]:
            warns.append(f"clip {it['i'] + 1} overlaps the previous one; moved later")
            slot0 = place[-1][2] - it["pre"]
        s = slot0 + it["pre"]
        e = s + len(it["a"]) / SR
        place.append((it, s, e, slot0))
        g = c.get("gap_after")
        cur = e + it["post"] + (default_gap if g is None else max(0, min(10000, g)) / 1000)
    total = place[-1][2] + place[-1][0]["post"]
    if pr.get("video") and timeline_mode:
        total = max(total, float(pr["video"].get("duration") or 0))
    buf = np.zeros(int(round(total * SR)) + 1, np.float32)
    for it, s, e, _ in place:
        k = int(round(s * SR))
        buf[k:k + len(it["a"])] += it["a"][: len(buf) - k]
    if pr.get("room_tone", True):
        x = int(XF * SR)
        # engines that output true digital silence leave nothing to imitate: fall back to the whole project, then
        # to a soft pink-ish floor at -72 dBFS so gaps never drop to digital zero
        allprof = tone_profile([it["a"] for it, *_ in place]) or (1 / np.sqrt(np.arange(1, SR // 20 + 2)), 10 ** (-72 / 20))
        bounds = [0] + [v for _, s, e, _ in place for v in (int(round(s * SR)), int(round(e * SR)))] + [len(buf)]
        for gi in range(0, len(bounds), 2):
            g0, g1 = bounds[gi], bounds[gi + 1]
            if g1 - g0 <= 0:
                continue
            k = gi // 2
            nb = [place[j][0]["a"] for j in (k - 1, k) if 0 <= j < len(place)]
            prof = tone_profile(nb) or allprof
            a0, a1 = max(0, g0 - (x if g0 > 0 else 0)), min(len(buf), g1 + (x if g1 < len(buf) else 0))
            tone = synth_tone(a1 - a0, prof, zlib.crc32(pr["id"].encode()) % 100000 * 1000 + k, float(pr.get("room_tone_db", 0)))
            env = np.ones(len(tone), np.float32)
            if g0 > 0 and len(env) > 2 * x:
                env[:2 * x] = np.sin(np.linspace(0, np.pi / 2, 2 * x)) ** 2
            if g1 < len(buf) and len(env) > 2 * x:
                env[-2 * x:] = np.cos(np.linspace(0, np.pi / 2, 2 * x)) ** 2
            buf[a0:a1] += tone * env
    d = OUTPUTS / pr["id"]
    d.mkdir(parents=True, exist_ok=True)
    gap_tag = "" if gap_ms is None or int(gap_ms) == int(pr.get("gap_ms", 400)) else f".gap{max(0, min(10000, int(gap_ms)))}"
    stem = f"{pr['id']}_full{gap_tag}" + ("" if bed or not pr.get("bed") else ".nobed")  # cache key: gap + bed
    out = d / f"{stem}.wav"
    raw = d / f"{stem}.raw.wav"
    write_wav(raw, buf)
    loudnorm_file(raw, out, float(pr.get("lufs", -16)))
    b = pr.get("bed")
    if bed and b and (BEDS / b["file"]).exists():
        voice = load_mono(out)
        gain = float(pr.get("lufs", -16)) + float(pr.get("bed_db", -10)) - float(b.get("lufs") or -20)
        write_wav(raw, mix_under(voice, load_mono(BEDS / b["file"]), gain))
        loudnorm_file(raw, out, float(pr.get("lufs", -16)))
    raw.unlink(missing_ok=True)
    tl = {"duration": round(len(buf) / SR, 3), "lufs_target": pr.get("lufs", -16), "warnings": warns,
          "timeline_mode": timeline_mode, "skipped": [i + 1 for i, c in enumerate(pr["clips"]) if i not in {it["i"] for it in clips}],
          "clips": [{"n": it["i"] + 1, "id": it["id"], "slot_start": round(s0, 3), "start": round(s, 3), "end": round(e, 3),
                     "text": parse_markup(pr["clips"][it["i"]].get("text"))["plain"], "lang": clip_lang(pr["clips"][it["i"]], pr),
                     "chapter": pr["clips"][it["i"]].get("chapter"), "fit": it["fit"],
                     "words": [[w, round(s + a, 3), round(s + b_, 3)] for w, a, b_ in it["words"]] if it["words"] else None}
                    for it, s, e, s0 in place]}
    out.with_suffix(".json").write_text(json.dumps(tl, ensure_ascii=False))
    return out, tl


def chapters_of(tl):
    ch = [x for x in tl["clips"] if x.get("chapter")]
    return [(x["chapter"], x["slot_start"], (ch[k + 1]["slot_start"] if k + 1 < len(ch) else tl["duration"]))
            for k, x in enumerate(ch)]


def encode_joined(wav, fmt, kbps=192):
    """MP3 / M4A of the joined file with chapter markers (ffmetadata) from chapter clips / # headings."""
    tl = json.loads(wav.with_suffix(".json").read_text())
    meta = wav.with_name(wav.stem + ".ffmeta")
    esc = lambda x: re.sub(r"([=;#\\\n])", r"\\\1", x)
    meta.write_text(";FFMETADATA1\n" + "".join(
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(a * 1000)}\nEND={int(b * 1000)}\ntitle={esc(t)}\n" for t, a, b in chapters_of(tl)))
    dst = wav.with_suffix(".mp3" if fmt == "mp3" else ".m4a")
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    k = kbps if kbps in (128, 192, 320) else 192
    codec = ["-ar", "44100", "-codec:a", "libmp3lame", "-b:a", f"{k}k", "-id3v2_version", "3"] if fmt == "mp3" else \
        ["-codec:a", "aac", "-b:a", f"{k}k", "-movflags", "+faststart"]
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-i", str(meta), "-map", "0:a", "-map_metadata", "1",
                        "-map_chapters", "1", *codec, str(tmp)], capture_output=True, text=True)
    if r.returncode:
        raise HTTPException(500, "encode failed: " + r.stderr[-300:])
    os.replace(tmp, dst)
    return dst


def zh_join(toks):
    """Join caption tokens of a Chinese line: no spaces, except between two Latin words."""
    out = ""
    for t in toks:
        out += (" " if out and re.match(r"[A-Za-z0-9]", t) and re.search(r"[A-Za-z0-9.,!?]$", out) else "") + t
    return out


def caption_cues(tl, maxc=42, lines=2, maxc_zh=16):
    """[(start, end, "line1\\nline2")]: each clip split into cues of <= 2 lines of <= ~42 chars (Chinese: split by
    characters, <= 16 per line, Latin words kept whole). Timing from Whisper word timings (mapped through
    trim/pauses/tempo) when available, else proportional by characters."""
    cues = []
    for x in tl["clips"]:
        zh = (x.get("lang") or detect_lang(x["text"])) == "zh"
        words = re.findall(r"[A-Za-z0-9'’]+[.,!?;:]*|[^\sA-Za-z0-9'’]", x["text"]) if zh else x["text"].split()
        join = zh_join if zh else " ".join
        mc = maxc_zh if zh else maxc
        if not words:
            continue
        chunks, cur, ln = [], [[]], 0
        for k, w in enumerate(words):
            if zh and re.fullmatch(r"[，。！？、；：,.!?;:）」』”]", w):  # never start a line with punctuation
                cur[-1].append(w)
                continue
            if cur[-1] and len(join(cur[-1] + [w])) > mc:
                carry = []
                if zh:  # prefer breaking after the last comma / full stop in the line, if it is not too early
                    p = [i for i, t in enumerate(cur[-1]) if re.fullmatch(r"[，。！？；：,.!?;:]", t) and i >= 5]
                    if p and p[-1] < len(cur[-1]) - 1:
                        carry, cur[-1] = cur[-1][p[-1] + 1:], cur[-1][:p[-1] + 1]
                if len(cur) == lines:
                    chunks.append((cur, k - len(carry)))
                    cur = [carry]
                else:
                    cur.append(carry)
            cur[-1].append(w)
        chunks.append((cur, len(words)))
        s, e, ws = x["start"], x["end"], x.get("words")
        total = len(x["text"])
        t0, done = s, 0
        for ci, (ls, end_idx) in enumerate(chunks):
            txt = "\n".join(join(l) for l in ls if l)
            done += len(" ".join(join(l) for l in ls)) + 1
            if ci == len(chunks) - 1:
                t1 = e
            elif ws:
                j = min(len(ws) - 1, round((end_idx - 1) * (len(ws) - 1) / max(1, len(words) - 1)))
                t1 = min(e, max(t0 + 0.3, ws[j][2]))
            else:
                t1 = s + (e - s) * min(1.0, done / total)
            cues.append((t0, t1, txt))
            t0 = t1
    return cues


def fmt_ts(t, sep=","):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}"


def captions_text(tl, fmt="srt"):
    cues = caption_cues(tl)
    if fmt == "vtt":
        return "WEBVTT\n\n" + "".join(f"{fmt_ts(a, '.')} --> {fmt_ts(b, '.')}\n{t}\n\n" for a, b, t in cues)
    return "".join(f"{k + 1}\n{fmt_ts(a)} --> {fmt_ts(b)}\n{t}\n\n" for k, (a, b, t) in enumerate(cues))


# ---------------------------------------------------------------- estimate, plan before run
DEFAULT_CPS = {"qwen3": 14.0, "dramabox": 13.0, "omnivoice": 14.5}


DEFAULT_CPS_ZH = {"qwen3": 4.2, "dramabox": 4.0, "omnivoice": 4.4}  # Chinese: characters per second
PACE_MIN_TAKES = 5  # a voice's own pace is used from this many finished takes (else the engine-wide one)


def pace_units(text, lang):
    """What a pace counts: characters of the plain text (English, as before) or Chinese characters/words (Chinese)."""
    plain = OVR_RE.sub(lambda m: m[2], text or "")
    return len(units(plain, "zh")) if lang == "zh" else len(plain)


def pace_samples():
    """[(voice|engine|lang, engine|lang, units per second)] from finished Studio takes (pauses excluded)."""
    out, seen = [], set()
    for r in dbq("SELECT data FROM takes WHERE kind='studio'"):
        t = json.loads(r["data"])
        d, txt = t.get("duration"), t.get("text")
        if not (d and txt and t.get("engine")) or d < 0.8 or t.get("deleted"):
            continue
        if (k := (t.get("voice_id"), t["engine"], txt, round(d, 3))) in seen:  # takes copied by Duplicate project
            continue
        seen.add(k)
        mk = parse_markup(txt)
        lang = t.get("lang") or detect_lang(mk["plain"])
        n = pace_units(mk["plain"], lang)
        sp = d - mk["pause_total"]
        if n < (3 if lang == "zh" else 8) or sp <= 0.3:
            continue
        out.append((f"{t.get('voice_id')}|{t['engine']}|{lang}", f"{t['engine']}|{lang}", n / sp))
    return out


def cps_table(samples=None):
    """Pace (units/s): median per voice + engine + language, per engine + language, per engine (English)."""
    per, eng = {}, {}
    for k, e, x in pace_samples() if samples is None else samples:
        per.setdefault(k, []).append(x)
        eng.setdefault(e, []).append(x)
    engine = {**DEFAULT_CPS, **{k.split("|")[0]: round(float(np.median(v)), 2) for k, v in eng.items()
                                if k.endswith("|en") and len(v) >= 3}}
    return {"voice": {k: round(float(np.median(v)), 2) for k, v in per.items() if len(v) >= PACE_MIN_TAKES},
            "engine": engine, "engine_lang": {k: round(float(np.median(v)), 2) for k, v in eng.items() if len(v) >= 3},
            "n": {k: len(v) for k, v in per.items()}}


def estimate(text, engine, voice_id=None, target=None, cps=None, lang=None):
    """Pre-synthesis duration estimate (s) and fit status against the slot: fits / tight / wont_fit. Pace: this
    voice + engine + language (>= 5 takes), else engine + language, else the engine default for the language."""
    cps = cps or cps_table()
    engine = engine or DEFAULT_ENGINE
    mk = parse_markup(text)
    lang = lang if lang in LANGS else detect_lang(mk["plain"])
    key = f"{voice_id}|{engine}|{lang}"
    if key in cps["voice"]:
        rate, basis = cps["voice"][key], "voice"
    elif f"{engine}|{lang}" in cps.get("engine_lang", {}):
        rate, basis = cps["engine_lang"][f"{engine}|{lang}"], "engine"
    else:
        rate, basis = (cps["engine"].get(engine) or 14.0) if lang == "en" else DEFAULT_CPS_ZH.get(engine, 4.2), "default"
    sec = sum(pace_units(s["text"], lang) / rate / s["rate"] for s in mk["segments"]) + mk["pause_total"]
    est = round(sec, 2)
    status, ratio = None, None
    if target:
        ratio = round(est / float(target), 3)
        status = "fits" if ratio <= 1.0 else "tight" if ratio <= FIT_MAX else "wont_fit"
    return {"est": est, "cps": rate, "unit": "chars/s", "lang": lang, "calibrated": basis == "voice", "basis": basis,
            "n_takes": cps["n"].get(key, 0), "ratio": ratio, "fit": status, "chars": len(mk["plain"])}


def pace_eval(samples=None):
    """Honest error of the per-voice pace: in-sample (the median includes the take) vs held-out (leave one out), as
    median absolute % error of the predicted rate, only for voice+engine+language groups with >= 6 takes."""
    S_ = pace_samples() if samples is None else samples
    groups = {}
    for k, e, x in S_:
        groups.setdefault(k, []).append(x)
    ins, held, eng_err = [], [], []
    for k, xs in groups.items():
        if len(xs) < PACE_MIN_TAKES + 1:
            continue
        med = float(np.median(xs))
        engine_all = [x for kk, e, x in S_ if e == "|".join(k.split("|")[1:])]
        for i, x in enumerate(xs):
            ins.append(abs(med - x) / x)
            held.append(abs(float(np.median(xs[:i] + xs[i + 1:])) - x) / x)
            rest = list(engine_all)
            rest.remove(x)
            eng_err.append(abs(float(np.median(rest)) - x) / x)
    pct = lambda v: round(100 * float(np.median(v)), 1) if v else None
    return {"takes": len(ins), "groups": sum(len(v) >= PACE_MIN_TAKES + 1 for v in groups.values()),
            "in_sample_pct": pct(ins), "held_out_pct": pct(held), "engine_wide_held_out_pct": pct(eng_err)}


def plan_items(pr, body=None):
    """What a bulk generate would do per clip: generate / reuse (active take still matches) / switch (an older take
    of the clip matches the current fingerprint)."""
    body = body or {}
    scope, ids = body.get("scope") or "all", set(body.get("ids") or [])
    es, cps, out = lex_entries(True), cps_table(), []
    for n, c in enumerate(pr["clips"], 1):
        if ids and c["id"] not in ids:
            continue
        if not (c.get("text") or "").strip():
            continue
        fp = clip_fp(c, es, pr.get("normalize"), lang=clip_lang(c, pr))
        t = active_take(c)
        match = next((x for x in reversed(c.get("takes", [])) if x.get("fp") == fp), None)
        stale = is_stale(c, t, fp) if t else True
        if t and not stale and not body.get("force"):
            action, reason = "reuse", "unchanged"
        elif match and not body.get("force"):
            action, reason = "switch", f"take {c['takes'].index(match) + 1} matches"
        else:
            action = "generate"
            reason = "no take yet" if not t else "changed" if stale else "regenerate"
        if scope == "missing" and t:
            action, reason = "reuse", "has a take"
        if scope == "stale" and t and not stale:
            action, reason = "reuse", "unchanged"
        e = estimate(c.get("text"), c.get("engine"), c.get("voice_id"), c.get("target"), cps, clip_lang(c, pr))
        out.append({"id": c["id"], "n": n, "text": parse_markup(c.get("text"))["plain"][:90], "action": action, "reason": reason,
                    "engine": c.get("engine") or DEFAULT_ENGINE, "voice_id": c.get("voice_id"), "est": e["est"],
                    "fit": e["fit"], "target": c.get("target"), **({"take": match["id"]} if action == "switch" else {})})
    return out


# ---------------------------------------------------------------- project settings + clip timing fields
PROJ_SETTINGS = {  # key: (default, cleaner)
    "lufs": (-16, lambda v: v if v in (-14, -16, -19, -23) else -16),
    "room_tone": (True, bool),
    "room_tone_db": (0.0, lambda v: round(max(-20.0, min(12.0, float(v or 0))), 1)),
    "tighten_edges": (False, bool),
    "fit_place": ("after", lambda v: v if v in FIT_PLACES else "after"),
    "normalize": (False, bool),
    "bed_db": (-10.0, lambda v: round(max(-40.0, min(0.0, float(v))), 1)),
    "keep_original": (False, bool),
    "original_db": (-6.0, lambda v: round(max(-40.0, min(0.0, float(v))), 1)),
    "lang": ("auto", lambda v: v if v in ("auto", "en", "zh") else "auto"),
    "notes": ("", lambda v: str(v or "")[:5000]),
}


def clean_proj_settings(body):
    out = {}
    for k, (d, f) in PROJ_SETTINGS.items():
        if k in body:
            try:
                out[k] = f(int(body[k]) if k == "lufs" else body[k])
            except (TypeError, ValueError):
                out[k] = d
    return out


def clean_timing(c):
    def num(v, lo, hi):
        try:
            return None if v in (None, "") else round(max(lo, min(hi, float(v))), 3)
        except (TypeError, ValueError):
            return None
    c["target"] = num(c.get("target"), 0.2, 3600)
    c["start"] = num(c.get("start"), 0, 86400)
    g = num(c.get("gap_after"), 0, 10000)
    c["gap_after"] = None if g is None else int(g)
    c["chapter"] = (str(c.get("chapter") or "").strip()[:120]) or None
    return c


BEDS = DATA / "beds"
VIDEOS = DATA / "video"
for _d in (BEDS, VIDEOS):
    _d.mkdir(parents=True, exist_ok=True)
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm"}
MAX_VIDEO = 1024 * 1024 * 1024


def restamp_fps():
    """One-time (kv flag) upgrade to the voice-aware fingerprint: a take stamped with the old formula that is fresh
    under it gets the new fp, so the upgrade alone never turns a fresh take stale. Returns the number restamped."""
    if kv_get("fp_v2_restamped"):
        return 0
    es, n = lex_entries(True), 0
    with _lock:
        for r in dbq("SELECT id FROM projects"):
            pr, changed = get_project(r["id"]), False
            for c in pr["clips"]:
                old, new = clip_fp(c, es, pr.get("normalize"), v1=True), clip_fp(c, es, pr.get("normalize"))
                for t in c.get("takes", []):
                    if old != new and t.get("fp") == old:
                        t["fp"], changed, n = new, True, n + 1
            if changed:
                put_project(pr)
    kv_set("fp_v2_restamped", True)
    return n


def age_out_tmp(max_age=24 * 3600):
    cut = time.time() - max_age
    for f in TMP.iterdir():
        if f.is_file() and f.stat().st_mtime < cut:
            f.unlink(missing_ok=True)


# ---------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app):
    recover_jobs()
    age_out_tmp()
    print(f"fingerprint upgrade: {restamp_fps()} takes restamped", flush=True)
    threading.Thread(target=worker, daemon=True).start()
    submit("model", {"model": "omnivoice", "action": "load"}, label="Load OmniVoice", engine="omnivoice")
    threading.Thread(target=lambda: QWEN.health()["online"] or QWEN.start(), daemon=True).start()  # default engine
    yield
    if DBOX.proc and DBOX.proc.poll() is None:  # DramaBox holds ~35 GB; the light Qwen3 worker may keep running
        DBOX.proc.terminate()


app = FastAPI(title="Hush", lifespan=lifespan)


SIDE_EFFECT_GET = re.compile(r"^/api/(?:download$|projects/[^/]+/(?:export\.\w+|preview|loudness)$)")


@app.middleware("http")
async def csrf_guard(request, call_next):
    """State-changing requests must come from our own page: same-origin Origin (if sent) + X-Voice-Studio header,
    which a cross-origin page can't add without a CORS preflight we never grant."""
    if request.method not in ("GET", "HEAD"):
        port = (request.scope.get("server") or (None, None))[1]
        origin = request.headers.get("origin")
        if (origin and origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")) \
                or request.headers.get("x-voice-studio") != "1":
            return JSONResponse({"detail": "cross-origin or unmarked request refused"}, 403)
    elif request.headers.get("sec-fetch-site") == "cross-site" and SIDE_EFFECT_GET.match(request.url.path):
        return JSONResponse({"detail": "cross-site request refused"}, 403)  # GETs that build files (exports, preview)
    return await call_next(request)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])  # DNS rebinding


def worker_status(w):
    return {**w.health(), "managed_pid": w.proc.pid if w.proc and w.proc.poll() is None else None,
            "script_exists": w.script.exists(), "url": w.url}


@app.get("/api/status")
def status():
    return {
        "omnivoice": {"loaded": Omni.model is not None, "loading": Omni.loading, "error": Omni.error,
                      "device": getattr(Omni, "device", None), "asr_loaded": Omni.asr_loaded},
        "qwen3": worker_status(QWEN),
        "dramabox": worker_status(DBOX),
        "settings": get_settings(),
        "normalize_available": normalize_available(),
        "queue": dbq("SELECT count(*) n FROM jobs WHERE status IN ('queued','running')")[0]["n"],
        "queue_paused": kv_get("queue_paused", False),
    }


@app.get("/api/meta")
def meta():
    from omnivoice.utils.lang_map import LANG_NAME_TO_ID
    langs = sorted({n.title() for n in LANG_NAME_TO_ID})
    spec = lambda d: {k: {"min": v[1], "max": v[2], "default": v[3], "int": v[0] is int} for k, v in d.items()}
    return {"tags": TAGS, "emotions": list(EMOTIONS), "languages": langs, "ref_sentence": REF_SENTENCE,
            "ref_sentence_asmr": REF_SENTENCE_ASMR, "default_engine": DEFAULT_ENGINE, "qc_wer": QC_WER,
            "gen_defaults": {"num_step": 32, "guidance_scale": 2.0, "t_shift": 0.1, "denoise": True,
                             "position_temperature": 5.0, "class_temperature": 0.0, "layer_penalty_factor": 5.0,
                             "preprocess_prompt": True, "postprocess_output": True, "pad_duration": 0.1,
                             "fade_duration": 0.1, "audio_chunk_duration": 15.0, "audio_chunk_threshold": 30.0},
            "db_defaults": {k: v[3] for k, v in DB_PARAMS.items()},
            "qwen_params": spec(QWEN_PARAMS), "db_params": spec(DB_PARAMS)}


# --- settings
@app.get("/api/settings")
def settings_get():
    return get_settings()


@app.put("/api/settings")
def settings_put(body: dict = Body(...)):
    s = get_settings()
    write_json(SETTINGS, s)
    return s


# --- model manager
MODEL_ROWS = [  # id, label, worker, est GB (resident when loaded), what it is for
    ("omnivoice", "OmniVoice", None, 3.0, "fast fallback engine, in-process"),
    ("qwen3-design", "Qwen3 VoiceDesign", "qwen3", 4.5, "voices from a description"),
    ("qwen3-base", "Qwen3 Base", "qwen3", 4.5, "clones library voices"),
    ("dramabox", "DramaBox full stack", "dramabox", 35.0, "acted emotion (includes Gemma)"),
    ("gemma", "Gemma 3 12B · AI Director", "dramabox", 24.0, "director; shared with DramaBox when that is loaded"),
    ("phonemes", "Phoneme recognizer (wav2vec2 espeak)", None, 1.3, "teach-a-word ranking, pronunciation check · CPU"),
]
INPROC = {"omnivoice": Omni, "phonemes": Phonemes}
WORKER_KEY = {"qwen3-design": "design", "qwen3-base": "clone", "dramabox": "full", "gemma": "gemma"}
MEM_WARN_GB = 52


@app.get("/api/models")
def models():
    hs = {k: w.health() for k, w in WORKERS.items()}
    pids = {"harness": os.getpid(), **{k: (WORKERS[k].pid() if hs[k]["online"] else None) for k in WORKERS}}
    procs = {k: {"pid": pid, "footprint_gb": footprint_gb(pid)} for k, pid in pids.items()}
    rows = []
    for mid, label, wk, est, what in MODEL_ROWS:
        if wk is None:
            m = INPROC[mid]
            pending = any(json.loads(r["meta"] or "{}").get("model") == mid for r in
                          dbq("SELECT meta FROM jobs WHERE kind='model' AND status IN ('queued','running')"))
            st = "ready" if m.model is not None else "loading" if m.loading or pending else \
                "error" if m.error else "idle"
            err = m.error
        else:
            h = hs[wk]
            loaded = WORKER_KEY[mid] in h.get("loaded", [])
            st = "offline" if not h["online"] else "ready" if loaded else "loading" if h.get("state") == "loading"                 else "error" if h.get("state") == "error" else "idle"
            err = h.get("error") if h["online"] else None
        rows.append({"id": mid, "label": label, "worker": wk or "harness", "state": st, "est_gb": est, "about": what,
                     "error": err})
    total = round(sum(p["footprint_gb"] or 0 for p in procs.values()), 2)
    return {"models": rows, "processes": procs, "total_gb": total, "warn_gb": MEM_WARN_GB,
            "workers": {k: {"online": hs[k]["online"], "state": hs[k].get("state"), "script": WORKERS[k].script.exists()}
                        for k in WORKERS}}


def _bg(fn):
    threading.Thread(target=lambda: _quiet(fn), daemon=True).start()


def _quiet(fn):
    try:
        fn()
    except Exception as e:
        print("background:", e, flush=True)


@app.post("/api/models/{mid}/{action}")
def model_action(mid: str, action: str):
    if mid not in WORKER_KEY and mid not in INPROC:
        raise HTTPException(404, "unknown model")
    if action not in ("load", "unload"):
        raise HTTPException(404, "unknown action")
    if mid in INPROC:
        return submit("model", {"model": mid, "action": action}, label=f"{action.title()} {mid}", engine=mid, model=mid)
    w = QWEN if mid.startswith("qwen3") else DBOX
    if action == "load":
        body = {"model": WORKER_KEY[mid]} if w is QWEN else ({"components": "gemma"} if mid == "gemma" else None)
        _bg(lambda: (w.ensure(), w.post("/load", body, timeout=30)))
        return {"ok": True, "note": f"loading {mid} in the background"}
    if not w.health()["online"]:
        return {"ok": True, "note": "worker offline, nothing loaded"}
    if w is QWEN:
        return w.post("/unload", {"model": WORKER_KEY[mid]}, timeout=60)
    note = "DramaBox and Gemma share one process: unloading frees both" if \
        "full" in w.health().get("loaded", []) else None
    return {**w.post("/unload", None, timeout=60), "note": note}


@app.post("/api/models/unload_all")
def unload_all():
    out = {m: submit("model", {"model": m, "action": "unload"}, label=f"Unload {m}", model=m)["id"] for m in INPROC}
    for k, w in WORKERS.items():
        if w.health()["online"]:
            out[k] = w.post("/unload", None, timeout=60)
    return out


@app.post("/api/workers/{name}/{action}")
def worker_action(name: str, action: str):
    w = WORKERS.get(name)
    if not w or action not in ("start", "stop"):
        raise HTTPException(404, "unknown worker or action")
    return w.start() if action == "start" else w.stop()


# --- jobs
@runner("model")
def run_model(job, a):
    m = INPROC[a["model"]]
    if a["action"] == "load":
        m.get()
        return {"loaded": a["model"], "device": getattr(m, "device", "cpu")}
    return m.unload()


@app.get("/api/jobs")
def jobs(ids: str = ""):
    if ids:
        idl = [i for i in ids.split(",") if re.fullmatch(r"[a-f0-9]{12}", i)][:200]
        return [job_dict(r) for r in dbq(f"SELECT * FROM jobs WHERE id IN ({','.join('?' * len(idl))})", idl)] if idl else []
    return [job_dict(r) for r in dbq("SELECT * FROM jobs ORDER BY created DESC LIMIT 50")]


@app.get("/api/jobs/{jid}")
def job(jid: str):
    j = get_job(jid)
    if not j:
        raise HTTPException(404, "job not found")
    if j["status"] in ("queued", "running"):
        with_eta(j, rtf_by_engine())
    return j


@app.get("/api/jobs/{jid}/log")
def job_log_view(jid: str):
    """Step log + full traceback of one job (local user only; no env vars or headers are ever stored)."""
    r = dbq("SELECT log, error, error_detail FROM jobs WHERE id=?", (jid,))
    if not r:
        raise HTTPException(404, "job not found")
    return {"log": json.loads(r[0]["log"] or "[]"), "error": r[0]["error"], "error_detail": r[0]["error_detail"]}


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    dbx("UPDATE jobs SET status='cancelled', finished=? WHERE id=? AND status='queued'", (time.time(), jid))
    return get_job(jid)


QUEUE_SETTINGS = {"queue_paused": False, "smart_order": True, "unload_when_done": False, "notify": False,
                  "on_restart": "requeue"}


RENDER_KINDS = ("clip", "quick", "lex_preview")  # one render each: progress = elapsed / estimate, capped at 0.95


def with_eta(j, rtf):
    """ETA (real-time factor of recent takes on that engine x expected audio length, ~2.4 words/s) and, for single
    renders without step progress, progress = elapsed / estimate capped at 0.95. Unknown stays None. Returns s left."""
    est = rtf.get(j.get("engine"), 1.0) * max(2.0, (j.get("words") or 8) / 2.4) if j["kind"] in RENDER_KINDS else 20.0
    run = j["status"] == "running" and j.get("started")
    left = max(0.0, est - (time.time() - j["started"])) if run else est
    j["eta_s"] = round(left, 1)
    if run and j.get("progress") is None and j["kind"] in RENDER_KINDS:
        j["progress"] = round(min(0.95, (time.time() - j["started"]) / est), 3)
    return left


@app.get("/api/queue")
def queue_view():
    rtf = rtf_by_engine()
    active = [job_dict(r) for r in dbq("SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY "
                                       "status='queued', pos")]
    t = 0.0
    for j in active:
        t += with_eta(j, rtf)
        j["eta_done_s"] = round(t, 1)
    recent = [job_dict(r) for r in dbq(f"SELECT * FROM jobs WHERE status IN {FINISHED} ORDER BY finished DESC LIMIT 50")]
    return {"active": active, "recent": recent, "rtf": rtf, "eta_total_s": round(t, 1),
            "settings": {k: kv_get(k, d) for k, d in QUEUE_SETTINGS.items()}}


@app.post("/api/queue/settings")
def queue_settings(body: dict = Body(...)):
    for k, d in QUEUE_SETTINGS.items():
        if k in body:
            v = body[k]
            kv_set(k, v if k == "on_restart" and v in ("requeue", "interrupted") else bool(v) if k != "on_restart" else d)
    WAKE.set()
    return {k: kv_get(k, d) for k, d in QUEUE_SETTINGS.items()}


@app.post("/api/queue/reorder")
def queue_reorder(body: dict = Body(...)):
    """ids: queued job ids in the wanted order; they take over the same set of positions."""
    ids = [i for i in body.get("ids") or [] if isinstance(i, str)]
    with _lock:
        c = db()
        try:
            with c:
                rows = {r["id"]: r["pos"] for r in c.execute(
                    f"SELECT id, pos FROM jobs WHERE status='queued' AND id IN ({','.join('?' * len(ids))})", ids)}
                ids = [i for i in ids if i in rows]
                for i, pos in zip(ids, sorted(rows[i] for i in ids)):
                    c.execute("UPDATE jobs SET pos=? WHERE id=?", (pos, i))
                head = c.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY pos LIMIT 1").fetchone()
                c.execute("INSERT INTO kv(k, v) VALUES('manual_head', ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                          (json.dumps(head["id"] if head else None),))
        finally:
            c.close()
    return queue_view()


@app.post("/api/queue/{jid}/retry")
def queue_retry(jid: str):
    r = dbq("SELECT * FROM jobs WHERE id=? AND status IN ('error','cancelled','interrupted')", (jid,))
    if not r:
        raise HTTPException(400, "only failed, cancelled or interrupted items can be retried")
    r = r[0]
    return submit(r["kind"], json.loads(r["args"] or "{}"), r["label"], r["engine"], **json.loads(r["meta"] or "{}"))


@app.post("/api/queue/clear")
def queue_clear():
    return {"deleted": dbx(f"DELETE FROM jobs WHERE status IN {FINISHED}")}


# --- uploads
@app.post("/api/uploads")
async def upload(file: UploadFile):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in AUDIO_EXT and not (file.content_type or "").startswith("audio/"):
        raise HTTPException(400, f"unsupported file type {ext or file.content_type}")
    uid = uuid.uuid4().hex[:12]
    raw = UPLOADS / f"{uid}.raw{ext if ext in AUDIO_EXT else '.bin'}"
    size = 0
    with open(raw, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                f.close()
                raw.unlink()
                raise HTTPException(413, "file too large (max 25 MB)")
            f.write(chunk)
    out = UPLOADS / f"{uid}.wav"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-ac", "1", "-ar", str(SR), "-t", "60",
                        str(out)], capture_output=True, text=True)
    raw.unlink(missing_ok=True)
    if r.returncode != 0 or not out.exists():
        raise HTTPException(400, "could not decode audio: " + r.stderr[-200:])
    return {"id": uid, "duration": wav_dur(out), "url": url_for(out)}


# --- voices
@app.get("/api/voices")
def voices():
    return [voice_public(v) for v in list_voices()]


@app.get("/api/voices/{vid}")
def voice(vid: str):
    return voice_public(get_voice(vid))


VOICE_FIELDS = {"name", "gender", "description", "instruct", "tags", "default_speed", "qwen3_description",
                "default_engine", "preview_line", "style", "finish", "persona_attrs", "favorite", "persona", "backstory",
                "preview_text"}
PREVIEW_TEXT_MAX = 2000  # one cap everywhere (Edit voice, Use as preview); whitespace kept
VOICE_TEXT_CAPS = {"persona": 120, "backstory": 2000, "preview_text": PREVIEW_TEXT_MAX}


def clean_voice_fields(body):
    out = {k: body[k] for k in VOICE_FIELDS if k in body}
    if "tags" in out:
        t = out["tags"]
        out["tags"] = [s.strip() for s in (t.split(",") if isinstance(t, str) else t) if s and s.strip()][:12]
    if out.get("default_speed") in ("", 0):
        out["default_speed"] = None
    if out.get("default_speed") is not None:
        out["default_speed"] = max(0.5, min(2.0, float(out["default_speed"])))
    if "name" in out:
        out["name"] = out["name"].strip()[:60] or "Untitled"
    if "style" in out:
        out["style"] = clean_style(out["style"])
    if "finish" in out:
        out["finish"] = clean_finish(out["finish"])
    if out.get("default_engine") not in (None, "qwen3", "omnivoice", "dramabox"):
        out.pop("default_engine")
    if "persona_attrs" in out:  # designer chip selection (dict); "persona" is the one-line role (string)
        out["persona_attrs"] = clean_persona(out["persona_attrs"]) if out["persona_attrs"] else None
    for k, n in VOICE_TEXT_CAPS.items():
        if k in out:
            out[k] = " ".join(str(out[k] or "").split())[:n] if k == "persona" else str(out[k] or "").strip()[:n]
    if "favorite" in out:
        out["favorite"] = bool(out["favorite"])
    return out


@app.post("/api/voices")
def create_voice(body: dict = Body(...)):
    """Create a voice from a design candidate or an uploaded/recorded reference."""
    src = resolve_source(body.get("source") or {})
    fields = clean_voice_fields(body)
    vid = f"{slugify(fields.get('name', 'voice'), 24)}-{uuid.uuid4().hex[:4]}"
    v = {"id": vid, "name": "Untitled", "gender": "female", "description": "", "instruct": "", "tags": [],
         "default_speed": None, "ref_text": "", "default_engine": DEFAULT_ENGINE, "created_at": time.time(),
         "origin": body.get("origin") or ("designed" if (body.get("source") or {}).get("candidate") else "uploaded"),
         **fields}
    (VOICES / vid).mkdir(parents=True)
    write_json(VOICES / vid / "voice.json", v)
    ref_text = body.get("ref_text") or (REF_SENTENCE if v["origin"] == "designed" else None)
    return submit("voice_create", {"vid": vid, "src": str(src), "ref_text": ref_text,
                                   "persona_preview": bool(body.get("persona_preview")),
                                   "lang": "zh" if body.get("lang") == "zh" else detect_lang(ref_text)},
                  label=f"Create {v['name']}", voice_id=vid)


@runner("voice_create")
def run_voice_create(job, a):
    """persona_preview: the whole take becomes the locked persona preview (written first, so finalize keeps it).
    A take over 20 s is cut at a pause below 20 s for the reference, with matching ref_text."""
    src, ref_text, lang = Path(a["src"]), a.get("ref_text"), a.get("lang") or "en"
    if a.get("persona_preview"):
        set_persona_preview(a["vid"], src, ref_text)
    trim = None
    if (wav_dur(src) or 0) > REF_MAX_S:
        src, ref_text, trim = trim_reference(src, ref_text, lang, job)
    try:
        out = finalize_voice(a["vid"], src, ref_text, job)
    finally:
        if trim:
            src.unlink(missing_ok=True)
    return {**out, **({"trimmed": trim} if trim else {})}


RUNNERS["voice_ref"] = run_voice_create


@app.patch("/api/voices/{vid}")
def update_voice(vid: str, body: dict = Body(...)):
    with _lock:
        v = get_voice(vid)
        v.update(clean_voice_fields(body))
        write_json(voice_dir(vid) / "voice.json", v)
    return voice_public(v)


@app.delete("/api/voices/{vid}")
def delete_voice(vid: str):
    with _lock:
        get_voice(vid)
        shutil.rmtree(voice_dir(vid))
    return {"ok": True}


@app.post("/api/voices/{vid}/duplicate")
def duplicate_voice(vid: str, body: dict = Body(default={})):
    v = get_voice(vid)
    fields = clean_voice_fields(body)
    name = fields.get("name") or f"{v['name']} variant"
    nid = f"{slugify(name, 24)}-{uuid.uuid4().hex[:4]}"
    shutil.copytree(voice_dir(vid), VOICES / nid)
    nv = {**v, **fields, "id": nid, "name": name, "created_at": time.time(), "variant_of": vid}
    write_json(VOICES / nid / "voice.json", nv)
    return voice_public(nv)


@app.post("/api/voices/{vid}/preview")
def regen_preview(vid: str, body: dict = Body(default={})):
    v = get_voice(vid)
    if v.get("preview_locked") and not body.get("replace"):
        raise HTTPException(409, "this voice has a locked persona preview; use Replace preview to overwrite it")
    return submit("preview", {"vid": vid, "text": body.get("text") or None, "replace": bool(body.get("replace"))},
                  label=f"Voice preview · {v['name']}", engine=v.get("default_engine") or "omnivoice", voice_id=vid)


@runner("preview")
def run_preview(job, a):
    v = get_voice(a["vid"])
    if v.get("preview_locked") and not a.get("replace"):  # queued before it was locked
        raise RuntimeError("preview is locked")
    d = make_preview(v, text=a.get("text"), job=job, force=bool(a.get("replace")))
    if a.get("replace"):
        with _lock:
            v = get_voice(a["vid"])
            v.pop("preview_locked", None), v.pop("preview_text", None)
            write_json(voice_dir(a["vid"]) / "voice.json", v)
    return {"duration": d, **voice_public(get_voice(a["vid"]))}


@app.post("/api/voices/{vid}/reference")
def replace_reference(vid: str, body: dict = Body(...)):
    v = get_voice(vid)
    src = resolve_source(body.get("source") or {})
    ref_text = body.get("ref_text") or (REF_SENTENCE if (body.get("source") or {}).get("candidate") else None)
    return submit("voice_ref", {"vid": vid, "src": str(src), "ref_text": ref_text}, label=f"New reference {v['name']}",
                  voice_id=vid)


@app.post("/api/design")
def design(body: dict = Body(...)):
    instruct = (body.get("instruct") or "").strip()
    text = (body.get("text") or REF_SENTENCE).strip()[:600]
    n = max(1, min(4, int(body.get("n") or 3)))
    engine = "omnivoice" if body.get("engine") == "omnivoice" else "qwen3"
    if engine == "qwen3" and not instruct:
        raise HTTPException(400, "describe the voice first")
    return submit("design", {"instruct": instruct, "text": text, "n": n, "seed": body.get("seed"),
                             "params": body.get("params"), "engine": engine},
                  label=f"Design ({engine}): {instruct[:60] or 'auto'}", engine=engine)


@runner("design")
def run_design(job, a):
    return design_candidates(job, a["instruct"], a["text"], a["n"], a.get("seed"), a.get("params"), a["engine"],
                             a.get("language"), a.get("measure", False))


# --- quick generate
@app.post("/api/quick")
def quick(body: dict = Body(...)):
    text = (body.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "text is empty")
    body = {**body, "text": text}
    return submit("quick", body, label=f"Quick: {text[:40]}", engine=body.get("engine") or DEFAULT_ENGINE,
                  voice_id=body.get("voice_id"), words=len(text.split()))


@runner("quick")
def run_quick(job, body):
    text = body["text"]
    out = OUTPUTS / "_quick" / f"{time.strftime('%Y%m%d-%H%M%S')}_{slugify(text, 30)}_{job['id'][:4]}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lang = clean_lang(body.get("lang"), False) or detect_lang(text)
    meta = render({**body, "_lang": lang}, text, out, job)
    rec = {"file": out.name, "lang": lang, "created": time.time(), "text": text, "duration": wav_dur(out),
           "elapsed": round(time.time() - t0, 2), **meta, "emotion": body.get("emotion")}
    set_phase(job, "checking transcript…")
    rec["qc"] = qc_take(out, intended_text({"engine": meta["engine"], "text": text}, rec), False, rec.get("lang", "en"))
    rec["id"] = job["id"]
    dbx("INSERT INTO takes(kind, id, file, created, data) VALUES('quick',?,?,?,?)",
        (job["id"], f"_quick/{out.name}", rec["created"], json.dumps(rec, ensure_ascii=False)))
    return {**rec, "url": url_for(out), "file": str(out)}


HIST_KEYS = ("text", "engine", "mode", "voice_id", "instruct", "emotion", "duration", "qc", "created", "lexicon", "elapsed")


@app.get("/api/history")
def history(limit: int = 300, q: str = ""):
    """Every generation, newest first (Studio takes + Quick), from the takes table."""
    projs = {r["id"]: {**json.loads(r["data"] or "{}"), "name": r["name"]} for r in dbq("SELECT id, name, data FROM projects")}
    clips = {(r["project_id"], r["id"]): (r["active"], json.loads(r["data"])) for r in
             dbq("SELECT project_id, id, active, data FROM clips")}
    items = []
    for r in dbq("SELECT * FROM takes ORDER BY created DESC, n DESC LIMIT ?", (max(1, min(5000, limit * 3)),)):
        t, f = json.loads(r["data"]), OUTPUTS / r["file"]
        if t.get("deleted") or not f.exists() or (q and q.lower() not in (t.get("text") or "").lower()):
            continue
        it = {"kind": r["kind"], "take": r["id"], "url": url_for(f), **{k: t.get(k) for k in HIST_KEYS}}
        if r["kind"] == "studio":
            active, cl = clips.get((r["project_id"], r["clip_id"]), (None, None))
            pj = projs.get(r["project_id"]) or {}
            it.update(project=r["project_id"], project_name=pj.get("name"), clip=r["clip_id"],
                      active=active == r["id"], speaker=(cl or {}).get("speaker"),
                      stale=bool(cl) and is_stale(cl, t, pr=pj), clip_exists=cl is not None)
        items.append(it)
        if len(items) >= limit:
            break
    return items


def output_wav(src):
    """/media/outputs/... URL -> existing .wav path inside outputs/ (anything else is refused)."""
    rel = str(src or "").split("?")[0].removeprefix("/media/outputs/")
    p = (OUTPUTS / rel).resolve()
    if not p.is_relative_to(OUTPUTS.resolve()) or p.suffix != ".wav" or not p.is_file():
        raise HTTPException(400, "not a generated file")
    return p


def to_mp3(src, dst, kbps=192):
    # 44.1 kHz: at 24 kHz (MPEG-2 layer III) LAME caps the bitrate at 160 kbps, so 192/320 would be silently lower
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ar", "44100", "-codec:a", "libmp3lame", "-b:a",
                        f"{kbps if kbps in (128, 192, 320) else 192}k", str(dst)], capture_output=True, text=True)
    if r.returncode:
        raise HTTPException(500, "mp3 encode failed: " + r.stderr[-200:])
    return dst


@app.get("/api/download")
def download(src: str, fmt: str = "wav", kbps: int = 192, name: str = ""):
    p = output_wav(src)
    stem = slugify(name, 60) if name else p.stem
    if fmt != "mp3":
        return FileResponse(p, media_type="audio/wav", filename=f"{stem}.wav")
    out = to_mp3(p, TMP / f"dl_{uuid.uuid4().hex[:8]}.mp3", kbps)
    return FileResponse(out, media_type="audio/mpeg", filename=f"{stem}.mp3")


# --- projects
@app.post("/api/split")
def split(body: dict = Body(...)):
    items = parse_script(body.get("text", ""), body.get("mode", "paragraph"))
    out = {"parts": [x["text"] for x in items]}
    if any(x["speaker"] for x in items):
        out["speakers"] = [x["speaker"] for x in items]
    for k in ("chapter", "start", "target"):
        if any(x.get(k) is not None for x in items):
            out[k + "s"] = [x.get(k) for x in items]
    return out


@app.post("/api/script/docx")
async def script_docx(file: UploadFile):
    """Plain text of a .docx (stdlib zipfile + ElementTree; paragraphs -> lines)."""
    import xml.etree.ElementTree as ET
    if Path(file.filename or "").suffix.lower() != ".docx":
        raise HTTPException(400, "only .docx here (.txt/.md are read in the browser)")
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large (max 25 MB)")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            info = z.getinfo("word/document.xml")
            if info.file_size > 50 * 1024 * 1024:
                raise HTTPException(413, "document too large")
            root = ET.fromstring(z.read(info))
    except (zipfile.BadZipFile, KeyError, ET.ParseError):
        raise HTTPException(400, "not a readable .docx")
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paras = ["".join(t.text or "" if t.tag == f"{w}t" else "\t" if t.tag == f"{w}tab" else "\n"
                     for t in p.iter() if t.tag in (f"{w}t", f"{w}tab", f"{w}br")) for p in root.iter(f"{w}p")]
    return {"text": "\n".join(paras).strip()}


@app.get("/api/projects")
def projects():
    out = [project_summary(get_project(r["id"])) for r in dbq("SELECT id FROM projects")]
    return sorted(out, key=lambda p: -(p["updated"] or 0))


@app.post("/api/projects")
def create_project(body: dict = Body(...)):
    name = (body.get("name") or "Untitled project").strip()[:80]
    pid = slugify(name, 40)
    with _lock:
        base, n = pid, 2
        while project_exists(pid):
            pid, n = f"{base}-{n}", n + 1
        items = parse_script(body.get("passage", ""), body.get("split_mode", "paragraph"))
        speakers = auto_speakers([x["speaker"] for x in items if x["speaker"]], body.get("voice_id"),
                                 body.get("speakers") or {})
        clips = [new_clip(x["text"], speaker=x["speaker"], voice_id=speakers.get(x["speaker"], body.get("voice_id")),
                          **{k: x[k] for k in ("chapter", "start", "target") if x.get(k) is not None}) for x in items]
        pr = {"id": pid, "name": name, "passage": body.get("passage", ""), "split_mode": body.get("split_mode", "paragraph"),
              "gap_ms": 400, "created": time.time(), "updated": time.time(), "clips": clips, "speakers": speakers,
              **{k: d for k, (d, _) in PROJ_SETTINGS.items()}}
        put_project(pr)
    return project_public(pr)


def auto_speakers(names, first_voice=None, given=None):
    """Speaker -> library voice: given mapping first, then the chosen voice, then distinct ready voices."""
    ready = [v["id"] for v in list_voices() if (VOICES / v["id"] / "ref.wav").exists() and v.get("ref_text")]
    out, pool = {}, ([first_voice] if first_voice else []) + ready
    for n in dict.fromkeys(names):
        vid = (given or {}).get(n)
        if not (isinstance(vid, str) and vid in ready):
            vid = next((x for x in pool if x not in out.values()), first_voice or (ready or [None])[0])
        out[n] = vid
    return out


@app.patch("/api/projects/{pid}")
def rename_project(pid: str, body: dict = Body(...)):
    with _lock:
        pr = get_project(pid)
        pr["name"] = (str(body.get("name") or "").strip() or pr["name"])[:80]
        pr["updated"] = time.time()
        put_project(pr)
    return project_summary(pr)


@app.post("/api/projects/{pid}/duplicate")
def duplicate_project(pid: str, body: dict = Body(default={})):
    with _lock:
        pr = get_project(pid)
        name = (str((body or {}).get("name") or "").strip() or f"{pr['name']} copy")[:80]
        nid, n = slugify(name, 40), 2
        base = nid
        while project_exists(nid):
            nid, n = f"{base}-{n}", n + 1
        if (OUTPUTS / pid / "takes").exists():
            shutil.copytree(OUTPUTS / pid / "takes", OUTPUTS / nid / "takes", dirs_exist_ok=True)
        for key, base in (("bed", BEDS), ("video", VIDEOS)):  # own copies: deleting/replacing one never breaks the other
            m = pr.get(key)
            if m and (base / m["file"]).exists():
                f = f"{nid}-{uuid.uuid4().hex[:8]}{Path(m['file']).suffix}"
                shutil.copyfile(base / m["file"], base / f)
                pr[key] = {**m, "file": f}
            elif m:
                pr.pop(key)
        pr.update(id=nid, name=name, created=time.time(), updated=time.time())
        put_project(pr)
    return project_summary(pr)


@app.post("/api/projects/{pid}/import_take")
def import_take(pid: str, body: dict = Body(...)):
    """History -> "send to new clip": a new clip with that generation's text/settings and its audio as take 1."""
    src = output_wav(body.get("src"))
    rel = src.relative_to(OUTPUTS.resolve()).as_posix()
    if any(json.loads(r["data"]).get("deleted") for r in dbq("SELECT data FROM takes WHERE file=?", (rel,))):
        raise HTTPException(409, "this take was deleted; restore it first")
    with _lock:
        pr = get_project(pid)
        keys = ("engine", "mode", "voice_id", "instruct", "emotion")
        c = new_clip(str(body.get("text") or "")[:5000], **{k: body[k] for k in keys if body.get(k)})
        tid = f"{c['id']}_01_{uuid.uuid4().hex[:4]}"
        (OUTPUTS / pid / "takes").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, OUTPUTS / pid / "takes" / f"{tid}.wav")
        c["takes"] = [{"id": tid, "file": f"{tid}.wav", "created": time.time(), "duration": wav_dur(src),
                       "text": c["text"], "engine": c["engine"], "voice_id": c.get("voice_id"), "imported_from": src.name,
                       "params": {}, "qc": body.get("qc") if isinstance(body.get("qc"), dict) else None}]
        c["active"] = tid
        pr["clips"].append(c)
        pr["updated"] = time.time()
        put_project(pr)
    return project_public(pr)


@app.get("/api/projects/{pid}")
def project(pid: str):
    return project_public(get_project(pid))


CLIP_FIELDS = {"text", "engine", "mode", "voice_id", "instruct", "upload_id", "ref_text", "emotion", "db_prompt",
               "scene", "speed", "params", "qwen", "db", "speaker", "style", "finish", "target", "start", "gap_after",
               "chapter", "lang"}  # not "active": a stale debounced save would demote a new take


@app.put("/api/projects/{pid}")
def save_project(pid: str, body: dict = Body(...)):
    """Client owns clip settings/order; server owns takes (so a save never drops a take generated meanwhile)."""
    with _lock:
        pr = get_project(pid)
        old = {c["id"]: c for c in pr["clips"]}
        clips, seen = [], set()
        for c in body.get("clips", []):
            cid = c.get("id") if re.fullmatch(r"[a-f0-9]{8}", str(c.get("id"))) else None
            if cid in seen:
                cid = None
            if cid and cid not in old:  # undo of a deleted line: same id, its takes come back from the takes table
                base = new_clip(id=cid, takes=[json.loads(t["data"]) for t in dbq(
                    "SELECT data FROM takes WHERE project_id=? AND clip_id=? ORDER BY created, n", (pid, cid))
                    if not json.loads(t["data"]).get("deleted")])
                base["active"] = c.get("active") if c.get("active") in {t["id"] for t in base["takes"]} else None
            else:
                base = old.get(cid) or new_clip()
            seen.add(base["id"])
            base.update({k: c[k] for k in CLIP_FIELDS if k in c})
            base["style"], base["finish"] = clean_style(base.get("style")), clean_finish(base.get("finish"))
            base["lang"] = clean_lang(base.get("lang"))
            clean_timing(base)
            if base.get("active") not in {t["id"] for t in base["takes"]}:
                base["active"] = base["takes"][-1]["id"] if base["takes"] else None
            clips.append(base)
        pr.update(name=(body.get("name") or pr["name"])[:80], passage=body.get("passage", pr.get("passage", "")),
                  split_mode=body.get("split_mode", pr.get("split_mode")),
                  gap_ms=max(0, min(10000, int(body.get("gap_ms", pr.get("gap_ms", 400)) or 0))),
                  speakers={str(k)[:40]: v for k, v in (body.get("speakers", pr.get("speakers")) or {}).items()
                            if v is None or isinstance(v, str)},
                  clips=clips, updated=time.time())
        pr.update(clean_proj_settings({**{k: pr.get(k, d) for k, (d, _) in PROJ_SETTINGS.items()}, **body}))
        put_project(pr)
    return project_public(pr)


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    """Rows go; so do the project's video, bed and export/preview caches (a bed/video file another project still
    references stays). Takes in outputs/<pid>/takes stay, as the UI says."""
    with _lock:
        pr = get_project(pid)
        c = db()
        try:
            with c:
                c.execute("DELETE FROM takes WHERE project_id=?", (safe_id(pid),))
                c.execute("DELETE FROM projects WHERE id=?", (pid,))
        finally:
            c.close()
        used = {(k, (json.loads(r["data"] or "{}").get(k) or {}).get("file")) for r in dbq("SELECT data FROM projects")
                for k in ("bed", "video")}
    for key, base in (("bed", BEDS), ("video", VIDEOS)):
        f = (pr.get(key) or {}).get("file")
        if f and (key, f) not in used:
            (base / f).unlink(missing_ok=True)
    d = OUTPUTS / pid
    with proj_lock(pid):
        for f in [*d.glob(f"{pid}_full*"), *d.glob(f"{pid}_video*")]:
            f.unlink(missing_ok=True)
        shutil.rmtree(d / "takes" / "exp", ignore_errors=True)
    return {"ok": True}


DRAFT = {"dramabox": ("db", "steps", 16, 30), "omnivoice": ("params", "num_step", 16, 32)}  # engine: (key, param, draft, default)
SLOW_S = 60.0  # plan ETA above which a faster draft is offered (never applied silently)


def draft_clip(c):
    """The clip with the engine's draft step count (fewer diffusion steps: about half the time, a little rougher)."""
    k, p, n, _ = DRAFT[c.get("engine") or DEFAULT_ENGINE]
    cur = (c.get(k) or {}).get(p)
    return {**c, k: {**(c.get(k) or {}), p: min(n, cur) if cur else n}}


def enqueue_clip(pr, c, reseed=False, draft=False):
    draft = bool(draft) and (c.get("engine") or DEFAULT_ENGINE) in DRAFT
    return submit("clip", {"pid": pr["id"], "cid": c["id"], "reseed": reseed, "draft": draft}, label=("Draft: " if draft else "") + (c.get("text") or "")[:50],
                  engine=c.get("engine") or DEFAULT_ENGINE, project=pr["id"], clip=c["id"], voice_id=c.get("voice_id"),
                  words=len((c.get("text") or "").split()))


@runner("clip")
def run_clip(job, a):
    return generate_clip_job(a["pid"], a["cid"], a.get("reseed"), a.get("draft"))(job)


@app.post("/api/projects/{pid}/clips/{cid}/generate")
def gen_clip(pid: str, cid: str, body: dict = Body(default={})):
    pr = get_project(pid)
    c = next((c for c in pr["clips"] if c["id"] == cid), None)
    if not c:
        raise HTTPException(404, "clip not found")
    return enqueue_clip(pr, c, bool((body or {}).get("reseed")))


@app.post("/api/projects/{pid}/clips/{cid}/takes/{tid}/delete")
def delete_take(pid: str, cid: str, tid: str, body: dict = Body(default={})):
    """Soft delete (restore: true brings it back): the row and the audio stay, so the page can undo it."""
    restore = bool((body or {}).get("restore"))
    with _lock:
        get_project(pid)
        row = dbq("SELECT data FROM takes WHERE project_id=? AND clip_id=? AND id=?", (pid, cid, tid))
        if not row:
            raise HTTPException(404, "take not found")
        d = json.loads(row[0]["data"])
        d.pop("deleted", None) if restore else d.update(deleted=time.time())
        dbx("UPDATE takes SET data=? WHERE project_id=? AND id=?", (json.dumps(d, ensure_ascii=False), pid, tid))
        pr = get_project(pid)
        c = next((c for c in pr["clips"] if c["id"] == cid), None)
        if c is not None:
            if restore and body.get("active"):
                c["active"] = tid
            elif c.get("active") not in {t["id"] for t in c["takes"]}:
                c["active"] = c["takes"][-1]["id"] if c["takes"] else None
            pr["updated"] = time.time()
            put_project(pr)
    return project_public(get_project(pid))


@app.post("/api/projects/{pid}/clips/{cid}/active")
def set_active(pid: str, cid: str, body: dict = Body(...)):
    with _lock:
        pr = get_project(pid)
        c = next((c for c in pr["clips"] if c["id"] == cid), None)
        if not c:
            raise HTTPException(404, "clip not found")
        if body.get("take_id") not in {t["id"] for t in c.get("takes", [])}:
            raise HTTPException(400, "take not found")
        c["active"] = body["take_id"]
        pr["updated"] = time.time()
        put_project(pr)
    return project_public(pr)


@app.post("/api/projects/{pid}/generate_all")
def gen_all(pid: str, body: dict = Body(default={})):
    pr = get_project(pid)
    only_missing, only_stale = bool(body.get("only_missing")), bool(body.get("only_stale"))
    jobs, errors = [], []
    body = {**body, "scope": body.get("scope") or ("stale" if only_stale else "missing" if only_missing else "all")}
    ids = set(body.get("ids") or [])
    switched = []
    for item in plan_items(pr, body):
        c = next(x for x in pr["clips"] if x["id"] == item["id"])
        if ids and c["id"] not in ids:
            continue
        if item["action"] == "reuse":
            continue
        if item["action"] == "switch" and not body.get("force"):
            switched.append(c["id"])
            set_active(pid, c["id"], {"take_id": item["take"]})
            continue
        try:
            jobs.append(enqueue_clip(pr, c, draft=body.get("draft")))
        except HTTPException as e:
            errors.append({"clip": c["id"], "error": e.detail})
    return {"jobs": jobs, "errors": errors, "switched": switched}


@app.get("/api/projects/{pid}/export.zip")
def export_zip(pid: str, fmt: str = "wav", kbps: int = 192):
    pr = get_project(pid)
    with proj_lock(pid):
        files, skipped = materialize(pr)
        if not files:
            raise HTTPException(400, "no generated clips yet")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                if fmt == "mp3":
                    mp3 = to_mp3(f, TMP / f"zip_{uuid.uuid4().hex[:8]}.mp3", kbps)
                    z.write(mp3, f.with_suffix(".mp3").name)
                    mp3.unlink()
                else:
                    z.write(f, f.name)
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{pid}_{fmt if fmt == "mp3" else "wav"}.zip"',
                             "X-Skipped-Clips": ",".join(map(str, skipped))})


def export_joined(pid, gap_ms=None, bed=True):
    pr = get_project(pid)
    out, tl = join_project(pr, gap_ms, bed)
    return out, {"X-Skipped-Clips": ",".join(map(str, tl["skipped"]))}


@app.get("/api/projects/{pid}/export.wav")
def export_wav(pid: str, gap_ms: int | None = None):
    out, h = export_joined(pid, gap_ms)
    return FileResponse(out, media_type="audio/wav", filename=out.name, headers=h)


@app.get("/api/projects/{pid}/export.mp3")
def export_mp3(pid: str, gap_ms: int | None = None, kbps: int = 192):
    with proj_lock(pid):
        out, h = export_joined(pid, gap_ms)
        mp3 = encode_joined(out, "mp3", kbps)
    return FileResponse(mp3, media_type="audio/mpeg", filename=mp3.name, headers=h)


@app.get("/api/projects/{pid}/export.m4a")
def export_m4a(pid: str, gap_ms: int | None = None, kbps: int = 192):
    with proj_lock(pid):
        out, h = export_joined(pid, gap_ms)
        m4a = encode_joined(out, "m4a", kbps)
    return FileResponse(m4a, media_type="audio/mp4", filename=m4a.name, headers=h)


@app.post("/api/dbprompt")
def build_db_prompt(body: dict = Body(...)):
    v = get_voice(body["voice_id"]) if body.get("voice_id") else None
    return {"prompt": dramabox_prompt(v, body.get("emotion"), body.get("text", ""), body.get("scene"))}


# --- AI director (Gemma inside the DramaBox worker)
def _director(fn, *a):
    try:
        return fn(*a)
    except HTTPException:
        raise
    except (RuntimeError, ValueError) as e:
        raise HTTPException(502, str(e))


@app.post("/api/direct")
def direct(body: dict = Body(...)):
    text = (body.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "text is empty")
    engine = body.get("engine", "dramabox")
    emotion = body.get("emotion") or "warm"
    arc = (body.get("arc") or "").strip()
    v = get_voice(body["voice_id"]) if body.get("voice_id") else None
    if engine == "dramabox":
        return direct_dramabox(text, v, emotion, arc, body.get("scene") or "")
    if engine == "qwen3":
        return _director(direct_qwen3, text, v, emotion, arc)
    return _director(direct_omni, text, emotion, arc, v)


@app.post("/api/projects/{pid}/direct_all")
def direct_all_ep(pid: str, body: dict = Body(default={})):
    """Proposals only (engine + emotion + DramaBox prompt per clip); the UI applies what the user accepts."""
    return _director(direct_all, get_project(pid), (body.get("intent") or "").strip())


@app.post("/api/director/voice_profile")
def voice_profile_ep(body: dict = Body(...)):
    idea = (body.get("idea") or "").strip()
    if not idea:
        raise HTTPException(400, "describe the idea first")
    vid = body.get("voice_id")
    return _director(voice_profile, idea[:400], get_voice(vid) if vid else None)


@app.post("/api/projects/{pid}/clips/{cid}/tune")
def tune(pid: str, cid: str, body: dict = Body(...)):
    fb = (body.get("feedback") or "").strip()
    if not fb:
        raise HTTPException(400, "write what should change")
    pr = get_project(pid)
    c = next((c for c in pr["clips"] if c["id"] == cid), None)
    if not c:
        raise HTTPException(404, "clip not found")
    t = next((t for t in c.get("takes", []) if t["id"] == body.get("take_id")), None) or active_take(c)
    if not t:
        raise HTTPException(400, "generate a take first")
    return _director(tune_proposal, c, {**t, "_pid": pid}, fb[:600])


@app.post("/api/analyze")
def analyze_ep(body: dict = Body(...)):
    """Metrics for a take: {project, clip, take_id?}."""
    pr = get_project(body.get("project", ""))
    c = next((c for c in pr["clips"] if c["id"] == body.get("clip")), None)
    t = c and (next((t for t in c.get("takes", []) if t["id"] == body.get("take_id")), None) or active_take(c))
    if not t:
        raise HTTPException(404, "take not found")
    return analyze(take_path(pr["id"], t), intended_text(c, t), True, t.get("normalized"), t.get("lang") or "en")


# --- style + finish sliders, presets
@app.post("/api/style/plan")
def style_plan_ep(body: dict = Body(...)):
    """What the Style sliders will really do for this engine/mode (descriptions, params, greyed-out sliders)."""
    v = get_voice(body["voice_id"]) if body.get("voice_id") and (VOICES / safe_id(body["voice_id"])).exists() else {}
    engine = body.get("engine") if body.get("engine") in LEX_ENGINES else DEFAULT_ENGINE
    st = {**(v.get("style") or {}), **(body.get("style") or {})}
    base = body.get("instruct") or (v.get("qwen3_description") if engine == "qwen3" else "") or ""
    plan = style_plan(engine, body.get("mode") or "voice", st, base)
    if engine == "qwen3" and (body.get("mode") or "voice") == "voice":
        plan["variant_description"] = ((v.get("qwen3_description") or v.get("description") or "").rstrip(". ") +
                                       (". " + style_phrases(clean_style(st)).capitalize() + "." if clean_style(st) else ""))
    if engine == "omnivoice" and body.get("mode") == "design":
        plan["attributes"] = style_attrs(body.get("instruct"), plan["style"])
    if body.get("text") and plan["text_rule"] == "pauses":
        plan["text_preview"] = repunctuate(body["text"], clean_style(st).get("pauses", 0))
    return plan


@app.post("/api/finish")
def finish_ep(body: dict = Body(...)):
    """Apply Finish sliders to a take (derived file, raw kept) and measure before/after."""
    src = output_wav(body.get("src"))
    f = clean_finish(body.get("finish"))
    out = apply_finish(src, f)
    res = {"url": url_for(out), "chain": finish_chain(f), "finish": f}
    if body.get("measure"):
        res.update(before=measure(src), after=measure(out))
    return res


BUILTIN_PRESETS = {
    "Calm narrator": {"style": {"pace": -0.3, "energy": -0.4, "warmth": 0.3, "pauses": 0.4, "expressiveness": -0.2},
                      "finish": {"loudness": -18, "warmth": 1.5, "max_pause": 0.9}},
    "ASMR close-mic": {"style": {"pace": -0.6, "energy": -0.8, "breathiness": 0.9, "pauses": 0.6},
                       "finish": {"loudness": -24, "warmth": 3, "air": 2, "deess": 0.4}},
    "Upbeat promo": {"style": {"pace": 0.4, "energy": 0.8, "expressiveness": 0.6, "pauses": -0.4},
                     "finish": {"loudness": -14, "air": 2, "max_pause": 0.35}},
    "Warm storyteller": {"style": {"warmth": 0.7, "expressiveness": 0.4, "pauses": 0.3, "pace": -0.15},
                         "finish": {"loudness": -18, "warmth": 2, "room": 0.15}},
    "Podcast clean": {"style": {}, "finish": {"loudness": -16, "deess": 0.3, "max_pause": 0.6}},
}


def seed_presets():
    for n, d in BUILTIN_PRESETS.items():
        dbx("INSERT OR IGNORE INTO presets(name, builtin, data) VALUES(?, 1, ?)", (n, json.dumps(d)))


seed_presets()


@app.get("/api/presets")
def presets():
    return [{"name": r["name"], "builtin": bool(r["builtin"]), **json.loads(r["data"])}
            for r in dbq("SELECT * FROM presets ORDER BY builtin DESC, name")]


@app.post("/api/presets")
def preset_save(body: dict = Body(...)):
    name = " ".join(str(body.get("name") or "").split())[:40]
    if not name:
        raise HTTPException(400, "name the preset")
    if dbq("SELECT 1 FROM presets WHERE name=? AND builtin=1", (name,)):
        raise HTTPException(409, "built-in presets can't be overwritten, pick another name")
    dbx("INSERT INTO presets(name, builtin, data) VALUES(?, 0, ?) ON CONFLICT(name) DO UPDATE SET data=excluded.data",
        (name, json.dumps({"style": clean_style(body.get("style")), "finish": clean_finish(body.get("finish"))})))
    return presets()


@app.delete("/api/presets/{name}")
def preset_delete(name: str):
    dbx("DELETE FROM presets WHERE name=? AND builtin=0", (name,))
    return presets()


@app.post("/api/director/explain")
def explain_settings(body: dict = Body(...)):
    """2–3 sentences on how the current slider combination will sound + one suggestion (Gemma)."""
    if "gemma" not in DBOX.health().get("loaded", []) and not body.get("allow_load"):
        raise HTTPException(409, "Gemma is not loaded, loading it takes ~1 min and ~24 GB")
    engine = body.get("engine") or DEFAULT_ENGINE
    plan = style_plan(engine, body.get("mode") or "voice", body.get("style") or {}, body.get("instruct") or "")
    msg = (f"Engine: {engine} ({body.get('mode') or 'voice'}). Style sliders (-1..+1, 0 neutral): "
           f"{json.dumps(clean_style(body.get('style')))}. What they map to: {json.dumps({k: plan[k] for k in ('params', 'tempo', 'description', 'disabled')})}. "
           f"Finish (post-processing): {json.dumps(clean_finish(body.get('finish')))} -> ffmpeg {finish_chain(body.get('finish'))}. "
           f"Clip duration {body.get('duration') or 'unknown'} s.")
    vid = body.get("voice_id")
    cv = get_voice(vid) if vid and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,80}", str(vid)) and (VOICES / vid / "voice.json").exists() else None
    out, src = _director(director_chat, with_character([{"role": "system", "content": "You explain TTS voice settings to a narrator in "
                         "plain words. In 2-3 sentences say how this combination will sound, then give ONE concrete "
                         "suggestion starting with 'Try:'. No lists, no markdown."}, {"role": "user", "content": msg}], cv),
                         False, 220, 0.4)
    return {"text": out.strip(), "source": src}


@app.post("/api/backup")
def backup_db():
    return db_backup()


# --- pronunciation lexicon
@app.get("/api/lexicon")
def lexicon_list():
    return [lex_public(e) for e in lex_entries()]


def lex_sample_from(e, body):
    """Attach a recording: a fresh upload, or the trimmed sample of a learn job."""
    if body.get("upload_id"):
        src = UPLOADS / f"{safe_id(body['upload_id'])}.wav"
    elif body.get("learn_job"):
        src = TMP / f"lex_{safe_id(body['learn_job'])}_sample.wav"
    else:
        return
    if not src.exists():
        raise HTTPException(404, "recording not found (expired?), record again")
    if (wav_dur(src) or 0) > 15:
        raise HTTPException(400, "keep the recording under 15 s, just the word")
    (LEXDIR / e["id"]).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, LEXDIR / e["id"] / "sample.wav")
    e["sample"] = f"lexicon/{e['id']}/sample.wav"


def lex_learn_from(e, body):
    """Keep the learn run (phonemes, every candidate tried + scores) with the word so it can be re-tuned later."""
    if not body.get("learn_job"):
        return
    j = get_job(safe_id(body["learn_job"]))
    if not j or j["kind"] != "learn" or j["status"] != "done":
        raise HTTPException(400, "learn run not found")
    r = j["result"]
    e["learn"] = {"job": j["id"], "at": time.time(), "sample_phonemes": r.get("sample_phonemes"),
                  "sample_plain": r.get("sample_plain"), "voice_id": r.get("voice_id"),
                  "engines": {k: {"tried": [{x: c.get(x) for x in ("text", "source", "round", "score", "plain")}
                                            for c in v["tried"]], "rounds": v["rounds"], "best": v["best"],
                                  "best_score": v["best_score"], "generalization": (v["top"] or [{}])[0].get("generalization")}
                              for k, v in r["engines"].items()}}
    if not body.get("phonemes"):
        best = next(iter(r["engines"].values()), {}).get("top") or [{}]
        e["phonemes"] = r.get("sample_phonemes") or best[0].get("phonemes") or []


@app.post("/api/lexicon")
def lexicon_create(body: dict = Body(...)):
    with _lock:
        e = clean_lex(body, {"case_sensitive": True, "enabled": True, "hint": "", "spoken": {}, "phonemes": []})
        if "word" not in e:
            raise HTTPException(400, "type the word first")
        if any(x["word"] == e["word"] for x in lex_entries()):
            raise HTTPException(409, f"“{e['word']}” is already in the lexicon, edit it instead")
        e.update(id=f"{slugify(e['word'], 30)}-{uuid.uuid4().hex[:4]}", created_at=time.time())
        lex_sample_from(e, body)
        lex_learn_from(e, body)
        put_lex(e)
    return lex_public(e)


@app.put("/api/lexicon/{lid}")
def lexicon_update(lid: str, body: dict = Body(...)):
    with _lock:
        e = clean_lex(body, get_lex(lid))
        lex_sample_from(e, body)
        lex_learn_from(e, body)
        put_lex(e)
    return lex_public(e)


@app.delete("/api/lexicon/{lid}")
def lexicon_delete(lid: str):
    with _lock:
        get_lex(lid)
        dbx("DELETE FROM lexicon WHERE id=?", (lid,))
        shutil.rmtree(LEXDIR / lid, ignore_errors=True)
    return {"ok": True}


@app.post("/api/lexicon/learn")
def lexicon_learn(body: dict = Body(...)):
    """Queue the one-click learn pipeline. body: word, hint?, upload_id? | lexicon_id?, engines?, voice_id?, director?"""
    word = " ".join(str(body.get("word") or "").split())[:60]
    if not re.search(r"\w", word):
        raise HTTPException(400, "type the word first")
    a = {"word": word, "hint": str(body.get("hint") or "")[:200], "engines": [e for e in body.get("engines") or ["qwen3"]
                                                                              if e in LEX_ENGINES][:3],
         "voice_id": safe_id(body["voice_id"]) if body.get("voice_id") else None, "director": bool(body.get("director"))}
    if body.get("upload_id"):
        a["upload_id"] = safe_id(body["upload_id"])
    if body.get("lexicon_id"):
        e = get_lex(body["lexicon_id"])
        a["lexicon_id"] = e["id"]
        if (e.get("learn") or {}).get("engines"):  # Improve match: seed with the best spellings tried last time
            a["previous"] = [(c["text"], "tried before") for v in e["learn"]["engines"].values()
                             for c in sorted(v["tried"], key=lambda c: -(c.get("score") or 0))[:3]]
    return submit("learn", a, label=f"Learn “{word}”", engine=a["engines"][0])


@runner("learn")
def run_learn(job, a):
    return learn(job, a)


@app.post("/api/lexicon/preview")
def lexicon_preview(body: dict = Body(...)):
    """Speak a carrier sentence with the given (possibly unsaved) spelling, one queue item per voice (max 3)."""
    e = clean_lex(body, {"case_sensitive": body.get("case_sensitive", True), "enabled": True, "spoken": {}})
    if "word" not in e:
        raise HTTPException(400, "type the word first")
    engine = body.get("engine") if body.get("engine") in LEX_ENGINES else "qwen3"
    text = (str(body.get("text") or "").strip() or CARRIER.format(w=e["word"]))[:300]
    vids = [safe_id(v) for v in (body.get("voice_ids") or [])][:3] or [None]
    return [submit("lex_preview", {"entry": e, "engine": engine, "text": text, "voice_id": vid},
                   label=f"Pronunciation · {e['word']} · {get_voice(vid)['name'] if vid else 'default voice'}",
                   engine=engine, voice_id=vid, words=len(text.split())) for vid in vids]


@runner("lex_preview")
def run_lex_preview(job, a):
    vid = a.get("voice_id") or next((v["id"] for v in list_voices() if v.get("ref_text")), None)
    out = TMP / f"lexprev_{job['id']}.wav"
    meta = render({"engine": a["engine"], "mode": "voice", "voice_id": vid, "emotion": "narrator"}, a["text"], out,
                  job, lex=[a["entry"]])
    return {"url": url_for(out), "duration": wav_dur(out), "voice_id": vid, "engine": a["engine"],
            "spoken": meta.get("spoken") or a["text"], "lexicon": meta.get("lexicon", [])}


@app.post("/api/pron_check")
def pron_check_ep(body: dict = Body(...)):
    """Approximate per-word pronunciation check of a take (phoneme recognizer, fuzzy match)."""
    pr = get_project(body.get("project", ""))
    c = next((c for c in pr["clips"] if c["id"] == body.get("clip")), None)
    t = c and (next((t for t in c.get("takes", []) if t["id"] == body.get("take_id")), None) or active_take(c))
    if not t:
        raise HTTPException(404, "take not found")
    hits = t.get("lexicon") or []
    if not hits:
        raise HTTPException(400, "no taught words were applied in this take")
    return submit("pron_check", {"path": str(take_path(pr["id"], t)), "hits": hits},
                  label=f"Pronunciation check · {', '.join(hits)}", engine="phonemes", project=pr["id"], clip=c["id"])


@runner("pron_check")
def run_pron_check(job, a):
    p = Path(a["path"]).resolve()
    if not p.is_relative_to(OUTPUTS.resolve()):
        raise RuntimeError("bad path")
    return pron_check(p, a["hits"])


# ---------------------------------------------------------------- phase 2 endpoints
@app.post("/api/markup")
def markup_ep(body: dict = Body(...)):
    """Parse inline markup (the client never parses it itself) + duration estimate / fit dot for the line.
    {"items": [...]} parses a whole project in one call and returns a list."""
    cps = cps_table()  # once per request, not per line
    if isinstance(body.get("items"), list):
        return [markup_one(x if isinstance(x, dict) else {}, cps) for x in body["items"][:2000]]
    return markup_one(body, cps)


def markup_one(body, cps):
    text = str(body.get("text") or "")[:5000]
    mk = parse_markup(text)
    out = {"tokens": mk["tokens"], "plain": mk["plain"], "segments": mk["segments"], "emotion": mk["emotion"],
           "pause_total": mk["pause_total"]}
    if mk["note"] or mk["emotion_cut"] or KANA_RE.search(text):
        out["note"] = "; ".join(x for x in (JA_NOTE if KANA_RE.search(text) else None, mk["note"], mk["emotion_cut"]) if x)
    if body.get("engine") or body.get("target"):
        lang = clean_lang(body.get("lang")) or "auto"
        out["lang"] = detect_lang(text) if lang == "auto" else lang
        out["estimate"] = estimate(text, body.get("engine"), body.get("voice_id"), body.get("target"), cps, out["lang"])
        eng, mode = body.get("engine") or DEFAULT_ENGINE, body.get("mode") or "voice"
        if mk["emotion"] and not (eng == "dramabox" or (eng == "qwen3" and mode == "design")):
            ign = f"[emotion] is ignored by {ENGINE_LABEL.get(eng, eng)} {'library voices' if mode == 'voice' else ''}".strip()
            out["note"] = "; ".join(x for x in (ign, out.get("note")) if x)
    return out


@app.post("/api/clean")
def clean_ep(body: dict = Body(...)):
    r = clean_script(str(body.get("text") or "")[:500000])
    if body.get("normalize"):
        before = r["text"]
        r["text"] = "\n".join(normalize_en(l) for l in before.split("\n"))
        if r["text"] != before:
            r["changes"].append({"what": "numbers and abbreviations", "count": sum(
                a != b for a, b in zip(before.split(), r["text"].split())), "examples": []})
    return r


@app.post("/api/normalize")
def normalize_ep(body: dict = Body(...)):
    return {"text": normalize_en(str(body.get("text") or "")[:20000])}


@app.post("/api/estimate")
def estimate_ep(body: dict = Body(...)):
    cps = cps_table()
    return [estimate(x.get("text"), x.get("engine"), x.get("voice_id"), x.get("target"), cps) for x in (body.get("items") or [])[:500]]


@app.post("/api/projects/{pid}/plan")
def plan_ep(pid: str, body: dict = Body(default={})):
    """Plan before run: generate N, reuse M, K won't fit, ETA from each engine's measured real-time factor."""
    pr = get_project(pid)
    items = plan_items(pr, body or {})
    rtf = rtf_by_engine()
    gen = [x for x in items if x["action"] == "generate"]
    eta = lambda draft: round(sum(rtf.get(x["engine"], 1.0) * max(1.0, x["est"]) *
                                  (DRAFT[x["engine"]][2] / DRAFT[x["engine"]][3] if draft and x["engine"] in DRAFT else 1) + 2.0
                                  for x in gen), 1)
    full, fast = eta(False), eta(True)
    offer = None
    if full > SLOW_S and fast < full - 5:
        n = sum(x["engine"] in DRAFT for x in gen)
        offer = {"eta_s": fast, "lines": n, "label": f"Faster draft: about {fmt_s(fast)} instead of {fmt_s(full)}",
                 "detail": f"{n} DramaBox or OmniVoice lines render with fewer diffusion steps: a little rougher. "
                           "Draft takes are marked and stay stale, so Generate stale later renders them in full. "
                           "Qwen3 has no draft mode."}
    return {"items": items, "draft_offer": offer, "draft": bool(body.get("draft") and offer), "generate": len(gen), "reuse": sum(x["action"] != "generate" for x in items),
            "switch": sum(x["action"] == "switch" for x in items), "wont_fit": sum(x["fit"] == "wont_fit" for x in items),
            "eta_s": fast if body.get("draft") and offer else full, "eta_full_s": full, "rtf": rtf}


def fmt_s(s):
    return f"{int(s // 60)} min {int(s % 60)} s" if s >= 60 else f"{int(s)} s"


@app.get("/api/pace/eval")
def pace_eval_ep():
    """Per-voice pace estimates: in-sample vs held-out error vs the engine-wide rate."""
    return pace_eval()


@app.post("/api/projects/{pid}/fit")
def fit_ep(pid: str):
    """Fit all: trim / pause / tempo factors and classification per slotted clip (applied at export)."""
    pr = get_project(pid)
    with proj_lock(pid):
        rows = [fit_public(r) for r in fit_plan(pr)]
    return {"clips": [r for r in rows if r], "place": pr.get("fit_place", "after"), "max_factor": FIT_MAX}


@app.get("/api/projects/{pid}/loudness")
def loudness_ep(pid: str):
    """Measured LUFS / true peak per clip before (take + Finish) and after export processing (fit + loudness)."""
    pr = get_project(pid)
    clips, _ = project_clips(pr)
    out = []
    for it in clips:
        c = pr["clips"][it["i"]]
        t = active_take(c)
        before = loudness(apply_finish(take_path(pr["id"], t), effective(c, "finish")))
        tmp = TMP / f"ld_{uuid.uuid4().hex[:8]}.wav"
        write_wav(tmp, it["a"])
        after = loudness(tmp)
        tmp.unlink(missing_ok=True)
        tgt = float(pr.get("lufs", -16))
        short = round(tgt - after["lufs"], 1) if after.get("lufs") is not None and tgt - after["lufs"] > 0.5 else None
        out.append({"n": it["i"] + 1, "id": c["id"], "engine": t.get("engine"), "before": before, "after": after,
                    **({"shortfall_lu": short, "note": f"{short} LU under the target to keep true peak at or below -1 dBTP"}
                       if short else {})})
    return {"target": pr.get("lufs", -16), "tp_ceiling": -1.0, "clips": out}


@app.post("/api/quality")
def quality_ep(body: dict = Body(...)):
    return {"warnings": quality(output_wav(body.get("src")))}


@app.post("/api/shorten")
def shorten_ep(body: dict = Body(...)):
    """Gemma rewrites a line to about target_chars characters (only when loaded, or after the user agreed to load)."""
    text = str(body.get("text") or "").strip()
    n = int(body.get("target_chars") or 0)
    if not text or n < 5:
        raise HTTPException(400, "need the text and a target length")
    if "gemma" not in DBOX.health().get("loaded", []) and not body.get("allow_load"):
        raise HTTPException(409, "Gemma is not loaded. Loading it takes about a minute and ~24 GB")
    keep = re.findall(r"\[\[[^\]]*\]\]|\[[^\]]*\]", text)  # markup the rewrite must keep
    sys_ = ("You shorten a voice-over line so it fits a time slot. Keep the meaning, the tone and all names. Cut filler "
            "words and secondary detail first. Write natural spoken English. Output only the new line, no quotes, "
            "no brackets" + (f", but keep these markup tags exactly: {' '.join(keep)}" if keep else "") + ".")
    best, src, msgs = None, "", [{"role": "system", "content": sys_}, {"role": "user", "content":
                                 f"Rewrite in at most {n} characters, about {max(3, n // 6)} words (now {len(text)}):\n{text}"}]
    for _ in range(2):  # one retry when the first answer is still too long
        out, src = _director(director_chat, msgs, False, 200, 0.4)
        out = out.strip().strip('"').strip()
        out = re.sub(r"\s*\[(?!\[)[^\]]*\](?!\])", lambda m: m.group(0) if m.group(0).strip() in keep else "", out).strip()
        if best is None or len(out) < len(best):
            best = out
        if len(best) <= n * 1.1:
            break
        msgs += [{"role": "assistant", "content": out},
                 {"role": "user", "content": f"Still {len(out)} characters. Cut harder: at most {n}."}]
    out = best
    return {"text": out, "chars": len(out), "target_chars": n, "source": src}


@app.get("/api/projects/{pid}/preview")
def joined_preview(pid: str):
    """Joined voice-over for the in-app video preview: {url, timeline}."""
    out, tl = join_project(get_project(pid))
    return {"url": url_for(out), "timeline": tl}


async def save_upload(file, dst, limit, exts):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in exts:
        raise HTTPException(400, f"unsupported file type {ext or '?'} (use {', '.join(sorted(exts))})")
    size = 0
    with open(dst, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                f.close()
                dst.unlink(missing_ok=True)
                raise HTTPException(413, f"file too large (max {limit // (1 << 20)} MB)")
            f.write(chunk)
    return ext


def ffprobe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True)
    return json.loads(r.stdout or "{}") if r.returncode == 0 else {}


@app.post("/api/projects/{pid}/video")
async def video_upload(pid: str, file: UploadFile):
    pr = get_project(pid)
    tok = uuid.uuid4().hex[:8]
    tmp = VIDEOS / f"{safe_id(pid)}-{tok}.part"
    ext = await save_upload(file, tmp, MAX_VIDEO, VIDEO_EXT)
    info = ffprobe(tmp)
    v = [s for s in info.get("streams", []) if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") != 1]
    if not v:
        tmp.unlink(missing_ok=True)
        raise HTTPException(400, "no video stream found in that file")
    dst = tmp.with_suffix(ext)
    os.replace(tmp, dst)
    old = pr.get("video")
    with _lock:
        pr = get_project(pid)
        pr["video"] = {"file": dst.name, "name": Path(file.filename).name[:120], "duration": round(float(info["format"]["duration"]), 3),
                       "codec": v[0].get("codec_name"), "width": v[0].get("width"), "height": v[0].get("height"),
                       "has_audio": any(s.get("codec_type") == "audio" for s in info.get("streams", []))}
        put_project(pr)
    if old and old.get("file") != dst.name:
        (VIDEOS / old["file"]).unlink(missing_ok=True)
    return video_public(pr)


def video_public(pr):
    v = pr.get("video")
    return {**v, "url": f"/media/video/{v['file']}"} if v else None


@app.get("/api/projects/{pid}/video")
def video_get(pid: str):
    return video_public(get_project(pid))


@app.delete("/api/projects/{pid}/video")
def video_delete(pid: str):
    with _lock:
        pr = get_project(pid)
        v = pr.pop("video", None)
        put_project(pr)
    if v:
        (VIDEOS / v["file"]).unlink(missing_ok=True)
    return {"ok": True}


MP4_COPY = {"h264", "hevc", "av1", "vp9", "mpeg4"}  # video codecs that can be stream-copied into MP4


@functools.cache
def h264_encoder():
    r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return next((e for e in ("libx264", "h264_videotoolbox") if f" {e} " in r), None)


@app.get("/api/projects/{pid}/export.mp4")
def export_mp4(pid: str, keep_original: int | None = None):
    """Video stream copied when MP4 can hold it (else re-encoded to H.264, said in X-Export-Note), joined voice-over
    (AAC) muxed; optional original audio ducked under the voice. Written to a temp file, then renamed."""
    pr = get_project(pid)
    v = pr.get("video")
    if not v or not (VIDEOS / v["file"]).exists():
        raise HTTPException(400, "attach a video first")
    with proj_lock(pid):
        return _export_mp4(pr, v, keep_original)


def _export_mp4(pr, v, keep_original):
    pid = pr["id"]
    wav, tl = join_project(pr)
    dur = float(v["duration"])
    voice = load_mono(wav)
    voice = np.concatenate([voice, np.zeros(max(0, int(dur * SR) - len(voice)), np.float32)])[: int(dur * SR)]
    keep = pr.get("keep_original") if keep_original is None else bool(keep_original)
    if keep and v.get("has_audio"):
        orig = TMP / f"orig_{uuid.uuid4().hex[:8]}.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(VIDEOS / v["file"]), "-vn", "-ac", "1", "-ar", str(SR), str(orig)],
                       capture_output=True)
        voice = mix_under(voice, load_mono(orig), float(pr.get("original_db", -6)), loop=False)
        orig.unlink(missing_ok=True)
    mixwav = wav.with_name(wav.stem + ".mp4audio.wav")
    write_wav(mixwav, voice)
    dst = OUTPUTS / pid / f"{pid}_video.mp4"
    tmp = dst.with_name(dst.stem + ".part.mp4")
    vc, note = ["-c:v", "copy"], None
    if (v.get("codec") or "") not in MP4_COPY:
        enc = h264_encoder()
        if not enc:
            mixwav.unlink(missing_ok=True)
            raise HTTPException(400, f"{v.get('codec')} video can't go into an MP4 as is, and this ffmpeg has no H.264 encoder")
        vc = ["-c:v", enc, "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
              *(["-crf", "18", "-preset", "veryfast"] if enc == "libx264" else ["-b:v", "12M"])]
        note = f"Video re-encoded to H.264 ({v.get('codec')} can't be copied into MP4)"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(VIDEOS / v["file"]), "-i", str(mixwav), "-map", "0:v:0",
                        "-map", "1:a:0", *vc, "-c:a", "aac", "-b:a", "192k", "-t", f"{dur:.3f}",
                        "-movflags", "+faststart", str(tmp)], capture_output=True, text=True)
    mixwav.unlink(missing_ok=True)
    if r.returncode:
        tmp.unlink(missing_ok=True)
        raise HTTPException(500, "mp4 mux failed: " + r.stderr[-300:])
    os.replace(tmp, dst)
    return FileResponse(dst, media_type="video/mp4", filename=dst.name, headers={"X-Export-Note": note} if note else None)


@app.post("/api/projects/{pid}/bed")
async def bed_upload(pid: str, file: UploadFile):
    get_project(pid)
    tok = uuid.uuid4().hex[:8]
    raw = BEDS / f"{safe_id(pid)}-{tok}.raw"
    await save_upload(file, raw, 100 * 1024 * 1024, AUDIO_EXT)
    dst = BEDS / f"{safe_id(pid)}-{tok}.wav"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-ac", "1", "-ar", str(SR), "-t", "1800", str(dst)],
                       capture_output=True, text=True)
    raw.unlink(missing_ok=True)
    if r.returncode or not dst.exists():
        raise HTTPException(400, "could not decode audio: " + r.stderr[-200:])
    with _lock:
        pr = get_project(pid)
        old = pr.get("bed")
        pr["bed"] = {"file": dst.name, "name": Path(file.filename).name[:120], "duration": wav_dur(dst), "lufs": loudness(dst)["lufs"]}
        put_project(pr)
    if old:
        (BEDS / old["file"]).unlink(missing_ok=True)
    return pr["bed"]


@app.delete("/api/projects/{pid}/bed")
def bed_delete(pid: str):
    with _lock:
        pr = get_project(pid)
        b = pr.pop("bed", None)
        put_project(pr)
    if b:
        (BEDS / b["file"]).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/prefs")
def prefs_get():
    return {"theme": kv_get("ui_theme", "dark")}


@app.put("/api/prefs")
def prefs_put(body: dict = Body(...)):
    if body.get("theme") in ("dark", "light", "kawaii"):
        kv_set("ui_theme", body["theme"])
    return prefs_get()


@app.get("/api/projects/{pid}/export.{fmt}")
def export_captions(pid: str, fmt: str, gap_ms: int | None = None):
    """export.srt / export.vtt (cue times from the joined file's timeline), export.json (timeline)."""
    if fmt not in ("srt", "vtt", "json"):
        raise HTTPException(404, "unknown export")
    pr = get_project(pid)
    out, tl = join_project(pr, gap_ms, bed=False)
    if fmt == "json":
        return tl
    return Response(captions_text(tl, fmt), media_type="text/vtt" if fmt == "vtt" else "application/x-subrip",
                    headers={"Content-Disposition": f'attachment; filename="{pid}.{fmt}"'})


# ================================================================ phase 3
# ---------------------------------------------------------------- language (English / Chinese / auto)
LANGS = ("en", "zh")
QWEN_LANG = {"en": "English", "zh": "Chinese"}
CJK_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]")

KANA_RE = re.compile(r"[\u3041-\u309f\u30a1-\u30fa\u30fc-\u30ff\u31f0-\u31ff\uff66-\uff9f]")
JA_NOTE = "Japanese text: not supported by QC; spoken with the engine's Chinese setting"


def detect_lang(text):
    """'zh' when CJK characters make up at least 30 % of the letters (mixed Chinese lines with English words count
    as Chinese, which Qwen3/OmniVoice read fine), else 'en'. Kana = Japanese, which Hush does not support: it gets
    the Chinese engine setting (never English) and markup_one shows JA_NOTE."""
    t = parse_markup(text or "")["plain"] if "[" in (text or "") else (text or "")
    if KANA_RE.search(t):
        return "zh"
    cjk = len(CJK_RE.findall(t))
    latin = len(re.findall(r"[A-Za-z]", t))
    return "zh" if cjk and cjk >= 0.3 * (cjk + latin / 4) else "en"


def clean_lang(v, allow_auto=True):
    return v if v in LANGS or (allow_auto and v == "auto") else None


def clip_lang(c, pr=None):
    """Effective language of a clip: its own override, else the project default; 'auto' (or nothing) detects CJK."""
    lang = clean_lang((c or {}).get("lang")) or clean_lang((pr or {}).get("lang")) or "auto"
    return detect_lang((c or {}).get("text")) if lang == "auto" else lang


def units(s, lang="en"):
    """Comparison units: words for English, characters for Chinese (Latin words inside a Chinese line stay words)."""
    if lang != "zh":
        return norm_words(s)
    s = (s or "").lower().replace("’", "'")
    return [x for x in re.findall(r"[㐀-䶿一-鿿豈-﫿]|[a-z0-9']+", s)
            if not SOUND_WORDS.match(x)]


# ---------------------------------------------------------------- audio measurements (pitch, pauses, rate)
def frames_db(a, sr=SR, hop_s=0.02):
    hop = max(1, int(sr * hop_s))
    f = a[: len(a) // hop * hop].reshape(-1, hop).astype(np.float64)
    return 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-9)


def pause_runs(a, sr=SR, min_s=0.25, hop_s=0.02):
    """Silences inside the speech (not the lead-in / tail): [(start_s, end_s)], energy below max-35 dB (or -55 dBFS)."""
    db = frames_db(a, sr, hop_s)
    if not len(db):
        return []
    voiced = db > max(db.max() - 35, -55)
    idx = np.flatnonzero(voiced)
    out, run = [], 0
    if not len(idx):
        return []
    for k in range(idx[0], idx[-1] + 2):
        if k <= idx[-1] and not voiced[k]:
            run += 1
            continue
        if run * hop_s >= min_s:
            out.append((round((k - run) * hop_s, 3), round(k * hop_s, 3)))
        run = 0
    return out


def speech_span(a, sr=SR, hop_s=0.02):
    db = frames_db(a, sr, hop_s)
    idx = np.flatnonzero(db > max(db.max() - 35, -55)) if len(db) else []
    return (idx[0] * hop_s, (idx[-1] + 1) * hop_s) if len(idx) else (0.0, 0.0)


def f0_track(a, sr=SR):
    """(times, f0 Hz) of voiced frames, 20 ms hop (pyin at 16 kHz, coarse thresholds: ~0.1 s per 20 s of audio)."""
    import librosa
    y = librosa.resample(np.asarray(a, np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else a
    if len(y) < 2048:
        return np.zeros(0), np.zeros(0)
    f0, vf, _ = librosa.pyin(y, fmin=65, fmax=500, sr=16000, frame_length=1024, hop_length=320, n_thresholds=20)
    t = np.arange(len(f0)) * 0.02
    ok = vf & np.isfinite(f0)
    t, f0 = t[ok], f0[ok]
    if len(f0):  # drop octave jumps (more than 10 semitones from the median)
        k = np.abs(12 * np.log2(f0 / np.median(f0))) <= 10
        t, f0 = t[k], f0[k]
    return t, f0


def opening_slope(t, f, start=None, span=2.0):
    """Pitch slope over the first `span` s of voiced speech, in semitones per second (least squares)."""
    if len(t) < 5:
        return None
    t0 = t[0] if start is None else start
    m = (t >= t0) & (t < t0 + span)
    if m.sum() < 5:
        return None
    st = 12 * np.log2(f[m] / np.median(f[m]))
    return round(float(np.polyfit(t[m], st, 1)[0]), 2)


SLOPE_FALL = -2.0  # st/s over the opening 2 s: at or below = a falling opening (reads as a command)


def rate_of(text, speech_s, lang):
    n = len(units(text, lang))
    if not n or speech_s <= 0.2:
        return None, ("chars/s" if lang == "zh" else "wpm")
    return (round(float(n / speech_s), 2), "chars/s") if lang == "zh" else (round(float(n / speech_s * 60), 1), "wpm")


def read_metrics(m, lang="en"):
    """One plain line from the numbers."""
    hz, rng, r, sl = m.get("median_hz"), m.get("range_st"), m.get("rate"), m.get("slope_st_s")
    bits = []
    if hz:
        bits.append("low" if hz < 165 else "slightly low" if hz < 190 else "medium" if hz < 225 else
                    "slightly high" if hz < 260 else "high")
    if rng is not None:
        bits.append("steady, narrow range" if rng < 6 else "lively, wide range" if rng > 10 else "moderate range")
    if r:
        slow, fast = (3.5, 4.8) if lang == "zh" else (130, 165)
        bits.append("slow" if r < slow else "quick" if r > fast else "moderate pace")
    line = ", ".join(bits).capitalize() if bits else "Not enough voiced speech to read"
    if sl is not None:
        line += ("; the opening falls, so it reads as a command" if sl <= SLOPE_FALL else
                 "; the opening rises, so it reads as a question or an invitation" if sl >= -SLOPE_FALL else "; level opening")
    return line + "."


_METRICS = {}


def voice_metrics(path, text=None, lang=None):
    """Median pitch, pitch range (p10-p90), speaking rate, first-two-seconds pitch slope + a plain reading."""
    p = Path(path)
    key = (str(p), p.stat().st_mtime_ns, text, lang)
    if key in _METRICS:
        return _METRICS[key]
    a = load_mono(p)
    lang = lang or detect_lang(text)
    t, f = f0_track(a)
    s0, s1 = speech_span(a)
    pauses = pause_runs(a)
    speech = max(0.0, s1 - s0 - sum(e - s for s, e in pauses))
    rate, unit = rate_of(text, s1 - s0, lang) if text else (None, None)  # speaking rate: pauses included
    m = {"duration": round(len(a) / SR, 2), "speech_s": round(float(speech), 2), "span_s": round(float(s1 - s0), 2),
         "pauses": len(pauses),
         "median_hz": round(float(np.median(f)), 1) if len(f) else None,
         "p10_hz": round(float(np.percentile(f, 10)), 1) if len(f) else None,
         "p90_hz": round(float(np.percentile(f, 90)), 1) if len(f) else None,
         "rate": rate, "rate_unit": unit, "slope_st_s": opening_slope(t, f)}
    m["range_st"] = round(float(12 * np.log2(m["p90_hz"] / m["p10_hz"])), 1) if len(f) else None
    m["reading"] = read_metrics(m, lang)
    _METRICS[key] = m
    return m


# ---------------------------------------------------------------- persona designer (Qwen3 /design instruct)
PERSONA = {  # archetype: defaults used when the matching chip group is left empty
    "mature": {"label": "Mature", "zh": "成熟", "noun": "A mature woman", "role": "a CEO in full control",
               "blend": "with the authority of a CEO", "blend_zh": "女总裁的沉稳笃定", "age": "forties", "pitch": "low",
               "pace": "slow", "texture": ["husky", "velvety"], "attitude": ["commanding", "seductive"],
               "tpl": "这是一位四十多岁的成熟女性，一位掌控全局的女总裁，音调很低，女低音，胸腔共鸣明显，嗓音低沉醇厚略带沙哑，语速缓慢从容，"
                      "音量平稳，吐字干脆，每句话句尾语调下沉，短句之间有停顿，沉稳、笃定、不容置疑，又带着魅惑。"},
    "noble": {"label": "Noble lady", "zh": "贵妇", "noun": "An elegant, wealthy woman", "role": "a society hostess",
              "blend": "with the polish of a society hostess", "blend_zh": "贵妇的优雅从容", "age": "forties",
              "pitch": "slightly low", "pace": "slow", "texture": ["velvety"], "attitude": ["playful", "calm"],
              "tpl": "这是一位四十多岁的优雅贵妇，上流社会的女主人，音调中低，嗓音柔滑圆润，吐字精致讲究，语速缓慢慵懒，尾音微微拖长，停顿从容，"
                     "语气矜持含笑，带着从容的优越感和一丝玩味。"},
    "onee": {"label": "Onee-san", "zh": "御姐", "noun": "A cool, dominant woman", "role": "the confident older-sister type",
             "blend": "with a cool onee-san edge", "blend_zh": "御姐的冷艳强势", "age": "thirties", "pitch": "low",
             "pace": "slightly slow", "texture": ["crisp"], "attitude": ["cold", "playful"],
             "tpl": "这是一位三十岁左右的御姐，音调低，女低音，声音低沉磁性，冷艳强势，气声很少，语速适中偏慢，吐字清晰干脆，语调平而冷，句尾下沉，"
                    "停顿果断，带一点戏谑的掌控感。"},
}
P_AGE = {"twenties": ("in her twenties", "二十多岁"), "thirties": ("in her thirties", "三十岁左右"),
         "forties": ("in her forties", "四十多岁"), "fifties": ("in her fifties", "五十多岁"),
         "sixties": ("in her sixties", "六十多岁")}  # adults only: no child or teen bands
P_PITCH = {"low": ("Very low pitch: a contralto with a low chest voice and strong chest resonance", "音调很低，女低音，胸腔共鸣明显"),
           "slightly low": ("Slightly low pitch, a low, warm mezzo", "音调中低"),
           "medium": ("Medium pitch", "音调适中"),
           "slightly high": ("Slightly high pitch, light and lifted", "音调略高"),
           "high": ("High pitch, a bright head voice", "音调高，声音明亮")}
P_PACE = {"slow": ("slowly and deliberately", "语速缓慢从容"), "slightly slow": ("a little slowly", "语速适中偏慢"),
          "medium": ("at a natural, even pace", "语速适中"), "brisk": ("briskly", "语速轻快")}
P_TEXTURE = {"husky": ("slightly husky", "嗓音略带沙哑"), "breathy": ("breathy", "气声明显"),
             "velvety": ("velvety", "嗓音柔滑圆润"), "crisp": ("crisp", "吐字清晰干脆"),
             "bright": ("bright", "声音明亮"), "warm": ("warm", "嗓音温暖")}
P_ATTITUDE = {"commanding": ("commanding and certain, not to be argued with", "沉稳笃定，不容置疑"),
              "seductive": ("seductive", "带着魅惑"), "playful": ("playful, with an amused smile", "语气俏皮含笑"),
              "calm": ("calm and composed", "沉着平静"), "cold": ("cool and distant", "冷淡疏离"),
              "tender": ("tender and warm", "温柔体贴")}
P_ACCENT = {"american": ("American accent", "美式口音"), "british": ("British accent", "英式口音"),
            "australian": ("Australian accent", "澳式口音")}
AUTHORITY_EN = ("at a steady volume, every sentence ending low with a falling pitch, with short, decisive pauses "
                "between short sentences")
AUTHORITY_ZH = "音量平稳，句尾语调下沉，短句之间有停顿"


def clean_persona(sel):
    """Keep only known chip values; adults only."""
    sel = sel if isinstance(sel, dict) else {}
    lst = lambda k, d: [x for x in dict.fromkeys(sel.get(k) or []) if x in d] if isinstance(sel.get(k), list) else []
    one = lambda k, d: sel.get(k) if sel.get(k) in d else None
    return {"archetypes": [a for a in PERSONA if a in (sel.get("archetypes") or [])], "age": one("age", P_AGE),
            "pitch": one("pitch", P_PITCH), "pace": one("pace", P_PACE), "texture": lst("texture", P_TEXTURE),
            "attitude": lst("attitude", P_ATTITUDE), "accent": one("accent", P_ACCENT)}


def _and(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def compose_instruct(sel, lang="en"):
    """Persona chips -> Qwen3 VoiceDesign description + one-line conflict warnings. Explicit chips replace the
    archetype's default for that group. Lowness is spelled out in several words; authority goes into prosody words
    (slow, steady volume, falling endings, short pauses), not only adjectives."""
    s = clean_persona(sel)
    A = [PERSONA[a] for a in s["archetypes"]]
    first = A[0] if A else {}
    age = s["age"] or first.get("age")
    pitch = s["pitch"] or first.get("pitch")
    pace = s["pace"] or first.get("pace")
    texture = s["texture"] or list(dict.fromkeys(x for p in A for x in p["texture"]))
    attitude = s["attitude"] or list(dict.fromkeys(x for p in A for x in p["attitude"]))
    authority = bool({"commanding", "cold"} & set(attitude))
    warn = []
    if "breathy" in texture and "commanding" in attitude:
        warn.append("Breathy and commanding pull against each other: breath softens authority, so expect a more "
                    "intimate, less firm command. Drop breathy for a firmer voice.")
    if pitch in ("slightly high", "high") and (authority or any(p["pitch"] == "low" for p in A)):
        warn.append(f"A {pitch} pitch works against the low, grounded authority of "
                    f"{_and([p['label'] for p in A]) if A else 'a commanding voice'}: expect a lighter, younger read.")
    if pace == "brisk" and authority:
        warn.append("A brisk pace undercuts authority, which reads from slow speech and pauses.")
    if {"cold", "tender"} <= set(attitude):
        warn.append("Cold and tender cancel out: the model tends to pick one, so keep one of them.")
    if "breathy" in s["texture"] and "onee" in s["archetypes"]:
        warn.append("Breathy contradicts the Onee-san template, which asks for very little breath: expect a softer, "
                    "less cool read.")
    if "bright" in texture and pitch == "low":
        warn.append("Bright and very low compete: brightness lifts the voice. Warm or velvety suits a low voice better.")
    explicit = any(s[k] for k in ("age", "pitch", "pace", "texture", "attitude", "accent"))
    if lang == "zh":
        if A:
            txt = A[0]["tpl"].rstrip("。")
            txt += "".join(f"，兼具{p['blend_zh']}" for p in A[1:])
            extra = ([P_AGE[s["age"]][1] + "的年纪"] if s["age"] and s["age"] != first["age"] else []) + \
                ([P_PITCH[s["pitch"]][1]] if s["pitch"] else []) + [P_TEXTURE[x][1] for x in s["texture"]] + \
                ([P_PACE[s["pace"]][1]] if s["pace"] else []) + [P_ATTITUDE[x][1] for x in s["attitude"]] + \
                ([P_ACCENT[s["accent"]][1]] if s["accent"] else [])
            plain = lambda x: re.sub(r"[，、。\s]", "", x)
            extra = [x for x in extra if plain(x) not in plain(txt)]  # a chip the template already says is not repeated
            txt = txt + ("，" + "，".join(extra) if extra and explicit else "") + "。"
        else:
            parts = [f"这是一位{P_AGE[age][1] if age else '成年'}的女性"] + ([P_PITCH[pitch][1]] if pitch else []) + \
                [P_TEXTURE[x][1] for x in texture] + ([P_PACE[pace][1]] if pace else []) + \
                ([AUTHORITY_ZH] if authority else []) + [P_ATTITUDE[x][1] for x in attitude] + \
                ([P_ACCENT[s["accent"]][1]] if s["accent"] else [])
            txt = "，".join(parts) + "。"
    else:
        who = (first.get("noun") or ("A woman" if age else "An adult woman")) + (f" {P_AGE[age][0]}" if age else "")
        who += (f", {first['role']}" if A else "") + "".join(f", {p['blend']}" for p in A[1:]) + "."
        out = [who]
        if pitch:
            out.append(P_PITCH[pitch][0] + ".")
        if texture:
            out.append(f"Her voice is {_and([P_TEXTURE[x][0] for x in texture])}.")
        sp = [P_PACE[pace][0]] if pace else []
        if authority:
            sp.append(AUTHORITY_EN)
        elif any(p is PERSONA["noble"] for p in A):
            sp.append("lingering on the ends of phrases, with unhurried pauses")
        if sp:
            out.append(f"She speaks {', '.join(sp)}.")
        out += [P_ATTITUDE[x][0].capitalize() + "." for x in attitude]
        if s["accent"]:
            out.append(P_ACCENT[s["accent"]][0] + ".")
        txt = " ".join(out)
    return {"text": txt, "warnings": warn, "lang": "zh" if lang == "zh" else "en", "authority": authority,
            "effective": {"age": age, "pitch": pitch, "pace": pace, "texture": texture, "attitude": attitude},
            "selection": s}


STARTER = {
    ("command", "en"): "Come in. Close the door. Sit down. I read your plan. Twice. It is good. It is not ready. So we fix it. Tonight.",
    ("command", "zh"): "进来。把门关上。坐。你的方案我看了。两遍。不错。但还不够。今晚改完。",
    ("languid", "en"): "Oh, darling, there you are... do sit down. I read your little proposal over breakfast, and while it is "
                       "perfectly charming, it simply isn't ready yet, is it?",
    ("languid", "zh"): "哎呀，你来了……坐吧，亲爱的。你的小方案我早餐时翻了翻，挺可爱的，只是呢，还差那么一点点，对吧？",
    ("tease", "en"): "Look at you, all nervous. Relax. I don't bite... much. Now tell me what you really want.",
    ("tease", "zh"): "看你紧张的。放松点，我又不会吃了你。说吧，你到底想要什么？",
    ("plain", "zh"): "好吧……事情是这样的。我本来以为自己再也不会回去了。可那天早上，阳光很柔和，空气里有雨的味道……说实话，我笑了。",
}


def starter_script(sel, lang="en"):
    """Persona-matched audition script: short imperatives with full stops for commanding personas, long languid
    sentences for the noble lady, a tease for playful ones."""
    c = compose_instruct(sel, "en")
    s = c["selection"]
    kind = "command" if c["authority"] else "languid" if "noble" in s["archetypes"] or "seductive" in c["effective"]["attitude"] \
        else "tease" if "playful" in c["effective"]["attitude"] else "plain"
    lang = "zh" if lang == "zh" else "en"
    return {"kind": kind, "text": STARTER.get((kind, lang)) or REF_SENTENCE, "lang": lang}


# ---------------------------------------------------------------- reference trimming (design takes over 20 s)
REF_MAX_S = 20.0


REF_KEEP_S = 8.0  # a trimmed reference of a read longer than 20 s keeps at least this much


def pick_trim_point(a, sr=SR, max_s=REF_MAX_S, min_s=3.0):
    """Cut time (s) for a reference longer than max_s: the middle of the latest pause (>= 0.15 s) that ends before
    max_s and starts after min_s; else the latest of the quietest 20 ms frames (within 1 dB of the minimum) between
    min_s and max_s. A read longer than 20 s is never cut below REF_KEEP_S."""
    if len(a) / sr > REF_MAX_S:
        min_s = max(min_s, REF_KEEP_S)
    ps = [(s, e) for s, e in pause_runs(a, sr, 0.15) if s >= min_s and e <= max_s]
    if ps:
        s, e = ps[-1]
        return round((s + e) / 2, 3)
    db = frames_db(a[: int(max_s * sr)], sr)
    lo = int(min_s / 0.02)
    return round((lo + int(np.flatnonzero(db[lo:] <= db[lo:].min() + 1.0)[-1])) * 0.02, 3) if len(db) > lo else max_s


def script_prefix(script, heard, lang="en"):
    """ref_text for a trimmed reference: the script's own words (with its punctuation) up to as many units as Whisper
    heard in the trimmed audio, if that prefix matches what was heard; else the transcript itself."""
    if lang == "zh":
        n, out, k = len(units(heard, "zh")), [], 0
        for ch in script or "":
            if k >= n and units(ch, "zh"):
                break
            out.append(ch)
            k += len(units(ch, "zh"))
        pre = "".join(out).strip()
    else:
        toks, n, out = (script or "").split(), len(norm_words(heard)), []
        for t in toks:
            if len(norm_words(" ".join(out))) >= n:
                break
            out.append(t)
        pre = " ".join(out)
    return pre if pre and wer_l(pre, heard, (), lang) <= 0.15 else (heard or "").strip()


def wer_l(ref, hyp, lex=(), lang="en"):
    """WER on words (English) or characters (Chinese: CER)."""
    if lang != "zh":
        return wer(ref, hyp, lex)
    r, h = units(ref, "zh"), units(hyp, "zh")
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return round(prev[-1] / max(1, len(r)), 3)


def trim_reference(src, script, lang="en", job=None):
    """Reference over 20 s -> cut at a pause below 20 s, ref_text = matching words (Whisper on the trimmed part)."""
    a = load_mono(src)
    cut = pick_trim_point(a)
    out = TMP / f"trim_{uuid.uuid4().hex[:10]}.wav"
    write_wav(out, fade(a[: int(cut * SR)]))
    set_phase(job, "transcribing the trimmed reference…")
    try:
        heard = transcribe(out, language=lang)
    except Exception:
        heard = None
    return out, (script_prefix(script, heard, lang) if heard else None), {"cut_s": cut, "full_s": round(len(a) / SR, 2)}


def set_persona_preview(vid, src, text):
    """Copy an audio file in as the voice's locked persona preview (24 kHz mono) + its script."""
    d = voice_dir(vid)
    tmp = d / "preview.new.wav"
    write_wav(tmp, load_mono(src))
    with _lock:
        v = get_voice(vid)
        os.replace(tmp, d / "preview.wav")
        v.update(preview_locked=True, preview_text=(text or "").strip()[:PREVIEW_TEXT_MAX] or v.get("preview_text"))
        write_json(d / "voice.json", v)
    return voice_public(v)


@app.get("/api/designer/options")
def designer_options():
    return {"archetypes": [{"id": k, "label": p["label"], "zh": p["zh"]} for k, p in PERSONA.items()],
            "age": list(P_AGE), "pitch": list(P_PITCH), "pace": list(P_PACE), "texture": list(P_TEXTURE),
            "attitude": list(P_ATTITUDE), "accent": list(P_ACCENT), "ref_max_s": REF_MAX_S,
            "templates": {k: p["tpl"] for k, p in PERSONA.items()}}


@app.post("/api/designer/compose")
def designer_compose(body: dict = Body(...)):
    lang = "zh" if body.get("lang") == "zh" else "en"
    return {**compose_instruct(body.get("selection"), lang),
            "starter": starter_script(body.get("selection"), "zh" if body.get("script_lang") == "zh" else "en")}


@app.post("/api/designer/audition")
def designer_audition(body: dict = Body(...)):
    """N candidates (different seeds) through the queue, each measured (pitch, range, rate, opening slope)."""
    instruct = (body.get("instruct") or "").strip()[:1200]
    text = (body.get("text") or "").strip()[:800]
    if not instruct or not text:
        raise HTTPException(400, "need a description and an audition script")
    try:
        n = max(1, min(6, int(body.get("n") or 3)))
    except (TypeError, ValueError):
        raise HTTPException(400, "n must be a whole number (1 to 6)")
    seed = body.get("seed")
    seed = int(seed) if str(seed or "").strip().lstrip("-").isdigit() else None
    return submit("design", {"instruct": instruct, "text": text, "n": n, "seed": seed, "engine": "qwen3",
                             "measure": True, "language": detect_lang(text)},
                  label=f"Audition: {instruct[:60]}", engine="qwen3")


CAND_RE = re.compile(r"[a-f0-9]{12}_\d(?:_p\d{1,2})?")


@app.post("/api/designer/pitch")
def designer_pitch(body: dict = Body(...)):
    """Lower a candidate by 0.5 to 2 semitones (resample-based: formants move too, so past 2 it sounds artificial)."""
    tok = str(body.get("token") or "")
    if not CAND_RE.fullmatch(tok) or not (TMP / f"{tok}.wav").exists():
        raise HTTPException(404, "candidate not found (expired?)")
    try:
        st = round(max(0.5, min(2.0, float(body.get("semitones") or 1.0))) * 2) / 2
    except (TypeError, ValueError):
        raise HTTPException(400, "semitones must be a number")
    base = tok.split("_p")[0]
    out_tok = f"{base}_p{int(st * 10)}"
    out = TMP / f"{out_tok}.wav"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(TMP / f"{base}.wav"), "-af",
                        ",".join(finish_chain({"pitch": -st})), "-ar", str(SR), "-ac", "1", str(out)],
                       capture_output=True, text=True)
    if r.returncode:
        raise HTTPException(500, "ffmpeg: " + r.stderr[-200:])
    text = str(body.get("text") or "")[:800]
    return {"token": out_tok, "url": url_for(out), "duration": wav_dur(out), "semitones": -st,
            "metrics": voice_metrics(out, text or None, detect_lang(text))}


@app.get("/api/voices/{vid}/metrics")
def voice_metrics_ep(vid: str):
    """Numbers of a library voice to compare candidates against (its persona preview if locked, else the reference)."""
    v = get_voice(vid)
    d = voice_dir(vid)
    use_prev = v.get("preview_locked") and (d / "preview.wav").exists()
    path, text = (d / "preview.wav", v.get("preview_text") or v.get("ref_text")) if use_prev else (d / "ref.wav", v.get("ref_text"))
    if not path.exists():
        raise HTTPException(404, "voice has no audio yet")
    return {"voice_id": vid, "name": v.get("name"), "source": "preview" if use_prev else "reference",
            **voice_metrics(path, text, detect_lang(text))}


@app.post("/api/voices/{vid}/preview_from")
def preview_from(vid: str, body: dict = Body(...)):
    """'Use this take as the preview': a Studio take {take: {project, clip, take_id}} or a designer candidate
    {candidate: token} becomes the voice's locked persona preview, with its script."""
    get_voice(vid)
    src, text = body.get("source") or {}, body.get("text")
    if src.get("candidate"):
        if not CAND_RE.fullmatch(str(src["candidate"])) or not (TMP / f"{src['candidate']}.wav").exists():
            raise HTTPException(404, "candidate not found (expired?)")
        path = TMP / f"{src['candidate']}.wav"
    elif src.get("take"):
        t0 = src["take"]
        pr = get_project(str(t0.get("project") or ""))
        c = next((c for c in pr["clips"] if c["id"] == t0.get("clip")), None)
        t = c and next((t for t in c.get("takes", []) if t["id"] == t0.get("take_id")), None)
        if not t:
            raise HTTPException(404, "take not found")
        path, text = take_path(pr["id"], t), text or parse_markup(t.get("text") or c.get("text"))["plain"]
    else:
        raise HTTPException(400, "need a take or a candidate")
    if not path.exists():
        raise HTTPException(404, "audio not found")
    return set_persona_preview(vid, path, text)


# ---------------------------------------------------------------- "Act this line" (DramaBox stage directions, Gemma)
ACT_SYSTEM = """You direct a voice actress for DramaBox, a text-to-speech model that acts out a scene prompt:
<speaker description>, "<dialogue>" <stage direction> "<more dialogue>"
Give {n} clearly different readings of the line. Return ONE JSON object: {{"takes": [{{"label": "<2 to 4 words>", "prompt": "<full scene prompt>"}}]}}
Rules for every prompt:
- Begin with exactly this speaker description: {start}
- Stage directions go OUTSIDE the quotes, third person, short: A long pause. / She says it quietly, almost teasing. / Her voice drops. / She lets the silence hang.
- Inside the quotes copy the line's words EXACTLY and in order; you may split the line into 1 to 3 quoted parts. The only extra thing allowed inside quotes is a sound such as "Mm" or "Hmm".
- Never put words like sigh, gasp, laugh, breath or pause inside quotes; describe them outside.
- Fit the delivery to the character."""
ACT_FALLBACK = [("Long pause", "A long pause.", None), ("Quiet tease", None, "She says it quietly, almost teasing."),
                ("Slow and low", "She lets it land.", "Her voice drops, slow and certain.")]
BANNED_IN_QUOTES = re.compile(r"\b(?:sighs?|sighing|gasps?|gasping|laughs?|laughing|coughs?|breath(?:es|ing)?|pauses?|whispers?)\b", re.I)


def act_messages(text, voice, emotion="warm", note="", n=3, scene=""):
    start = dramabox_prompt(voice, emotion, "", scene).rsplit(",", 1)[0]
    user = f"Line: {text}\nEmotion: {emotion}." + (f"\nDirector's note: {note}" if note else "")
    return start, with_character([{"role": "system", "content": ACT_SYSTEM.format(n=n, start=start)},
                                  {"role": "user", "content": user}], voice)


def act_check(prompt, start, text):
    """Normalized prompt that starts with the speaker description, keeps the line's words exactly inside quotes and
    has no action words inside quotes; None when it fails."""
    p = " ".join(str(prompt or "").replace("“", '"').replace("”", '"').split())
    if '"' not in p:
        return None
    prefix, rest = p[:p.index('"')], p[p.index('"'):]
    extra = prefix.replace(start, "").strip(" ,.")  # a direction the model put before the first quote stays
    p = f"{start}. {extra[0].upper() + extra[1:]}. {rest}" if extra else f"{start}, {rest}"
    q = quoted(p)
    if not q or p.count('"') % 2 or norm_words(" ".join(q)) != norm_words(text):
        return None
    if any(BANNED_IN_QUOTES.search(x) and not BANNED_IN_QUOTES.search(text) for x in q):
        return None
    return p


def act_fallback(start, text, female=True):
    parts = split_dialogue(text.replace('"', "'"), 3)
    out = []
    for label, between, lead in ACT_FALLBACK:
        d = lambda s: s if female else s.replace("She ", "He ").replace("Her ", "His ")
        p = f"{start}. {d(lead)} " if lead else f"{start}, "
        p += f' {d(between)} '.join(f'"{x}"' for x in parts) if between and len(parts) > 1 else \
            f'"{" ".join(parts)}"' + (f" {d(between)}" if between and len(parts) == 1 else "")
        out.append({"label": label, "prompt": " ".join(p.split()), "fallback": True})
    return out


def act_line(text, voice, emotion="warm", note="", n=3, scene="", use_gemma=True):
    start, msgs = act_messages(text, voice, emotion, note, n, scene)
    takes, src, raw = [], "rule-based", ""
    if use_gemma:
        try:
            raw, src = director_chat(msgs, json_mode=True, temperature=0.8, max_new_tokens=700)
            for x in (parse_json(raw).get("takes") or [])[:n]:
                p = act_check(x.get("prompt") if isinstance(x, dict) else x, start, text)
                if p and p not in [t["prompt"] for t in takes]:
                    takes.append({"label": str(x.get("label") or "Take")[:40], "prompt": p, "fallback": False})
        except Exception as e:
            raw = f"(director unavailable: {e})"
    female = (voice or {}).get("gender", "female") != "male"
    for f in act_fallback(start, text, female):
        if len(takes) >= max(2, n):
            break
        if f["prompt"] not in [t["prompt"] for t in takes]:
            takes.append(f)
    return {"takes": takes[:n], "source": src, "start": start, **({"director_raw": raw[:1200]} if raw and not any(not t["fallback"] for t in takes) else {})}


@app.post("/api/act")
def act_ep(body: dict = Body(...)):
    """2 or 3 alternative directed DramaBox prompts for a line. Without Gemma loaded (and no allow_load) the
    rule-based readings come back with gemma: false, so the page can offer to load it."""
    text = str(body.get("text") or "").strip()[:1000]
    if not text:
        raise HTTPException(400, "text is empty")
    text = parse_markup(text)["plain"]
    vid = body.get("voice_id")
    v = get_voice(vid) if vid else None
    loaded = "gemma" in DBOX.health().get("loaded", []) or "full" in DBOX.health().get("loaded", [])
    n = max(2, min(3, int(body.get("n") or 3)))
    has_char = v and any(v.get(k) for k in ("persona", "backstory", "persona_attrs"))
    r = act_line(text, v, body.get("emotion") or ("in character" if has_char else "warm"), str(body.get("note") or "")[:300], n, body.get("scene") or "",
                 use_gemma=loaded or bool(body.get("allow_load")))
    return {**r, "gemma": loaded or bool(body.get("allow_load"))}


# ---------------------------------------------------------------- backstory from persona chips (Gemma)
def backstory_messages(sel, name="", persona=""):
    c = compose_instruct(sel or {}, "en")
    return [{"role": "system", "content": "You write short character backstories for voice personas in a narration "
             "studio. All characters are adults. Return ONE JSON object: {\"persona\": \"<one-line role, at most 12 "
             "words>\", \"backstory\": \"<one paragraph, 70 to 120 words: age, job, where she is from, temperament, "
             "how she talks, one or two quirks>\"}. Plain prose, no lists."},
            {"role": "user", "content": f"Name: {name or 'unnamed'}\n" + (f"Role: {persona}\n" if persona else "") +
             f"Voice and manner: {c['text']}"}]


@app.post("/api/director/backstory")
def backstory_ep(body: dict = Body(...)):
    if not ({"gemma", "full"} & set(DBOX.health().get("loaded", []))) and not body.get("allow_load"):
        raise HTTPException(409, "Gemma is not loaded. Loading it takes about a minute and ~24 GB")
    raw, src = _director(director_chat, backstory_messages(body.get("selection"), str(body.get("name") or "")[:60],
                                                           str(body.get("persona") or "")[:120]), True, 400, 0.8)
    p = parse_json(raw)
    return {"persona": " ".join(str(p.get("persona") or "").split())[:120],
            "backstory": str(p.get("backstory") or "").strip()[:2000], "source": src}


# ---------------------------------------------------------------- Mirror my delivery (measure a rough read; no cloning)
def delivery_measure(a, text, lang="en", words=None, sr=SR, min_pause=0.2):
    """Pace, pauses (position after which word + length), pitch contour summary and loudness contour of a read.
    words: Whisper [[word, start, end]] to place pauses; without them pauses are placed proportionally by speech
    time. The recording is only measured, never used as a voice."""
    a = np.asarray(a, np.float32)
    toks = units(text, lang) if lang == "zh" else (text or "").split()
    n = len(toks)
    s0, s1 = speech_span(a, sr)
    ps = [(s, e) for s, e in pause_runs(a, sr, min_pause) if s0 < s and e < s1]
    speech = max(1e-6, (s1 - s0) - sum(e - s for s, e in ps))
    out_p = []
    for s, e in ps:
        if words:
            k = sum(1 for w in words if w[2] <= s + 0.05)
            k = round(k * n / max(1, len(words)))  # Whisper tokens -> script words
        else:
            k = round(((s - s0) - sum(e2 - s2 for s2, e2 in ps if e2 <= s)) / speech * n)
        out_p.append({"at_s": round(s, 2), "len_s": round(e - s, 2), "after": max(1, min(n - 1, k)) if n > 1 else 0})
    # segments between pauses: local rate (units per second of speech) relative to the read's mean
    bounds = [s0] + [x for s, e in ps for x in (s, e)] + [s1]
    idx = [0] + [p["after"] for p in out_p] + [n]
    segs = []
    for i in range(0, len(bounds), 2):
        k0, k1 = idx[i // 2], idx[i // 2 + 1]
        d = bounds[i + 1] - bounds[i]
        if k1 > k0 and d > 0.15:
            segs.append({"from": k0, "to": k1, "rate": round(float((k1 - k0) / d), 2)})
    mean = n / speech if n else 0
    for sg in segs:
        sg["rel"] = round(float(sg["rate"] / mean), 2) if mean else None
    t, f = f0_track(a, sr)
    q = []
    if len(f):
        med = float(np.median(f))
        for k in range(4):
            m = (t >= s0 + (s1 - s0) * k / 4) & (t < s0 + (s1 - s0) * (k + 1) / 4)
            q.append(round(float(12 * np.log2(np.median(f[m]) / med)), 1) if m.sum() >= 3 else None)
    db = frames_db(a[int(s0 * sr): int(s1 * sr)], sr)
    db = db[db > db.max() - 35] if len(db) else db  # voiced frames only: pauses do not drag the contour down
    loud = [round(float(np.median(c)), 1) for c in np.array_split(db, 8)] if len(db) >= 8 else []
    end_m = (t >= s1 - 1.0) if len(t) else None
    return {"duration": round(len(a) / sr, 2), "span_s": round(s1 - s0, 2), "speech_s": round(speech, 2), "units": n,
            "unit": "chars" if lang == "zh" else "words",
            "rate": round(float(n / speech), 2) if n else None,  # units per second of speech (pauses excluded)
            "overall_rate": round(float(n / max(1e-6, s1 - s0)), 2) if n else None,
            "pauses": out_p, "segments": segs,
            "pitch": {"median_hz": round(float(np.median(f)), 1) if len(f) else None,
                      "range_st": round(float(12 * np.log2(np.percentile(f, 90) / np.percentile(f, 10))), 1) if len(f) else None,
                      "opening_st_s": opening_slope(t, f), "ending_st_s": opening_slope(t[end_m], f[end_m], span=1.0) if len(t) and end_m.sum() >= 5 else None,
                      "quarters_st": q},
            "loudness_db": [round(x - max(loud), 1) for x in loud] if loud else []}


def markup_atoms(text, mk=None):
    """Visible characters of a marked-up line with their source spans [(ch, start, end)], None = a word break
    (whitespace, [pause], [slow]/[fast]); [emotion] adds nothing. Every character of a [[TERM|say]] spans the whole
    tag, so a position taken from an atom is never inside a tag."""
    mk = mk or parse_markup(text)
    out, pos = [], 0

    def put(s, at):
        out.extend(None if ch.isspace() else (ch, at + i, at + i + 1) for i, ch in enumerate(s))
    for tk in mk["tokens"]:
        put(text[pos:tk["start"]], pos)
        if tk["kind"] == "say":
            out.extend(None if ch.isspace() else (ch, tk["start"], tk["end"]) for ch in tk["term"])
        elif tk["kind"] in ("pause", "rate"):
            out.append(None)
        pos = tk["end"]
    put(text[pos:], pos)
    return out


def mirror_suggest(text, rec, take=None, lang="en"):
    """Markup from a measured read: [pause Nms] where the read pauses >= 0.3 s (and the take does not already),
    [slow]/[fast] around stretches read >= 15 % slower / faster than the read's own mean. Positions are found on the
    plain line and mapped back to the line as written, so existing markup stays; an existing [pause] at the same spot
    gets the new length; a stretch that touches an existing [slow]/[fast] is left alone. A line that cannot be mapped
    comes back with "blocked" (shown, not applied)."""
    text = text or ""
    mk = parse_markup(text)
    plain = mk["plain"]
    zh = lang == "zh"
    toks = [c for c in plain if not c.isspace()] if zh else plain.split()
    if not toks:
        return {"text": text, "changes": []}
    atoms = markup_atoms(text, mk)
    if zh:
        got, spans = [a[0] for a in atoms if a], [(a[1], a[2]) for a in atoms if a]
    else:
        got, spans, cur = [], [], None
        for a in atoms + [None]:
            if a is None:
                if cur:
                    got.append(cur[0]), spans.append((cur[1], cur[2]))
                cur = None
            else:
                cur = [a[0], a[1], a[2]] if cur is None else [cur[0] + a[0], cur[1], a[2]]
    blocked = None if got == toks else "the line's markup could not be mapped to its words; apply by hand"
    rts = [t for t in mk["tokens"] if t["kind"] == "rate"]
    unit_idx = []  # token index -> unit count before it (zh: punctuation is not a unit)
    k = 0
    for tkn in toks:
        unit_idx.append(k)
        k += len(units(tkn, "zh")) if zh else 1
    def tok_after(u):  # token index after which `u` units have been said
        return max(i for i, x in enumerate(unit_idx) if x < u) if u > 0 else 0
    have = {p["after"] for p in (take or {}).get("pauses", []) if p["len_s"] >= 0.3}
    ins, changes, edits = {}, [], []  # edits: (start, end, rank, new text) on the source line
    for p in rec["pauses"]:
        if p["len_s"] < 0.3 or any(abs(p["after"] - h) <= 1 for h in have):
            continue
        ms = int(round(min(MAX_PAUSE_S, p["len_s"]) * 1000 / 50) * 50)
        ti = tok_after(p["after"])
        if not blocked:
            at, nxt = spans[ti][1], spans[ti + 1][0] if ti + 1 < len(spans) else len(text)
            old = next((t for t in mk["tokens"] if t["kind"] == "pause" and at <= t["start"] and t["end"] <= nxt), None)
            if old:
                if round(old["seconds"] * 1000) == ms:
                    continue
                edits.append((old["start"], old["end"], 1, f"[pause {ms}ms]"))
                changes.append(f"pause after “{toks[ti]}” {round(old['seconds'] * 1000)} → {ms} ms")
                continue
            for t in rts:  # after a [/slow] that closes right here, not inside it
                if t["start"] == at and t["close"]:
                    at = t["end"]
            sp = (lambda c: "" if zh or c.isspace() else " ")
            edits.append((at, at, 1, sp(text[at - 1]) + f"[pause {ms}ms]" + (sp(text[at]) if at < len(text) else "")))
        ins[ti] = f"[pause {ms}ms]"
        changes.append(f"pause {ms} ms after “{toks[ti]}”")
    def take_rel(a_, b_):  # the take's own local pace over the same words (None without a take)
        xs = [s["rel"] for s in (take or {}).get("segments", []) for _ in range(max(0, min(b_, s["to"]) - max(a_, s["from"])))]
        return sum(xs) / len(xs) if xs and all(x is not None for x in xs) else None
    def in_rate(a_, b_):  # an existing [slow]/[fast] is open at, or starts inside, the stretch
        s0, e0 = spans[a_][0], spans[b_][1]
        before = [t for t in rts if t["end"] <= s0]
        return bool(before and not before[-1]["close"]) or any(s0 <= t["start"] < e0 for t in rts)
    wrap = {}
    for sg in rec["segments"]:
        if sg["rel"] is None or sg["to"] - sg["from"] < 2:
            continue
        rel = sg["rel"] / (take_rel(sg["from"], sg["to"]) or 1.0)  # relative to what the take already does there
        tag = "slow" if rel <= 0.85 else "fast" if rel >= 1.15 else None
        if tag and not any(a0 <= sg["from"] <= b0 for a0, (_, b0) in wrap.items()):
            a_, b_ = tok_after(sg["from"] + 1) if sg["from"] else 0, tok_after(sg["to"])
            if not blocked and in_rate(a_, b_):
                continue
            wrap[a_] = (tag, b_)
            edits += [] if blocked else [(spans[a_][0], spans[a_][0], 2, f"[{tag}]"), (spans[b_][1], spans[b_][1], 0, f"[/{tag}]")]
            changes.append(f"[{tag}] “{' '.join(toks[a_:b_ + 1]) if not zh else ''.join(toks[a_:b_ + 1])}”")
    if not blocked:
        res = text
        for s0, e0, _, new in sorted(edits, key=lambda x: (x[0], x[2]), reverse=True):  # same spot: [/x], [pause], [x]
            res = res[:s0] + new + res[e0:]
        return {"text": res, "changes": changes}
    out, close_at = [], {}  # not mappable: the suggestion on the plain line, for reading only
    for i, tkn in enumerate(toks):
        w = wrap.get(i)
        if w:
            out.append(f"[{w[0]}]")
            close_at[w[1]] = w[0]
        out.append(tkn)
        if i in close_at:
            out.append(f"[/{close_at[i]}]")
        if i in ins:
            out.append(ins[i])
    res = "".join(out) if zh else re.sub(r"\s+\[/", "[/", re.sub(r"(\[(?:slow|fast)\])\s+", r"\1", " ".join(out)))
    return {"text": res, "changes": changes, "blocked": blocked}


def mirror_note(rec, take, lang="en"):
    """A director note for Tune with AI from the measured read vs the take."""
    u = "characters" if lang == "zh" else "words"
    bits = []
    if rec.get("rate") and take.get("rate"):
        d = rec["rate"] / take["rate"] - 1
        bits.append(f"my read runs {rec['rate']} {u}/s of speech vs the take's {take['rate']} "
                    f"({'slower' if d < 0 else 'faster'} by {abs(d) * 100:.0f}%)")
    have = {p["after"]: p["len_s"] for p in take.get("pauses", [])}
    near = lambda k: next((have[h] for h in sorted(have, key=lambda h: abs(h - k)) if abs(h - k) <= 1), None)
    new = [p for p in rec["pauses"] if p["len_s"] >= 0.3 and (near(p["after"]) is None or p["len_s"] > near(p["after"]) + 0.4)]
    if new:
        bits.append("I pause " + ", ".join(f"{p['len_s']} s after {u[:-1]} {p['after']}" + (f" (take {near(p['after'])} s)" if near(p["after"]) else " (the take does not)")
                                           for p in new[:6]))
    rp, tp = rec["pitch"], take.get("pitch", {})
    if rp.get("range_st") and tp.get("range_st"):
        bits.append(f"my pitch range is {rp['range_st']} st vs {tp['range_st']} st "
                    f"({'more melodic' if rp['range_st'] > tp['range_st'] else 'flatter'})")
    for key, label in (("opening_st_s", "opening"), ("ending_st_s", "ending")):
        x = rp.get(key)
        if x is not None:
            bits.append(f"my {label} {'falls' if x <= SLOPE_FALL else 'rises' if x >= -SLOPE_FALL else 'stays level'}")
    ld = rec.get("loudness_db") or []
    if len(ld) == 8:
        a_, b_ = np.mean(ld[:3]), np.mean(ld[-3:])
        if abs(b_ - a_) >= 3:
            bits.append(f"I get {'louder' if b_ > a_ else 'quieter'} toward the end ({b_ - a_:+.0f} dB)")
    return "Match my delivery: " + "; ".join(bits) + "." if bits else ""


@app.post("/api/mirror")
def mirror_ep(body: dict = Body(...)):
    """Measure a rough read (upload_id) against the line's take: pace, pauses, pitch, loudness -> markup suggestions
    + a director note. The recording is only measured, never cloned."""
    pr = get_project(str(body.get("project") or ""))
    c = next((c for c in pr["clips"] if c["id"] == body.get("clip")), None)
    if not c:
        raise HTTPException(404, "clip not found")
    p = UPLOADS / f"{safe_id(str(body.get('upload_id') or ''))}.wav"
    if not p.exists():
        raise HTTPException(404, "recording not found (expired?)")
    lang = clip_lang(c, pr)
    text = parse_markup(c.get("text"))["plain"]
    words = None
    try:
        r = transcribe(p, words=True, language=lang)
        words = (r or {}).get("words")
    except Exception:
        pass
    rec = delivery_measure(load_mono(p), text, lang, words)
    t = next((t for t in c.get("takes", []) if t["id"] == body.get("take_id")), None) or active_take(c)
    take = None
    if t and take_path(pr["id"], t).exists():
        take = delivery_measure(load_mono(take_path(pr["id"], t)), text, lang, ((t.get("qc") or {}).get("words")))
    sug = mirror_suggest(c.get("text"), rec, take, lang)
    return {"recording": rec, "take": take, "take_id": (t or {}).get("id"), "lang": lang, "suggestion": sug,
            "note": mirror_note(rec, take or {}, lang), "placed_by": "whisper" if words else "speech time"}


# ---------------------------------------------------------------- lexicon portability: PLS (alias + phoneme) and CSV
PLS_NS = "http://www.w3.org/2005/01/pronunciation-lexicon"
LEX_IMPORT_MAX = 1_000_000
ARPABET_RE = re.compile(r"[A-Z]{1,2}[0-2]?(?: [A-Z]{1,2}[0-2]?)*")
CSV_COLS = ("word", "qwen3", "dramabox", "omnivoice", "case_sensitive", "enabled", "lang", "hint")


def lex_export_pls(entries):
    """PLS 1.0: alias = the Qwen3 spelling (DramaBox too when it differs), phoneme = OmniVoice CMU phonemes."""
    from xml.sax.saxutils import escape as x
    rows = []
    for e in entries:
        sp = e.get("spoken") or {}
        al = [a for a in dict.fromkeys([sp.get("qwen3"), sp.get("dramabox")]) if a]
        ph = re.fullmatch(r"\[([A-Z0-9 ]+)\]", sp.get("omnivoice") or "")
        rows.append(f"  <lexeme>\n    <grapheme>{x(e['word'])}</grapheme>\n" +
                    "".join(f"    <alias>{x(a)}</alias>\n" for a in al) +
                    (f"    <phoneme>{x(ph[1])}</phoneme>\n" if ph else "") + "  </lexeme>\n")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<lexicon version="1.0" xmlns="{PLS_NS}" alphabet="x-cmu" xml:lang="en-US">\n{"".join(rows)}</lexicon>\n')


def lex_export_csv(entries):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(CSV_COLS)
    for e in entries:
        sp = e.get("spoken") or {}
        w.writerow([e["word"], sp.get("qwen3", ""), sp.get("dramabox", ""), sp.get("omnivoice", ""),
                    int(e.get("case_sensitive", True)), int(e.get("enabled", True)), e.get("lang") or "", e.get("hint") or ""])
    return buf.getvalue()


def lex_parse(content, fmt):
    """-> (rows, errors). A row is a clean_lex body. No DTDs / entities (XML bombs), capped size."""
    if len(content) > LEX_IMPORT_MAX:
        raise HTTPException(413, "file too large (max 1 MB)")
    rows, errs = [], []
    if fmt == "pls":
        if re.search(r"<!(?:DOCTYPE|ENTITY)", content, re.I):
            raise HTTPException(400, "PLS with a DOCTYPE or entities is not accepted")
        import xml.etree.ElementTree as ET
        try:
            root = ET.fromstring(content.encode())
        except ET.ParseError as e:
            raise HTTPException(400, f"not valid PLS XML: {e}")
        ns = {"p": PLS_NS} if root.tag.startswith("{") else {"p": ""}
        q = (lambda t: f"p:{t}") if ns["p"] else (lambda t: t)
        alpha = (root.get("alphabet") or "").lower()
        for i, lx in enumerate(root.iterfind(q("lexeme"), ns), 1):
            gs = [g.text.strip() for g in lx.iterfind(q("grapheme"), ns) if g.text and g.text.strip()]
            al = [a.text.strip() for a in lx.iterfind(q("alias"), ns) if a.text and a.text.strip()]
            ph = [(p.text or "").strip() for p in lx.iterfind(q("phoneme"), ns) if (p.text or "").strip()]
            if not gs or not (al or ph):
                errs.append(f"lexeme {i}: needs a grapheme and an alias or phoneme")
                continue
            sp = {"qwen3": al[0] if al else "", "dramabox": al[1] if len(al) > 1 else al[0] if al else ""}
            cmu = ph[0].upper() if ph and alpha in ("x-cmu", "x-arpabet", "cmu", "") and ARPABET_RE.fullmatch(ph[0].upper()) else None
            if cmu:
                sp["omnivoice"] = f"[{cmu}]"
            elif ph:
                errs.append(f"“{gs[0]}”: phoneme in alphabet “{alpha or 'none'}” skipped (only CMU ARPAbet is used)")
            if not al and not cmu:
                continue
            sp["omnivoice"] = sp.get("omnivoice") or sp["qwen3"]
            for g in gs:  # each grapheme is its own entry
                rows.append({"word": g, "spoken": dict(sp)})
    elif fmt == "csv":
        rd = csv.reader(io.StringIO(content.lstrip("﻿")))
        head = [h.strip().lower() for h in next(rd, [])]
        if "word" not in head:
            raise HTTPException(400, f"CSV needs a header row with: {', '.join(CSV_COLS)}")
        for i, r in enumerate(rd, 2):
            d = dict(zip(head, (x.strip() for x in r)))
            if not d.get("word"):
                continue
            sp = {k: d.get(k, "") for k in LEX_ENGINES}
            sp["qwen3"] = sp["qwen3"] or sp["dramabox"]
            for k in ("dramabox", "omnivoice"):  # a column the file lacks stays empty: an update keeps the old spelling
                sp[k] = sp[k] or (sp["qwen3"] if k in head else "")
            if not sp["qwen3"]:
                errs.append(f"row {i}: “{d['word']}” has no spelling")
                continue
            b = {"word": d["word"], "spoken": sp}
            for k in ("case_sensitive", "enabled"):
                if d.get(k, "") != "":
                    b[k] = d[k].lower() in ("1", "true", "yes", "y")
            if d.get("lang"):
                b["lang"] = d["lang"]
            if d.get("hint"):
                b["hint"] = d["hint"]
            rows.append(b)
    else:
        raise HTTPException(400, "format is pls or csv")
    return rows, errs


def lex_import_plan(rows):
    """Diff against the lexicon: add / update (with field changes) / same; duplicates in the file (last wins) and
    words that already exist with different case are reported."""
    have = lex_entries()
    by_word = {e["word"]: e for e in have}
    by_low = {}
    for e in have:
        by_low.setdefault(e["word"].lower(), e)
    last, dups = {}, []
    for b in rows:
        try:
            c = clean_lex(b, {"case_sensitive": True, "enabled": True, "hint": "", "spoken": {}, "phonemes": []})
        except HTTPException:
            continue
        if c["word"] in last:
            dups.append(c["word"])
        last[c["word"]] = (b, c)
    plan = []
    for w, (b, c) in last.items():
        e = by_word.get(w)
        near = None if e else by_low.get(w.lower())
        if not e:
            plan.append({"action": "add", "word": w, "spoken": c["spoken"], **({"similar": near["word"]} if near else {})})
            continue
        ch = {}
        for k in LEX_ENGINES:
            if c["spoken"].get(k) and c["spoken"][k] != (e.get("spoken") or {}).get(k):
                ch[f"spoken.{k}"] = [(e.get("spoken") or {}).get(k, ""), c["spoken"][k]]
        for k in ("case_sensitive", "enabled", "lang", "hint"):
            if k in b and c.get(k) != e.get(k):
                ch[k] = [e.get(k), c.get(k)]
        plan.append({"action": "update" if ch else "same", "word": w, "id": e["id"], "changes": ch})
    return plan, sorted(set(dups))


@app.get("/api/lexicon/export")
def lexicon_export(fmt: str = "pls"):
    es = lex_entries()
    if fmt == "csv":
        return Response(lex_export_csv(es), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="hush-lexicon.csv"'})
    if fmt != "pls":
        raise HTTPException(400, "format is pls or csv")
    return Response(lex_export_pls(es), media_type="application/pls+xml",
                    headers={"Content-Disposition": 'attachment; filename="hush-lexicon.pls"'})


@app.post("/api/lexicon/import")
def lexicon_import(body: dict = Body(...)):
    """{format: pls|csv, content, apply}: without apply, a preview of what would change; with apply, adds new words
    and updates changed ones (only the fields the file has). Nothing is deleted."""
    fmt = str(body.get("format") or "").lower()
    rows, errs = lex_parse(str(body.get("content") or ""), fmt)
    with _lock:
        plan, dups = lex_import_plan(rows)
        res = {"plan": plan, "duplicates": dups, "errors": errs[:50],
               "counts": {a: sum(p["action"] == a for p in plan) for a in ("add", "update", "same")}, "applied": False}
        if not body.get("apply"):
            return res
        src, todo = {}, []
        for b in rows:
            src[" ".join(str(b["word"]).split())[:60]] = b
        for p in plan:
            b = src.get(p["word"])
            if not b or p["action"] == "same":
                continue
            if p["action"] == "add":
                e = clean_lex(b, {"case_sensitive": True, "enabled": True, "hint": "", "spoken": {}, "phonemes": []})
                e.update(id=f"{slugify(e['word'], 30)}-{uuid.uuid4().hex[:4]}", created_at=time.time())
            else:
                e = get_lex(p["id"])
                b = {**b, "spoken": {**(e.get("spoken") or {}), **{k: v for k, v in b["spoken"].items() if v}}}
                e = clean_lex(b, e)
            todo.append(e)
        c = db()
        try:
            with c:  # one transaction: all of the file or nothing
                for e in todo:
                    put_lex(e, c)
        finally:
            c.close()
        res["applied"] = True
    return res


app.mount("/media/video", StaticFiles(directory=VIDEOS), name="video")

app.mount("/media/lexicon", StaticFiles(directory=LEXDIR), name="lexicon")
app.mount("/media/outputs", StaticFiles(directory=OUTPUTS), name="outputs")
app.mount("/media/voices", StaticFiles(directory=VOICES), name="voices")
app.mount("/media/tmp", StaticFiles(directory=TMP), name="tmp")
app.mount("/media/uploads", StaticFiles(directory=UPLOADS), name="uploads")
app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
