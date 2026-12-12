"""Self-check (no models) for the job monitor: step progress is monotonic and ends at 1, a failing job keeps a short
`error` + the traceback in `error_detail` + its log lines, the log is capped, /api/jobs/{id}/log shape, the jobs
migration is idempotent (backup first), recent is capped at 50, single renders estimate progress <= 0.95.
Everything runs on a temp DB + temp data dir. Run with .venv/bin/python scripts/check_monitor.py"""
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server as S  # noqa: E402

T = Path(tempfile.mkdtemp())
S.DATA, S.DB_PATH = T, T / "t.db"

# --- 1. migration: an old jobs table gains progress/log/error_detail once, after a backup; a second run is a no-op
c = sqlite3.connect(S.DB_PATH)
c.executescript("""CREATE TABLE takes(n INTEGER PRIMARY KEY, kind TEXT NOT NULL, project_id TEXT, clip_id TEXT, id TEXT NOT NULL,
  file TEXT NOT NULL, created REAL, data TEXT, fp TEXT, UNIQUE(project_id, id));
CREATE TABLE jobs(id TEXT PRIMARY KEY, kind TEXT, label TEXT, status TEXT, pos REAL, engine TEXT,
  args TEXT, meta TEXT, result TEXT, error TEXT, phase TEXT, created REAL, started REAL, finished REAL);
INSERT INTO jobs(id, kind, status, created) VALUES('zzmonold0001', 'x', 'done', 1);""")
c.commit()
c.close()
S.init_db()
cols = [r[1] for r in S.dbq("PRAGMA table_info(jobs)")]
assert {"progress", "log", "error_detail"} <= set(cols), cols
assert len(list((T / "backups").glob("studio-*.db"))) == 1
time.sleep(1.1)  # a second backup would get a new timestamped name
S.init_db()
assert [r[1] for r in S.dbq("PRAGMA table_info(jobs)")] == cols and len(list((T / "backups").glob("*.db"))) == 1
assert S.get_job("zzmonold0001")["status"] == "done"   # old rows survive

# --- 2. step job: progress strictly rises while it runs and ends at exactly 1
seen = []


@S.runner("zz_mon_step")
def _step(job, a):
    for i in range(5):
        S.set_phase(job, f"step {i + 1} of 5", i, 5)
        seen.append(S.dbq("SELECT progress FROM jobs WHERE id=?", (job["id"],))[0]["progress"])
    S.set_phase(job, "again step 2", 1, 5)   # a refine loop revisits an earlier step: progress must not go back
    seen.append(S.dbq("SELECT progress FROM jobs WHERE id=?", (job["id"],))[0]["progress"])
    return {"ok": True}


j = S.submit("zz_mon_step", {}, label="zz-mon step")
assert S.run_one(j["id"])
assert seen[0] is not None and all(b >= a for a, b in zip(seen, seen[1:])) and seen[1] > seen[0], seen
assert seen[-1] == seen[-2], seen
j = S.get_job(j["id"])
assert j["status"] == "done" and j["progress"] == 1, j
assert "log" not in j and "error_detail" not in j and j["duration_s"] is not None
log = S.job_log_view(j["id"])["log"]
assert [x["text"] for x in log][:2] == ["started", "step 1 of 5"] and log[-1]["text"] == "done", log
assert all(isinstance(x["t"], float) for x in log)


# --- 3. failing job: short one-line error, full traceback separately, log lines kept
def _deep():
    raise RuntimeError("zz-mon boom\nsecond line of detail")


@S.runner("zz_mon_fail")
def _fail(job, a):
    S.set_phase(job, "about to fail")
    _deep()


j = S.submit("zz_mon_fail", {}, label="zz-mon fail")
S.run_one(j["id"])
j = S.get_job(j["id"])
assert j["status"] == "error" and j["error"] == "zz-mon boom", j
lv = S.job_log_view(j["id"])
assert set(lv) == {"log", "error", "error_detail"} and lv["error"] == "zz-mon boom"
d = lv["error_detail"] or ""
assert d.startswith("Traceback") and "_deep" in d and "RuntimeError: zz-mon boom" in d and "second line" in d, d
assert [x["text"] for x in lv["log"]] == ["started", "about to fail", "error: zz-mon boom\nsecond line of detail"], lv["log"]

# --- 4. log cap: 200 newest lines of at most 300 chars; traceback cap 20 000 chars
@S.runner("zz_mon_chatty")
def _chatty(job, a):
    for i in range(250):
        S.set_phase(job, f"{i:03d} " + "x" * 400)
    raise ValueError("y" * 30000)


j = S.submit("zz_mon_chatty", {}, label="zz-mon chatty")
S.run_one(j["id"])
lv = S.job_log_view(j["id"])
assert len(lv["log"]) == 200 and all(len(x["text"]) <= 300 for x in lv["log"]), len(lv["log"])
assert lv["log"][-1]["text"].startswith("error: ") and lv["log"][0]["text"].startswith("051 ")
assert len(lv["error_detail"]) == 20000 and len(lv["error"]) <= 300

# --- 5. endpoint wiring: GET /api/jobs/{id}/log is a registered route; unknown id is a 404
assert any(getattr(r, "path", "") == "/api/jobs/{jid}/log" and "GET" in r.methods for r in S.app.routes)
try:
    S.job_log_view("nope")
    raise AssertionError("expected 404")
except S.HTTPException as e:
    assert e.status_code == 404

# --- 6. recent keeps the last 50 finished jobs with status, started, finished, duration
t0 = time.time() + 100  # newer than the jobs above
for i in range(60):
    S.dbx("INSERT INTO jobs(id, kind, label, status, pos, created, started, finished) VALUES(?,?,?,?,?,?,?,?)",
          (f"zzmon{i:07d}", "x", "zz-mon", ("done", "error", "cancelled")[i % 3], 1000 + i, 1, t0 + i, t0 + i + 2.5))
q = S.queue_view()
assert len(q["recent"]) == 50 and q["recent"][0]["id"] == "zzmon0000059", q["recent"][0]
assert all(x["status"] in S.FINISHED and x["finished"] for x in q["recent"]) and q["recent"][0]["duration_s"] == 2.5

# --- 7. single render: elapsed / estimate, capped at 0.95, null for unknown kinds
S.dbx("INSERT INTO jobs(id, kind, label, status, pos, engine, meta, created, started) VALUES(?,?,?,?,?,?,?,?,?)",
      ("zzmonrender1", "clip", "zz-mon", "running", 5000, "qwen3", '{"words": 5}', 1, time.time() - 1))
S.dbx("INSERT INTO jobs(id, kind, label, status, pos, created) VALUES(?,?,?,?,?,?)",
      ("zzmonqueued1", "design", "zz-mon", "queued", 5001, 1))
a = {x["id"]: x for x in S.queue_view()["active"]}
assert 0 < a["zzmonrender1"]["progress"] < 0.95 and a["zzmonqueued1"]["progress"] is None, a
S.dbx("UPDATE jobs SET started=? WHERE id='zzmonrender1'", (time.time() - 9999,))
assert S.queue_view()["active"][0]["progress"] == 0.95 and S.job("zzmonrender1")["progress"] == 0.95
print("monitor checks ok")
