"""Self-check (no models): inline markup goldens, overrides vs lexicon, fingerprints, fit steps, room tone, quality
warnings, captions, cleaner, normalization, SRT/VTT/chapters parsing, take freshness + plan, joined-export golden (loudness, room
tone, cue times), shared fit factor, duplicate/delete file ownership. Everything after the first fingerprint block runs
on a temp DB + temp data dirs. Run with .venv/bin/python scripts/check_phase2.py"""
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
T0 = Path(tempfile.mkdtemp())  # before `import server`: importing it opens (and migrates) the data dir
os.environ["HUSH_DATA_DIR"], os.environ["HUSH_OUTPUTS_DIR"] = str(T0 / "data"), str(T0 / "outputs")
import server as S  # noqa: E402

SR = S.SR
pm = S.parse_markup

# --- markup goldens: segments, pauses, rates, emotion, overrides, plain text for QC
m = pm("Hello there. [pause 500ms] How are you?")
assert [(s["text"], s["rate"], s["pause"]) for s in m["segments"]] == [("Hello there.", 1.0, 0.5), ("How are you?", 1.0, 0.0)], m
assert m["plain"] == "Hello there. How are you?" and m["pause_total"] == 0.5
assert pm("Wait [pause 1.2s]")["segments"] == [{"text": "Wait", "rate": 1.0, "pause": 1.2}]
assert pm("[pause 2s] Hi")["segments"][0] == {"text": "", "rate": 1.0, "pause": 2.0}
assert pm("x [pause 99s]")["segments"][0]["pause"] == 10.0                        # capped
m = pm("[emotion: tender] I [slow]really[/slow] mean it, [fast]right now[/fast].")
assert m["emotion"] == "tender"
assert [(s["text"], s["rate"]) for s in m["segments"]] == [("I", 1.0), ("really", 0.85), ("mean it,", 1.0), ("right now", 1.15), (".", 1.0)], m["segments"]
assert m["plain"] == "I really mean it, right now ."
m = pm("Try [[ASCMO|Oskeemo]] today")
assert m["plain"] == "Try ASCMO today" and m["tokens"][0]["kind"] == "say" and m["tokens"][0]["say"] == "Oskeemo"
assert pm("[laughter] Hi [IY1 T]")["tokens"] == [] and pm("[laughter] Hi")["plain"] == "[laughter] Hi"  # engine tags untouched
assert [t["kind"] for t in pm("[emotion: sad][pause 300ms][slow]a[/slow][[B|bee]]")["tokens"]] == ["emotion", "pause", "rate", "rate", "say"]
assert S.intended_text({"text": "Go [pause 1s] to [[ASCMO|Oskeemo]]"}) .split() == ["Go", "to", "ASCMO"]  # QC ignores markup

# --- [[TERM|say]] wins over the lexicon; the lexicon still applies elsewhere
L = [{"word": "ASCMO", "case_sensitive": False, "spoken": {"qwen3": "AHS-kih-mo"}},
     {"word": "ETAS", "case_sensitive": True, "spoken": {"qwen3": "EE-tahs"}}]
said, hits = S.engine_text("ASCMO and [[ASCMO|Oskeemo]] at ETAS", "qwen3", None, L)
assert said == "AHS-kih-mo and Oskeemo at EE-tahs" and hits == ["ASCMO", "ETAS"], said
assert S.engine_text("[[ETAS|Ee-tass]]", "qwen3", None, L) == ("Ee-tass", [])

# --- normalization + cleaner
N = S.normalize_en
assert N("It costs $5.99") == "It costs five dollars and ninety-nine cents"
assert N("at 3:30 pm on the 21st") == "at three thirty p m on the twenty-first"
assert N("In 1984 and 2024, 15% of 1,250 people") == "In nineteen eighty-four and twenty twenty-four, fifteen percent of one thousand two hundred fifty people"
assert N("Dr. Smith vs. Mr. Lee, e.g. 3.14") == "Doctor Smith versus Mister Lee, for example three point one four"
assert N("the 1990s") == "the nineteen nineties" and N("$2 million") == "two million dollars"
r = S.clean_script("## Intro\n**Bold** and *it* see [docs](https://x.io/a) or https://y.com/b. Cite [3] \U0001F600\n```\ncode\n```\n- item")
assert r["text"] == "# Intro\nBold and it see docs or . Cite\n\nitem", repr(r["text"])
assert {c["what"] for c in r["changes"]} >= {"code block", "link", "URL", "citation", "bold", "italic", "heading", "emoji", "list marker"}
assert S.clean_script("Wait [pause 500ms] [[ETAS|Ee-tahs]] [NAME] hi")["text"] == "Wait [pause 500ms] [[ETAS|Ee-tahs]] [NAME] hi"

# --- scripts: chapters from # headings, SRT cues -> slotted clips
items = S.parse_script("# Part one\nHello.\nWorld.\n# Part two\nBye.", "paragraph")
assert [(x["text"], x.get("chapter")) for x in items] == [("Hello.", "Part one"), ("World.", None), ("Bye.", "Part two")]
srt = "1\n00:00:01,000 --> 00:00:03,500\nANNA: Hi there.\n\n2\n00:00:04,000 --> 00:00:06,000\nMAYA: Hello\nyou.\n"
items = S.parse_script(srt, "paragraph")
assert items == [{"text": "Hi there.", "speaker": "ANNA", "start": 1.0, "target": 2.5},
                 {"text": "Hello you.", "speaker": "MAYA", "start": 4.0, "target": 2.0}], items

# --- audio: trim edges, tighten pauses, fit classes, shared speaker factor maths
t = np.arange(SR) / SR
tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
sil = lambda s: np.zeros(int(s * SR), np.float32)
a = np.concatenate([sil(0.5), tone, sil(1.0), tone, sil(0.4)])
b, lead, tail = S.trim_edges(a)
assert abs(lead - 0.47) < 0.011 and abs(tail - 0.37) < 0.011 and abs(len(b) / SR - 3.06) < 0.02, (lead, tail, len(b) / SR)
c, removed, n, kept = S.tighten(b)
assert n == 1 and abs(removed - 0.7) < 0.02 and abs(len(c) / SR - (3.06 - 0.7 - 0.01)) < 0.03, (removed, len(c) / SR)
assert abs(S.raw_to_out(3.0, lead, kept, 1.0) - 1.83) < 0.02            # time in the 2nd tone maps past the cut pause
assert [S.fit_class(x) for x in (0.9, 1.1, 1.3, 1.4)] == ["fits", "fits with speed-up", "tight", "overflow"]

# --- room tone: deterministic, at the quietest-window level; quality warnings fire
noise = np.random.default_rng(1).standard_normal(SR * 3).astype(np.float32) * 0.001
prof = S.tone_profile([np.concatenate([noise, tone])])
rt = S.synth_tone(SR, prof, 7)
assert np.array_equal(rt, S.synth_tone(SR, prof, 7)) and abs(20 * np.log10(np.sqrt((rt ** 2).mean())) + 60) < 1.5
assert S.tone_profile([np.zeros(SR * 2, np.float32)]) is None and not S.synth_tone(100, None).any()
d = Path(tempfile.mkdtemp())
S.write_wav(d / "clip.wav", np.clip(np.concatenate([tone * 6, tone * 0.3]), -1, 1))
S.write_wav(d / "quiet.wav", np.concatenate([tone * 0.02, tone * 0.02, sil(2.0), tone * 0.02]))
assert {w["kind"] for w in S.quality(d / "clip.wav")} >= {"clipping"}
q = S.quality(d / "quiet.wav")
assert {"quiet", "silence"} <= {w["kind"] for w in q} and q[0]["t"] == 0.0, q

# --- captions: <= 42 chars per line, <= 2 lines, cue times inside the clip's span
tl = {"duration": 10, "clips": [{"text": "This is a fairly long sentence that has to be split into more than one caption cue for sure.",
                                  "start": 1.0, "end": 7.0, "words": None, "chapter": "A", "slot_start": 0.5}]}
cues = S.caption_cues(tl)
assert cues[0][0] == 1.0 and cues[-1][1] == 7.0 and len(cues) >= 2
assert all(len(l) <= 42 for _, _, x in cues for l in x.split("\n")) and all(x.count("\n") <= 1 for _, _, x in cues)
assert S.captions_text(tl, "vtt").startswith("WEBVTT\n\n00:00:01.000 --> ")
assert S.chapters_of(tl) == [("A", 0.5, 10)]

# --- fingerprint: text, voice, engine and lexicon spellings change it; unrelated fields do not
base = {"text": "Welcome to ETAS", "engine": "qwen3", "mode": "voice", "voice_id": None, "qwen": {}}
f0 = S.clip_fp(base, L)
assert f0 == S.clip_fp({**base, "gap_after": 300, "target": 4}, L)
assert len({f0, S.clip_fp({**base, "text": "Welcome"}, L), S.clip_fp({**base, "engine": "omnivoice"}, L),
            S.clip_fp({**base, "voice_id": "voice-x"}, L), S.clip_fp({**base, "qwen": {"seed": 5}}, L),
            S.clip_fp(base, [L[0], {**L[1], "spoken": {"qwen3": "EH-tas"}}])}) == 6
assert S.clip_fp(base, [L[0]]) != f0                                      # word no longer in the lexicon
assert S.estimate("a" * 140, "qwen3", target=5)["fit"] in ("tight", "wont_fit")
# --- VTT: hours optional, cue settings / ids / NOTE / STYLE / inline tags never become spoken text
vtt = ("WEBVTT\n\nNOTE written by hand\n\nSTYLE\n::cue { color: red }\n\nintro\n00:01.000 --> 00:03.500 align:start position:10%\n"
       "<v Anna><c.loud>Hi</c> <00:00:02.000>there &amp; you.\n\n2\n01:04.000 --> 01:06.250 line:0\nSecond cue\n")
assert S.parse_script(vtt, "paragraph") == [{"text": "Hi there & you.", "speaker": None, "start": 1.0, "target": 2.5},
                                            {"text": "Second cue", "speaker": None, "start": 64.0, "target": 2.25}], S.parse_script(vtt, "paragraph")
assert S.parse_script("1\n00:00:01.000 --> 00:00:02.000 align:start\nHello.\n", "paragraph")[0]["text"] == "Hello."

# --- normalizer: scaled decimals, impossible times and dotted versions are never garbled
assert N("$5.5 million") == "five point five million dollars" and N("$1.25 billion") == "one point two five billion dollars"
assert N("$5.5") == "five point five dollars" and N("$5.50") == "five dollars and fifty cents"
assert N("at 24:00 or 25:61, not 9:05") == "at 24:00 or 25:61, not nine oh five"
assert N("version 2.0.1, v1.2.3 and 10.0.0.1.") == "version 2.0.1, v1.2.3 and 10.0.0.1."

# --- [emotion: ...] longer than 40 chars is parsed (never spoken), cut; several tags -> visible "last one wins"
long_dir = "a very long direction that goes on and on about how this line should really sound"
m = pm(f"[emotion: {long_dir}] Hello there.")
assert m["plain"] == "Hello there." and m["emotion"] == long_dir[:40].strip() and m["note"] is None, m
m = pm("[emotion: sad] Hi [emotion: joyful] there")
assert m["emotion"] == "joyful" and "last one" in m["note"] and m["plain"] == "Hi there"
assert "last one" in S.markup_ep({"text": "[emotion: sad] Hi [emotion: joyful] there", "engine": "dramabox"})["note"]

# ================= temp DB + data dirs from here on (never the real studio.db / outputs)
T = Path(tempfile.mkdtemp())
S.DB_PATH, S.OUTPUTS, S.VOICES, S.BEDS, S.VIDEOS = T / "t.db", T / "outputs", T / "voices", T / "beds", T / "video"
for x in (S.VOICES, S.BEDS, S.VIDEOS):
    x.mkdir(parents=True)
S.init_db()
VID = "voice-zz-fix"
(S.VOICES / VID).mkdir()
S.write_json(S.VOICES / VID / "voice.json", {"id": VID, "name": "Zz", "gender": "female", "description": "A calm woman",
                                              "ref_text": "Hello there.", "default_speed": None})
S.write_wav(S.VOICES / VID / "ref.wav", tone)
setv = lambda **kw: S.write_json(S.VOICES / VID / "voice.json", {**S.read_json(S.VOICES / VID / "voice.json"), **kw})

# --- fingerprint goes stale for every input that changes the audio
LX = [{"word": "ETAS", "case_sensitive": True, "spoken": {"qwen3": "EE-tahs", "omnivoice": "EE-tahs"}}]
for eng in ("qwen3", "omnivoice"):
    c = S.new_clip("Welcome to ETAS", engine=eng, voice_id=VID)
    f0 = S.clip_fp(c, LX)
    take = {"id": "t1", "fp": f0}
    assert not S.is_stale(c, take, S.clip_fp(c, LX))
    changes = {"text": lambda: S.clip_fp({**c, "text": "Welcome"}, LX),
               "voice id": lambda: S.clip_fp({**c, "voice_id": "voice-other"}, LX),
               "engine": lambda: S.clip_fp({**c, "engine": "dramabox"}, LX),
               "style": lambda: S.clip_fp({**c, "style": {"pace": -0.5}}, LX),
               "lexicon respelling": lambda: S.clip_fp(c, [{**LX[0], "spoken": {"qwen3": "EH-tas", "omnivoice": "EH-tas"}}])}
    for what, f in changes.items():
        assert S.is_stale(c, take, f()), (eng, what)
    S.write_wav(S.VOICES / VID / "ref.wav", tone * 0.5 if eng == "qwen3" else tone * 0.25)  # new recording
    assert S.is_stale(c, take, S.clip_fp(c, LX)), (eng, "ref.wav")
    take["fp"] = S.clip_fp(c, LX)
    setv(ref_text=f"Hello {eng}.")
    assert S.is_stale(c, take, S.clip_fp(c, LX)), (eng, "ref_text")
    take["fp"] = S.clip_fp(c, LX)
    setv(default_speed=1.2 if eng == "omnivoice" else None)
    assert S.is_stale(c, take, S.clip_fp(c, LX)) == (eng == "omnivoice"), (eng, "default_speed")  # Qwen3 has no speed
    take["fp"] = S.clip_fp(c, LX)
    setv(default_speed=None)
db_c = S.new_clip("Hi", engine="dramabox", voice_id=VID)
f0 = S.clip_fp(db_c, [])
setv(description="A loud man")
assert S.clip_fp(db_c, []) != f0                                          # DramaBox reads the description
assert S.clip_fp({**db_c, "engine": "qwen3", "mode": "design"}, []) == S.clip_fp({**db_c, "engine": "qwen3", "mode": "design"}, [])
# legacy formula is what the one-time restamp maps from: same for plain text, different where an override hides a word
assert S.clip_fp(c, LX, legacy=True) == S.clip_fp(c, LX)
assert S.clip_fp({**c, "text": "[[ETAS|Ee-tass]]"}, LX, legacy=True) != S.clip_fp({**c, "text": "[[ETAS|Ee-tass]]"}, LX)


# --- take generation: fp snapshot from the SAVED clip before rendering; "Retry, new seed" stays fresh
def fake_render(spec, text, out, job=None, lex=None):
    if HOOK:
        HOOK.pop()()
    S.write_wav(out, tone)
    return {"engine": spec.get("engine"), "params": {"seed": 4242}, "plain": text}


S.render, S.qc_take = fake_render, lambda *a, **k: None
HOOK = []
pid = "zz-fix-p2"
c1 = S.new_clip("First line.", voice_id=VID, qwen={"seed": 7})              # pinned seed
S.put_project({"id": pid, "name": "p", "created": 1, "updated": 1, "clips": [c1]})
S.generate_clip_job(pid, c1["id"], reseed=True)(None)
pr = S.project_public(S.get_project(pid))
assert len(pr["clips"][0]["takes"]) == 1 and not pr["clips"][0]["takes"][0]["stale"], "new-seed retry must be fresh"
assert [x["action"] for x in S.plan_items(pr)] == ["reuse"]
S.generate_clip_job(pid, c1["id"])(None)                                    # a normal take: fresh too
HOOK.append(lambda: S.put_project({**S.get_project(pid), "clips": [{**S.get_project(pid)["clips"][0], "text": "Edited meanwhile."}]}))
S.generate_clip_job(pid, c1["id"])(None)                                    # edited while rendering -> stale, not "fresh"
pr = S.project_public(S.get_project(pid))
assert [t["stale"] for t in pr["clips"][0]["takes"]] == [True, True, True]


# --- plan before run: reuse / switch / generate counts on a small fixture
def clip_with(text, *fps, active=-1):
    c = S.new_clip(text, voice_id=VID)
    c["takes"] = [{"id": f"{c['id']}_{k}", "file": "x.wav", "fp": f} for k, f in enumerate(fps)]
    c["active"] = c["takes"][active]["id"] if fps else None
    return c


fp_of = lambda t: S.clip_fp(S.new_clip(t, voice_id=VID), [])
P = {"id": "zz-fix-plan", "clips": [clip_with("Same.", "old", fp_of("Same.")),                       # active fresh
                                    clip_with("Back.", fp_of("Back."), "newer-stale"),                 # older take matches
                                    clip_with("Fresh, older stale.", fp_of("Fresh, older stale."), "x", active=0),
                                    clip_with("Nothing yet."), clip_with("Changed.", "a", "b")]}
acts = [x["action"] for x in S.plan_items(P)]
assert acts == ["reuse", "switch", "reuse", "generate", "generate"], acts
assert [x["action"] for x in S.plan_items(P, {"force": True})] == ["generate"] * 5
assert [x["action"] for x in S.plan_items(P, {"scope": "missing"})] == ["reuse", "reuse", "reuse", "generate", "reuse"]


# --- joined export golden: loudness target, true peak ceiling, room tone in the gaps (never digital zero, capped
# under speech), SRT cue times = clip placement (and the audio really sits there)
def spiky(sec):
    t = np.arange(int(sec * SR)) / SR
    a = 0.01 * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    a[:: SR // 8] = 0.95   # sparse full-scale clicks: only reaches the target through the limiter
    return a.astype(np.float32)


def project_with(pid, lens, **kw):
    clips = []
    for k, (sec, extra) in enumerate(lens):
        tid = f"c{k}_01"
        S.write_wav(S.OUTPUTS / pid / "takes" / f"{tid}.wav", spiky(sec))
        clips.append(S.new_clip(f"Line number {k} here.", id=f"{k:08x}", takes=[{"id": tid, "file": f"{tid}.wav"}], active=tid, **extra))
    return {"id": pid, "name": pid, "clips": clips, "gap_ms": 500, "lufs": -16, "room_tone": True, **kw}


G = project_with("zz-fix-golden", [(1.6, {}), (2.2, {})])
out, tl = S.join_project(G)
ld = S.loudness(out)
assert abs(ld["lufs"] + 16) <= 0.5 and ld["tp"] <= -1.0, ld
j = S.load_mono(out)
(a0, e0), (a1, e1) = [(x["start"], x["end"]) for x in tl["clips"]]
assert (a0, e0, a1, e1) == (0.0, 1.6, 2.1, 4.3), tl["clips"]                 # hand-derived: 1.6 s + 500 ms gap + 2.2 s
gap = j[int((e0 + 0.06) * SR): int((a1 - 0.06) * SR)]
gap_db, peak_db = 20 * np.log10(np.sqrt((gap ** 2).mean()) + 1e-12), 20 * np.log10(np.abs(j).max())
assert gap_db > -100 and gap_db - peak_db <= -25, (gap_db, peak_db)        # room tone, not zero, not speech-loud
w = j[int(2.0 * SR): int(2.2 * SR)][: SR // 5 // 120 * 120].reshape(-1, 120)  # 5 ms frames
k = 2.0 + int(np.argmax(np.sqrt((w ** 2).mean(axis=1)) > 4 * np.sqrt((gap ** 2).mean()))) * 0.005
assert 2.1 <= k <= 2.12, k                                                  # 2nd clip audio starts at 2.1 s (10 ms fade-in)
srt = S.captions_text(tl, "srt")
assert "00:00:00,000 --> 00:00:01,600" in srt and "00:00:02,100 --> 00:00:04,300" in srt, srt
# captions without the bed never replace the joined file (distinct cache names)
S.write_wav(S.BEDS / "zz-fix-bed.wav", spiky(3.0))
G["bed"] = {"file": "zz-fix-bed.wav", "lufs": -20}
full, _ = S.join_project(G)
nobed, tl2 = S.join_project(G, bed=False)
assert full != nobed and full.exists() and nobed.exists() and [x["start"] for x in tl2["clips"]] == [0.0, 2.1]

# --- fit: consecutive slotted clips of one speaker share ONE factor (the max of their needs, capped)
F = {"id": "zz-fix-fit", "clips": []}
lens = [(2.4, 2.0, "A"), (1.8, 2.0, "A"), (2.2, 2.0, "B")]
for k, (sec, tgt, spk) in enumerate(lens):
    tid = f"f{k}_01"
    S.write_wav(S.OUTPUTS / "zz-fix-fit" / "takes" / f"{tid}.wav", np.resize(tone, int(sec * SR)))
    F["clips"].append(S.new_clip("x", id=f"f{k:07x}", takes=[{"id": tid, "file": f"{tid}.wav"}], active=tid, target=tgt, speaker=spk))
rows = S.fit_plan(F)
assert rows[0]["need"] > 1.1 and rows[1]["need"] < 1.0 and rows[0]["group"] == rows[1]["group"] != rows[2]["group"], rows
assert rows[0]["tempo"] == rows[1]["tempo"] == round(min(S.FIT_MAX, rows[0]["need"]), 4), [r["tempo"] for r in rows]
assert rows[2]["tempo"] == round(min(S.FIT_MAX, max(1.0, rows[2]["need"])), 4)

# --- duplicate a project with a bed + video, delete the copy's bed and the copy: the original's files stay
src = "zz-fix-dup"
S.write_wav(S.BEDS / f"{src}-bed.wav", tone)
(S.VIDEOS / f"{src}-vid.mp4").write_bytes(b"not really a video")
S.put_project({"id": src, "name": "zz-fix-dup", "created": 1, "updated": 1, "clips": [],
               "bed": {"file": f"{src}-bed.wav", "name": "b"}, "video": {"file": f"{src}-vid.mp4", "duration": 1}})
dup = S.duplicate_project(src, {"name": "zz-fix-dup copy"})["id"]
db_ = S.get_project(dup)
assert db_["bed"]["file"] != f"{src}-bed.wav" and db_["video"]["file"] != f"{src}-vid.mp4"
assert (S.BEDS / db_["bed"]["file"]).exists() and (S.VIDEOS / db_["video"]["file"]).exists()
S.bed_delete(dup)
assert (S.BEDS / f"{src}-bed.wav").exists() and not (S.BEDS / db_["bed"]["file"]).exists()
S.join_project(project_with(dup, [(1.0, {})]))                              # leaves <dup>_full.* export caches
S.delete_project(dup)
assert (S.VIDEOS / f"{src}-vid.mp4").exists() and not (S.VIDEOS / db_["video"]["file"]).exists()
assert not list((S.OUTPUTS / dup).glob(f"{dup}_full*")) and (S.OUTPUTS / dup / "takes").exists()
S.delete_project(src)
assert not (S.BEDS / f"{src}-bed.wav").exists() and not (S.VIDEOS / f"{src}-vid.mp4").exists()
# --- startup: files in data/tmp older than 24 h are aged out, newer ones stay
S.TMP = T / "tmp"
S.TMP.mkdir()
(S.TMP / "old.wav").write_bytes(b"x"), (S.TMP / "new.wav").write_bytes(b"x")
os.utime(S.TMP / "old.wav", (time.time() - 25 * 3600,) * 2)
S.age_out_tmp()
assert [f.name for f in S.TMP.iterdir()] == ["new.wav"]
print("phase 2 checks ok")
