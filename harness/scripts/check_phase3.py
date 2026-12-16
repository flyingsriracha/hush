"""Self-check (no models): designer compose goldens + conflict warnings, persona preview lock in every regeneration
path, reference trim at a pause under 20 s, language detection + Chinese CER, delivery measurement on synthetic audio,
mirror markup, export gap_ms cache key, [emotion: ...] never spoken, PLS/CSV round trip, pathological loudness
<= -1 dBTP, character context for the director (b), DramaBox speaker description (c), persona fingerprints (e),
plus the review fixes (f): preview lock race, soft-deleted takes (project, history, import, undo, restore), history
staleness per project language, draft stale, lexicon scope/merge, pitch clamp, mirror on marked-up lines, trim floor.
Everything runs on a temp DB + temp data dirs. Run with .venv/bin/python scripts/check_phase3.py"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
T0 = Path(tempfile.mkdtemp())  # before `import server`: importing it opens (and migrates) the data dir
os.environ["HUSH_DATA_DIR"], os.environ["HUSH_OUTPUTS_DIR"] = str(T0 / "data"), str(T0 / "outputs")
import server as S  # noqa: E402
from fastapi import HTTPException  # noqa: E402

SR = S.SR
rng = np.random.default_rng(7)
T = Path(tempfile.mkdtemp())
S.DB_PATH, S.OUTPUTS, S.VOICES, S.TMP = T / "t.db", T / "outputs", T / "voices", T / "tmp"
for x in (S.VOICES, S.TMP, S.OUTPUTS):
    x.mkdir(parents=True)
S.init_db()
gap = lambda s: (rng.standard_normal(int(s * SR)) * 1e-4).astype(np.float32)


def word(d=0.28, f0=200.0):  # a voiced burst with a slight glide
    t = np.arange(int(d * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * (f0 + 40 * t) * t) * np.hanning(len(t)) ** 0.3).astype(np.float32)


# --- 1. designer: verbatim Chinese template, blends, explicit chips replace defaults, conflict warnings
c = S.compose_instruct({"archetypes": ["mature"]}, "zh")
assert c["text"] == S.PERSONA["mature"]["tpl"] and c["warnings"] == [] and c["authority"], c
assert S.compose_instruct({"archetypes": ["mature", "noble"]}, "zh")["text"] == S.PERSONA["mature"]["tpl"][:-1] + "，兼具贵妇的优雅从容。"
assert S.compose_instruct({"archetypes": ["mature"], "texture": ["breathy"], "attitude": ["commanding"]}, "zh")["text"] == \
    S.PERSONA["mature"]["tpl"][:-1] + "，气声明显。"                                  # chips the template already says are not repeated
e = S.compose_instruct({"archetypes": ["mature"]}, "en")["text"]
assert e.startswith("A mature woman in her forties") and "Very low pitch" in e and "contralto" in e and "chest" in e, e  # lowness in several words
assert "ending low with a falling pitch" in e and "short, decisive pauses" in e, e                                     # authority as prosody
c = S.compose_instruct({"archetypes": ["mature"], "pitch": "high"}, "en")
assert "High pitch" in c["text"] and "Very low pitch" not in c["text"] and len(c["warnings"]) == 1 and "high pitch" in c["warnings"][0].lower()
c = S.compose_instruct({"archetypes": ["onee"], "texture": ["breathy"], "attitude": ["commanding"]}, "en")
assert len(c["warnings"]) == 2 and any("Breathy and commanding" in w for w in c["warnings"]), c["warnings"]
assert len(S.compose_instruct({"attitude": ["cold", "tender"]}, "en")["warnings"]) == 1
assert S.compose_instruct({"archetypes": ["mature"]}, "en")["warnings"] == []
assert S.clean_persona({"archetypes": ["mature", "child"], "age": "teen", "texture": "husky"}) == \
    {"archetypes": ["mature"], "age": None, "pitch": None, "pace": None, "texture": [], "attitude": [], "accent": None}  # adults, known chips only

# --- 2. persona preview lock: every regeneration path leaves a locked preview alone; only Replace overwrites
VID = "zz-p3-lock"
d = S.VOICES / VID
d.mkdir()
S.write_json(d / "voice.json", {"id": VID, "name": "Lock", "gender": "female", "description": "A calm woman", "ref_text": "Hi.",
                                "default_engine": "qwen3", "preview_locked": True, "preview_text": "The long script."})
S.write_wav(d / "ref.wav", word(1.0))
S.write_wav(d / "preview.wav", word(2.0))
before = (d / "preview.wav").read_bytes()
calls = []
S.qwen3_clone_voice = lambda v, text, out, params=None, job=None, lang=None: (calls.append(text), S.write_wav(out, word(2.5)), {"duration": 2.5})[2]
S.omni_generate = lambda *a, **k: (calls.append("omni"), word(2.5))[1]
S.make_preview(S.get_voice(VID))                                                    # direct
try:
    S.regen_preview(VID, {})                                                        # endpoint
    raise AssertionError("regen of a locked preview must 409")
except HTTPException as x:
    assert x.status_code == 409
try:
    S.run_preview(None, {"vid": VID})                                               # job queued before the lock
    raise AssertionError("run_preview must refuse a locked voice")
except RuntimeError:
    pass
S.Omni.build_prompt = lambda path, ref_text=None, save_to=None: (Path(save_to).write_bytes(b"x"), type("P", (), {"ref_text": ref_text or "Hi."})())[1]
S.finalize_voice(VID, d / "ref.wav", "Hi.")                                         # new reference
assert (d / "preview.wav").read_bytes() == before and calls == [], calls
S.run_preview(None, {"vid": VID, "replace": True})                                  # explicit Replace preview
assert calls and (d / "preview.wav").read_bytes() != before and not S.get_voice(VID).get("preview_locked")
S.set_persona_preview(VID, d / "ref.wav", "From a take.")                           # a take becomes the locked preview
assert S.get_voice(VID)["preview_locked"] and S.get_voice(VID)["preview_text"] == "From a take."

# --- 3. reference trim: a 25 s read is cut inside the last pause before 20 s, never mid-word
parts, t, pause_at = [], 0.0, None
for k in range(60):
    parts.append(word(0.3)); t += 0.3
    g = 0.6 if k in (45, 59) else 0.4 if k == 20 else 0.05                         # pauses at ~7 s, ~16 s and ~21 s
    if k == 45:
        pause_at = (t, t + g)
    parts.append(gap(g)); t += g
a = np.concatenate(parts + [word(0.3)] * 10)
assert len(a) / SR > 20
cut = S.pick_trim_point(a, SR, S.REF_MAX_S)
assert pause_at[0] < cut < pause_at[1] and cut <= 20.0, (cut, pause_at)
assert len(a) / SR > 21.5 and any(e > 20 for _, e in S.pause_runs(a, SR, 0.15)), "fixture needs a pause after 20 s"
# no pause >= 0.15 s: the LATEST of the quietest frames (three identical 0.1 s digital silences), never the earliest
quiet = lambda: np.zeros(int(0.1 * SR), np.float32)
parts, t, zeros = [], 0.0, []
while t < 25:
    if any(abs(t - z) < 0.15 for z in (9.0, 14.0, 18.0)):
        zeros.append(t); parts.append(quiet()); t += 0.1
    parts.append(word(0.3)); t += 0.3
a = np.concatenate(parts)
assert not [p for p in S.pause_runs(a, SR, 0.15) if 3 < p[0] < 20], S.pause_runs(a, SR, 0.15)
cut = S.pick_trim_point(a, SR, S.REF_MAX_S)
assert zeros[-1] - 0.02 <= cut <= zeros[-1] + 0.1, (cut, zeros)
# a read over 20 s is never cut below 8 s, even when its only pause is at 5 s
parts = [word(0.3) for _ in range(16)] + [gap(0.6)] + [word(0.3) for _ in range(70)]
a = np.concatenate(parts)
assert 8.0 <= S.pick_trim_point(a, SR, S.REF_MAX_S) <= 20.0, S.pick_trim_point(a, SR, S.REF_MAX_S)
assert S.script_prefix("One two three four five", "one two three", "en") == "One two three"

# --- 4. language + Chinese CER
assert S.detect_lang("进来，把门关上。") == "zh" and S.detect_lang("Close the door.") == "en"
assert S.detect_lang("我们用 ASCMO 做标定") == "zh" and S.detect_lang("Say 你好 to the team today please") == "en"
assert S.wer("进来把门关上", "进来把门关了", None, "zh") == 0.167   # character level
assert S.wer("进来，把门关上。", "进来把门关上", None, "zh") == 0                  # punctuation ignored
assert S.units("你好 ASCMO 世界", "zh") == ["你", "好", "ascmo", "世", "界"] or len(S.units("你好 ASCMO 世界", "zh")) == 5
assert S.clip_fp({"text": "x", "engine": "qwen3"}, [], False, lang="en") == S.clip_fp({"text": "x", "engine": "qwen3"}, [], False)  # en keeps old fps
assert S.clip_fp({"text": "x", "engine": "qwen3"}, [], False, lang="zh") != S.clip_fp({"text": "x", "engine": "qwen3"}, [], False)
cues = S.caption_cues({"clips": [{"start": 0, "end": 6, "text": "进来，把门关上。你的方案我看了两遍，写得不错，但是还不够好。", "lang": "zh"}]})
assert "".join(q[2].replace("\n", "") for q in cues) == "进来，把门关上。你的方案我看了两遍，写得不错，但是还不够好。", cues
assert all(len(l) <= 16 for q in cues for l in q[2].split("\n")) and all(not l[0] in "，。" for q in cues for l in q[2].split("\n")), cues

# --- 5. delivery measurement on a synthetic read: known pauses after words 4 and 8, known pace
text = "one two three four five six seven eight nine ten eleven twelve"
parts = [gap(0.3)]
for i in range(12):
    parts += [word(0.28), gap(0.08)]
    parts += [gap(0.6)] if i == 3 else [gap(1.0)] if i == 7 else []
a = np.concatenate(parts + [gap(0.3)])
m = S.delivery_measure(a, text, "en")
assert [p["after"] for p in m["pauses"]] == [4, 8], m["pauses"]
assert abs(m["pauses"][0]["len_s"] - 0.68) < 0.08 and abs(m["pauses"][1]["len_s"] - 1.08) < 0.08, m["pauses"]
speech = 12 * 0.28 + 9 * 0.08                                                       # hand-derived: words + short gaps
assert abs(m["rate"] / (12 / speech) - 1) < 0.12, (m["rate"], 12 / speech)
sug = S.mirror_suggest(text, m, None, "en")
assert sug["text"] == "one two three four [pause 700ms] five six seven eight [pause 1100ms] nine ten eleven twelve", sug
assert S.mirror_suggest(text, m, m, "en")["changes"] == []                          # the take already pauses there
assert S.mirror_note(m, {}, "en").startswith("Match my delivery: ")

# --- 6. export cache key carries gap_ms (a joined file at another gap never reuses the cached one)
def spiky(sec):
    x = gap(sec); x[:: SR // 9] = 0.5
    return x


pid = "zz-p3-gap"
(S.OUTPUTS / pid / "takes").mkdir(parents=True)
clips = []
for k in range(2):
    S.write_wav(S.OUTPUTS / pid / "takes" / f"c{k}.wav", spiky(1.0))
    clips.append(S.new_clip("Line.", id=f"{k:08x}", takes=[{"id": f"c{k}", "file": f"c{k}.wav"}], active=f"c{k}"))
P = {"id": pid, "name": pid, "clips": clips, "gap_ms": 400, "lufs": -16, "room_tone": True}
o1, t1 = S.join_project(P)
o2, t2 = S.join_project(P, gap_ms=900)
assert o1 != o2 and o2.name.startswith(f"{pid}_full.gap900") and o1.name.startswith(f"{pid}_full.wav"[:-4]), (o1, o2)
assert abs((t2["clips"][1]["start"] - t1["clips"][1]["start"]) - 0.5) < 0.02
assert S.join_project(P, gap_ms=400)[0] == o1                                       # project default: same cache

# --- 7. [emotion: ...] of any length is never spoken
for s in ("[emotion: " + "very " * 80 + "sad] Hello there.", "[emotion: tender, unterminated Hello there.", "[emotion:] Hello there."):
    p = S.parse_markup(s)
    assert "emotion" not in p["plain"].lower() and "very" not in p["plain"], p["plain"]
    assert "[" not in "".join(x["text"] for x in p["segments"]), p["segments"]
assert S.parse_markup("[emotion: " + "x" * 400 + "] Hi")["emotion_cut"]

# --- 8. PLS + CSV round trip, duplicates, preview diff
S.put_lex({"id": "ascmo-zz", "word": "ASCMO", "case_sensitive": True, "enabled": True, "hint": "",
           "spoken": {"qwen3": "Oskeemo", "dramabox": "Oskeemo", "omnivoice": "[AA1 S K IY0 M OW0]"}})
S.put_lex({"id": "etas-zz", "word": "ETAS", "case_sensitive": True, "enabled": True, "hint": "", "lang": "en",
           "spoken": {"qwen3": "EE-tahs", "dramabox": "EE-tahs", "omnivoice": "EE-tahs"}})
es = S.lex_entries()
for fmt, out in (("pls", S.lex_export_pls(es)), ("csv", S.lex_export_csv(es))):
    rows, errs = S.lex_parse(out, fmt)
    plan, dups = S.lex_import_plan(rows)
    assert errs == [] and dups == [] and [p["action"] for p in plan] == ["same", "same"], (fmt, plan)
pls = S.lex_export_pls(es).replace("Oskeemo", "Ahs-kih-mo").replace("</lexicon>",
      "<lexeme><grapheme>Hush</grapheme><alias>hush</alias></lexeme><lexeme><grapheme>Hush</grapheme><alias>husH</alias></lexeme></lexicon>")
r = S.lexicon_import({"format": "pls", "content": pls})
assert r["counts"] == {"add": 1, "update": 1, "same": 1} and r["duplicates"] == ["Hush"] and not r["applied"], r
assert S.get_lex("ascmo-zz")["spoken"]["qwen3"] == "Oskeemo"                       # preview changes nothing
S.lexicon_import({"format": "pls", "content": pls, "apply": True})
assert S.get_lex("ascmo-zz")["spoken"]["qwen3"] == "Ahs-kih-mo" and S.get_lex("ascmo-zz")["spoken"]["omnivoice"] == "[AA1 S K IY0 M OW0]"
assert len(S.lex_entries()) == 3
for bad in ('<!DOCTYPE x [<!ENTITY a "aaaa">]><lexicon/>', "<lexicon"):
    try:
        S.lex_parse(bad, "pls")
        raise AssertionError("bad PLS accepted")
    except HTTPException:
        pass

# --- 9. loudness on pathological input ends at or below -1 dBTP
for name, x in (("spike", np.r_[gap(2.0), np.float32([0.99]), gap(2.0)]), ("clicks", spiky(4.0) * 1.9),
                ("square", np.sign(np.sin(2 * np.pi * 50 * np.arange(SR * 2) / SR)).astype(np.float32) * 0.999)):
    src, dst = T / f"{name}.wav", T / f"{name}_n.wav"
    S.write_wav(src, x)
    S.loudnorm_file(src, dst, -16.0)
    ld = S.loudness(dst)
    assert ld["tp"] <= -1.0 + 0.05, (name, ld)

# --- (b) director gets persona + backstory + description as character context; (c) DramaBox speaker description
V = {"id": "zz-p3-v", "name": "Vera", "gender": "female", "description": "A low, husky woman in her forties.",
     "persona": "Runs a private bank", "backstory": "Grew up in Lisbon; never raises her voice."}
msgs = S.with_character([{"role": "system", "content": "SYS"}, {"role": "user", "content": "U"}], V)
assert all(s in msgs[0]["content"] for s in ("Runs a private bank", "Grew up in Lisbon", "A low, husky woman")) and msgs[1]["content"] == "U"
seen = []
S.director_chat = lambda messages, **k: (seen.append(messages[0]["content"]), ('"x"', "spy"))[1]
S.direct_qwen3("Hi.", V, "calm")
S.direct_dramabox("Hi.", V, "calm")
S.act_line("Hi.", V, "calm", "", 2, "", True)
assert len(seen) == 3 and all("Grew up in Lisbon" in s for s in seen), seen
sd = S.speaker_description(V)
assert "runs a private bank" in sd.lower() and "Lisbon" not in sd and len(sd) < 200, sd
assert "Lisbon" not in S.dramabox_prompt(V, "warm", "Hi.") and "runs a private bank" in S.dramabox_prompt(V, "warm", "Hi.").lower()
J = {**V, "description": "A woman in her forties, a CEO in full control.", "persona": "CEO in full control"}
assert S.speaker_description(J) == J["description"]                                 # not said twice

# --- (e) fingerprints: persona only stales engines whose prompt reads it; backstory never stales a take
(S.VOICES / V["id"]).mkdir()
S.write_wav(S.VOICES / V["id"] / "ref.wav", word(1.0))
fp = lambda eng, **kw: (S.write_json(S.VOICES / V["id"] / "voice.json", {**V, **kw}),
                        S.clip_fp({"text": "Hi.", "engine": eng, "mode": "voice", "voice_id": V["id"]}, []))[1]
for eng in ("qwen3", "omnivoice"):
    assert fp(eng) == fp(eng, persona="Something else") == fp(eng, backstory="Other life"), eng
assert fp("dramabox") != fp("dramabox", persona="Something else")
assert fp("dramabox") == fp("dramabox", backstory="Other life")
assert fp("dramabox", persona="") == fp("dramabox", persona="", backstory="x", preview_text="y")

# --- (f) review fixes
# lock race: a take set as the locked persona preview WHILE an auto preview renders wins (Qwen3 and OmniVoice paths)
for eng in ("qwen3", "omnivoice"):
    RID = f"zz-p3-race-{eng}"
    d = S.VOICES / RID
    d.mkdir()
    S.write_json(d / "voice.json", {"id": RID, "name": "Race", "default_engine": eng, "ref_text": "Hi."})
    S.write_wav(d / "ref.wav", word(1.0))
    S.write_wav(d / "preview.wav", word(2.5))
    S.write_wav(T / "take.wav", word(4.0, 330.0))

    def mid_render(*a, **k):  # the user clicks "Use as preview" while the auto preview renders
        S.set_persona_preview(RID, T / "take.wav", "My chosen line.")
        return word(2.8)
    S.qwen3_clone_voice = lambda v, text, out, params=None, job=None, lang=None: (S.write_wav(out, mid_render()), {"duration": 2.8})[1]
    S.omni_generate = mid_render
    S.run_preview(None, {"vid": RID}) if eng == "qwen3" else S.make_preview(S.get_voice(RID), prompt=object())
    v = S.get_voice(RID)
    assert v.get("preview_locked") and v.get("preview_text") == "My chosen line.", (eng, v)
    assert abs(S.wav_dur(d / "preview.wav") - 4.0) < 0.05, (eng, S.wav_dur(d / "preview.wav"))    # the take, not the render
    assert not list(S.TMP.glob(f"preview_{RID}_*.wav")), eng

# preview_text: one cap (2000) everywhere, whitespace kept
pt = "Line one.\n\n  Line two." + "x" * 3000
assert S.clean_voice_fields({"preview_text": pt})["preview_text"] == pt.strip()[:2000] == pt[:2000]
assert S.clean_voice_fields({"persona": "a  b"})["persona"] == "a b"

# soft-deleted takes: out of the project, out of history, not importable, not resurrected by undoing a deleted line;
# restore brings back the active flag
pid = "zz-p3-del"
(S.OUTPUTS / pid / "takes").mkdir(parents=True)
for k in ("t1", "t2"):
    S.write_wav(S.OUTPUTS / pid / "takes" / f"{k}.wav", word(1.0))
c = S.new_clip("Hello there.", id="0000000a", takes=[{"id": k, "file": f"{k}.wav", "text": "Hello there.", "engine": "qwen3",
                                                    "created": n} for n, k in enumerate(("t1", "t2"), 1)], active="t2")
S.put_project({"id": pid, "name": pid, "clips": [c], "created": 1, "updated": 1})
S.delete_take(pid, "0000000a", "t2", {})
P = S.get_project(pid)
assert [t["id"] for t in P["clips"][0]["takes"]] == ["t1"] and P["clips"][0]["active"] == "t1", P["clips"][0]
assert [h["take"] for h in S.history(50, "") if h.get("project") == pid] == ["t1"], S.history(50, "")
try:
    S.import_take(pid, {"src": f"/media/outputs/{pid}/takes/t2.wav", "text": "Hello there."})
    raise AssertionError("a deleted take must not be importable")
except HTTPException as x:
    assert x.status_code == 409
S.save_project(pid, {"clips": []})                                                 # delete the line
S.save_project(pid, {"clips": [{"id": "0000000a", "text": "Hello there."}]})       # undo it
P = S.get_project(pid)
assert [t["id"] for t in P["clips"][0]["takes"]] == ["t1"] and P["clips"][0]["active"] == "t1", P["clips"][0]  # never a deleted take
S.delete_take(pid, "0000000a", "t2", {"restore": True, "active": True})
P = S.get_project(pid)
assert [t["id"] for t in P["clips"][0]["takes"]] == ["t1", "t2"] and P["clips"][0]["active"] == "t2", P["clips"][0]
assert sorted(h["take"] for h in S.history(50, "") if h.get("project") == pid) == ["t1", "t2"]

# history staleness uses the project's language + normalize (same answer as Studio)
pid = "zz-p3-hl"
(S.OUTPUTS / pid / "takes").mkdir(parents=True)
S.write_wav(S.OUTPUTS / pid / "takes" / "h1.wav", word(1.0))
c = S.new_clip("Hello there.", id="0000000b", engine="qwen3")
c["takes"], c["active"] = [{"id": "h1", "file": "h1.wav", "text": c["text"], "engine": "qwen3", "created": 5,
                            "fp": S.clip_fp(c, None, True, lang="zh")}], "h1"
S.put_project({"id": pid, "name": pid, "clips": [c], "created": 1, "updated": 1, "lang": "zh", "normalize": True})
assert S.project_public(S.get_project(pid))["clips"][0]["takes"][0]["stale"] is False                  # Studio
assert [h["stale"] for h in S.history(50, "") if h.get("project") == pid] == [False]                     # History agrees

# a draft take is stale until a full render replaces it
pid = "zz-p3-draft"
(S.OUTPUTS / pid / "takes").mkdir(parents=True)
S.put_project({"id": pid, "name": pid, "clips": [S.new_clip("Hello there.", id="0000000c", engine="omnivoice")], "created": 1, "updated": 1})
S.render = lambda spec, text, out, job=None, lex=None: (S.write_wav(out, word(1.0)), {"engine": spec["engine"], "params": {}})[1]
S.qc_take, S.quality = (lambda *a, **k: None), (lambda *a, **k: [])
S.generate_clip_job(pid, "0000000c", draft=True)(None)
tk = S.project_public(S.get_project(pid))["clips"][0]["takes"][0]
assert tk["draft"] and tk["stale"], tk

# lexicon: language scope; an import updates only the fields the file has (a learned entry keeps the rest)
zh_only = [{"id": "zz-l", "word": "ETAS", "lang": "zh", "enabled": True, "case_sensitive": True, "spoken": {"qwen3": "yi ta si"}}]
assert S.apply_lexicon("Use ETAS now.", "qwen3", zh_only, lang="en") == ("Use ETAS now.", [])
assert S.apply_lexicon("Use ETAS now.", "qwen3", zh_only, lang="zh")[1] == ["ETAS"]
S.put_lex({"id": "learned-zz", "word": "Lirien", "case_sensitive": True, "enabled": True, "hint": "learned", "learned": True,
           "phonemes": ["L", "IH1"], "spoken": {"qwen3": "Leer-ee-en", "dramabox": "LEER-yen", "omnivoice": "[L IH1 R IY0 AH0 N]"},
           "spoken_voice": {"zz-p3-v": "Leery-en"}})
r = S.lexicon_import({"format": "csv", "content": "word,qwen3\nLirien,Lih-ree-en\n", "apply": True})
assert r["counts"]["update"] == 1, r
e = S.get_lex("learned-zz")
assert e["spoken"] == {"qwen3": "Lih-ree-en", "dramabox": "LEER-yen", "omnivoice": "[L IH1 R IY0 AH0 N]"}, e
assert e["phonemes"] == ["L", "IH1"] and e["spoken_voice"] == {"zz-p3-v": "Leery-en"} and e["learned"] and e["hint"] == "learned", e

# pitch: lowered by 0.5 to 2 semitones only
S.write_wav(S.TMP / "abcdef012345_0.wav", word(1.5))
assert S.designer_pitch({"token": "abcdef012345_0", "semitones": 7})["semitones"] == -2.0
assert S.designer_pitch({"token": "abcdef012345_0", "semitones": 0.1})["semitones"] == -0.5
for bad in ("abc", "2.5x", [1]):
    try:
        S.designer_audition({"instruct": "A calm woman", "text": "Hello.", "n": bad})
        raise AssertionError("audition n must be validated")
    except HTTPException as x:
        assert x.status_code == 400, bad

# Mirror on a marked-up line: existing tags stay, a [pause] at the same spot is updated, nothing inside [[..|..]]
line = "[emotion: cold] Welcome to [[ETAS|ee-tahs]], we [slow]never[/slow] stop. [pause 300ms] Ever again my friend ok"
rec = {"pauses": [{"after": 3, "len_s": 0.8, "at_s": 1}, {"after": 6, "len_s": 0.6, "at_s": 2}],
       "segments": [{"from": 6, "to": 10, "rel": 1.3}]}
sug = S.mirror_suggest(line, rec, None, "en")
assert sug["text"] == ("[emotion: cold] Welcome to [[ETAS|ee-tahs]], [pause 800ms] we [slow]never[/slow] stop. [pause 600ms] "
                       "[fast]Ever again my friend[/fast] ok") and "blocked" not in sug, sug
assert S.parse_markup(sug["text"])["plain"] == S.parse_markup(line)["plain"] and "  " not in sug["text"]
zh = S.mirror_suggest("进来，把[[ETAS|伊塔斯]]门关上。你的方案我看了。", {"pauses": [{"after": 4, "len_s": 0.6, "at_s": 1}],
                      "segments": [{"from": 8, "to": 14, "rel": 0.7}]}, None, "zh")
assert zh["text"] == "进来，把[[ETAS|伊塔斯]][pause 600ms]门[slow]关上。你的方案[/slow]我看了。"  # 4 units = 进来把E: after the whole tag and " " not in zh["text"], zh
assert "blocked" not in S.mirror_suggest("A b c", {"pauses": [{"after": 1, "len_s": 0.5}], "segments": []}, None, "en")

# Japanese (kana): never English; Chinese engine setting + a visible note
assert S.detect_lang("こんにちは、元気ですか") == "zh" and S.detect_lang("カタカナ") == "zh" and S.detect_lang("达·芬奇 painted") == "zh"
assert "Japanese" in (S.markup_one({"text": "こんにちは"}, {}).get("note") or "") and not S.markup_one({"text": "Hi."}, {}).get("note")
print("phase 3 checks ok")
