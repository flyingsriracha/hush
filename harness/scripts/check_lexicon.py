"""Self-check (no models): lexicon replacement rules, lexicon-aware WER, queue persistence, Finish slider -> ffmpeg chain.
Run with .venv/bin/python scripts/check_lexicon.py"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
T0 = Path(tempfile.mkdtemp())  # before `import server`: importing it opens (and migrates) the data dir
os.environ["HUSH_DATA_DIR"], os.environ["HUSH_OUTPUTS_DIR"] = str(T0 / "data"), str(T0 / "outputs")
import server as S  # noqa: E402

ETAS = {"word": "ETAS", "case_sensitive": True, "spoken": {"qwen3": "EE-tahs", "omnivoice": "[IY1 T AA0 S]"}}
ASCMO = {"word": "ASCMO", "case_sensitive": False, "spoken": {"qwen3": "AHS-kih-mo"},
         "spoken_voice": {"voice-ivy": "Ahskimo"}}
L = [ETAS, ASCMO]
ap = lambda t, eng="qwen3", vid=None: S.apply_lexicon(t, eng, L, vid)[0]

# whole words, punctuation, possessive / plural / hyphen compounds, case sensitivity
assert ap("Welcome to ETAS.") == "Welcome to EE-tahs."
assert ap("(ETAS), “ETAS”!") == "(EE-tahs), “EE-tahs”!"
assert ap("ETAS's tools and ETAS-based flows") == "EE-tahs's tools and EE-tahs-based flows"
assert ap("two ASCMOs") == "two AHS-kih-mos"
assert ap("FETAS ETASX etas") == "FETAS ETASX etas"          # inside other words / case-sensitive entry untouched
assert ap("ascmo and Ascmo") == "AHS-kih-mo and AHS-kih-mo"  # case-insensitive entry
assert ap("ASCMO", vid="voice-ivy") == "Ahskimo"             # per-voice override
assert ap("[laughter] ETAS [EH1 T AH0 S]") == "[laughter] EE-tahs [EH1 T AH0 S]"  # tags / phonemes untouched
assert ap("ETAS's", "omnivoice") == "[IY1 T AA0 S IH0 Z]"     # suffix becomes phonemes inside a CMU bracket
assert ap("ASCMO", "dramabox") == "AHS-kih-mo"               # engine without its own value falls back to qwen3
p, hits = S.lex_quoted('A woman says, "Welcome to ETAS." She smiles. "ETAS rocks"', L)
assert p == 'A woman says, "Welcome to EE-tahs." She smiles. "EE-tahs rocks"' and hits == ["ETAS"]
assert S.lex_quoted('ETAS narrator says, "hi"', L)[0].startswith("ETAS")  # description outside quotes untouched

# lexicon-aware WER: a taught word may come back as 1-3 arbitrary transcript words; real errors still count
ref = "Welcome to ETAS. Today we're looking at ASCMO, our tool for model-based calibration."
lex = S.lex_tokens(L)
for hyp in ("Welcome to Etas. Today we're looking at Ask Mo, our tool for model based calibration.",
            "Welcome to E-TAS. Today we're looking at Ascimo, our tool for model-based calibration."):
    assert S.wer(ref, hyp, lex) == 0.0 and S.wer(ref, hyp) > 0, (hyp, S.wer(ref, hyp))
assert S.wer(ref, "Welcome to Etas. Today we're looking at Ask Mo, our car for model based calibration.", lex) > 0
assert S.wer("ETAS's tools", "Eetahs's tools", lex) == 0.0

# phoneme helpers
assert S.arpa_respell(S.ipa_arpa(["iː", "t", "ɑː", "s"])) == "EE-tahs"
assert S.arpa_respell(S.ipa_arpa(["ɑː", "s", "k", "ɪ", "m", "oʊ"])) == "AHS-kih-moh"
assert S.ph_align(["iː", "t", "ɑː", "s"], ["w", "ɛ", "l", "iː", "t", "ɑ", "s", "ð"], local=True) == (0.0, (3, 7))
assert "EE-tahs" in S.mutations("Ee-tahs") and "Eetahs" in S.mutations("EE-tahs")

# Finish sliders -> ffmpeg chain (order, clamping, off values)
assert S.finish_chain({}) == []
ch = S.finish_chain({"tempo": 0.9, "pitch": 2, "warmth": 3, "loudness": -16, "max_pause": 0.5, "room": 5})
assert ch[0].startswith("silenceremove=") and "stop_silence=0.5" in ch[0]
assert ch[1] == "asetrate=26939" and ch[2] == "aresample=24000" and ch[3] == "atempo=0.8018"
assert ch[4] == "lowshelf=f=220:g=3.0" and ch[5].startswith("aecho=0.85:0.9:23|41|67:0.350")  # room clamped to 1
assert ch[-1] == "loudnorm=I=-16.0:TP=-1.5:LRA=11"
assert S.style_plan("qwen3", "voice", {"pace": -0.5, "warmth": 1})["tempo"] == 0.9
assert "warmth" in S.style_plan("qwen3", "voice", {"warmth": 1})["disabled"]
assert "slow, unhurried" in S.style_plan("qwen3", "design", {"pace": -1}, "A woman.")["description"]

# queue persistence: a temp DB, a running job at "crash" is re-queued, pause + reorder + smart order work
S.DB_PATH = Path(tempfile.mkdtemp()) / "q.db"
S.init_db()
a = S.submit("clip", {"pid": "p", "cid": "a"}, "a", "qwen3", project="p")
b = S.submit("clip", {"pid": "p", "cid": "b"}, "b", "qwen3", project="p")
c = S.submit("quick", {"text": "x"}, "c", "dramabox")
d = S.submit("quick", {"text": "y"}, "d", "qwen3")
S.dbx("UPDATE jobs SET status='running' WHERE id=?", (a["id"],))
S.recover_jobs()
assert S.get_job(a["id"])["status"] == "queued"
S.kv_set("queue_paused", True)
assert S.next_job() is None
S.kv_set("queue_paused", False)
S.queue_reorder({"ids": [c["id"], a["id"], b["id"], d["id"]]})
assert S.next_job() == c["id"]
S.LAST["engine"] = "qwen3"                      # warm engine: d (quick) may jump ahead of c, a stays before b
S.kv_set("manual_head", None)
assert S.next_job() == a["id"]
S.dbx("UPDATE jobs SET status='done' WHERE id=?", (a["id"],))
assert S.next_job() == b["id"]
S.cancel(d["id"])
assert S.get_job(d["id"])["status"] == "cancelled"

# overlapping entries: the longer one wins; a disabled entry, read through the real lexicon table, is not applied
OV = [ETAS, {"word": "ETAS cloud", "case_sensitive": True, "spoken": {"qwen3": "EE-tahs klowd"}}]
assert S.apply_lexicon("ETAS cloud and ETAS", "qwen3", OV) == ("EE-tahs klowd and EE-tahs", ["ETAS", "ETAS cloud"])
S.put_lex({"id": "zz-off", "word": "ZORP", "enabled": False, "spoken": {"qwen3": "zee-orp"}})
S.put_lex({"id": "zz-on", "word": "ETAS", "spoken": {"qwen3": "EE-tahs"}})
assert S.apply_lexicon("ZORP at ETAS", "qwen3") == ("ZORP at EE-tahs", ["ETAS"])
print("lexicon + queue + slider checks ok")
