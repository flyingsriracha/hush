"""Self-check for the deterministic parts of the AI director (no models needed): run with .venv/bin/python."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
T0 = Path(tempfile.mkdtemp())  # before `import server`: importing it opens (and migrates) the data dir
os.environ["HUSH_DATA_DIR"], os.environ["HUSH_OUTPUTS_DIR"] = str(T0 / "data"), str(T0 / "outputs")
import server as S  # noqa: E402

t = "I didn't think I'd ever go back. But that morning, the light was so soft. And honestly? I just smiled."
p = S.rule_based_scene("A young American woman speaks warmly", t, "joyful")
assert S.dialogue_ok(p, t), p                                       # fallback keeps every word, >= 2 segments
assert not S.dialogue_ok('X, "I did not think" She sighs. "I would go"', t)   # changed words are caught
assert not S.dialogue_ok(f'X, "{t}"', t)                            # a single quoted block is rejected
assert S.wer("When I was 17, hahaha I packed", "when i was seventeen i packed") == 0.0
assert S.wer("one two three four", "one two four") == 0.25
assert S.split_dialogue("Just one long sentence, with a comma in the middle of it") == \
    ["Just one long sentence,", "with a comma in the middle of it"]
clean, rej = S.clean_params({"temperature": "3", "foo": 1, "top_k": "40"}, S.QWEN_PARAMS, strict=True)
assert clean == {"temperature": 1.5, "top_k": 40} and len(rej) == 2
print("director checks ok")
