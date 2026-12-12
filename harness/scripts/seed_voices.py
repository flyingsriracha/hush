"""Seed the voice library (idempotent: voices that already have ref + clone prompt + preview are skipped).

All young American women, designed with Qwen3-TTS VoiceDesign from a rich description:
  1. up to 8 takes of the reference script; keep the first that is 8-14 s with median F0 > 165 Hz (skipped for
     whispers), else the best available,
  2. ref.wav + ref_text (= the script) + OmniVoice clone_prompt.pt so every engine works with the voice,
  3. a 2-3.5 s preview rendered with Qwen3 /clone from the kept reference (what Studio will produce).
Needs the Qwen3 worker (started automatically). Old presets: move them to data/voices_archive/ first.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server as S  # noqa: E402

PACE = "speaking at a relaxed, unhurried pace with natural breaths and soft pauses, very natural and conversational, not like a narrator"
# key, name, qwen3 description, DramaBox description, tags, asmr/whisper
VOICES = [
    ("hazel", "Hazel",
     f"A 22-year-old American woman with a warm, friendly girl-next-door voice, medium pitch, a gentle smile in her voice, {PACE}, little laughs here and there, sounds like she is telling a close friend a personal story.",
     "A young American woman in her early twenties with a warm, friendly girl-next-door voice", ["warm", "friendly", "storytelling"], False),
    ("poppy", "Poppy",
     "A 21-year-old American woman with a bright, bubbly, slightly high voice, full of energy and delight, quick little giggles, expressive rises and falls, but still relaxed with natural breaths between phrases, cheerful and charming, not like a narrator.",
     "A young American woman in her early twenties with a bright, bubbly, cheerful voice", ["bright", "bubbly", "upbeat"], False),
    ("jade", "Jade",
     f"A 23-year-old American woman with a low, husky, smoky voice, a little raspy, confident and cool, {PACE}, a soft sigh or a low chuckle now and then, intimate and grounded.",
     "A young American woman in her early twenties with a low, husky, slightly raspy voice", ["husky", "low", "cool"], False),
    ("luna", "Luna",
     "A young American woman in her early twenties with a soft, airy, dreamy voice, light and floaty, slightly breathy, slow pace with long natural pauses and breaths, wistful and tender, intimate storytelling for a video voiceover.",
     "A young American woman in her early twenties with a soft, airy, dreamy voice", ["airy", "dreamy", "soft"], False),
    ("sloane", "Sloane",
     "A 24-year-old American woman with a clear, confident, articulate storyteller voice, medium pitch, warm and engaging, steady relaxed pace with natural breaths and purposeful pauses for emphasis, captivating like a favorite podcast host, not stiff, not like a newsreader.",
     "A young American woman in her early twenties with a clear, confident storyteller voice", ["clear", "confident", "storyteller"], False),
    ("ivy", "Ivy",
     "A 20-year-old American woman with a soft, gentle, slightly shy voice, a bit hesitant, quiet and sweet, small nervous laughs, slow pace with little pauses as if choosing her words, sincere and vulnerable, not like a narrator.",
     "A young American woman around twenty with a soft, gentle, slightly shy voice", ["soft", "shy", "gentle"], False),
    ("mia", "Mia",
     "A 22-year-old American woman with a playful, teasing, flirty voice, a grin you can hear, light giggles and playful sighs, lively melody, relaxed pace with natural breaths, mischievous and fun, like teasing a close friend.",
     "A young American woman in her early twenties with a playful, teasing voice and a grin in it", ["playful", "teasing", "fun"], False),
    ("nora", "Nora",
     f"A 25-year-old American woman who sounds calm and mature for her age, a smooth, warm, slightly low voice, composed and reassuring, {PACE}, thoughtful pauses, a quiet warmth and wisdom.",
     "A young American woman in her mid twenties with a calm, smooth, mature voice", ["calm", "mature", "reassuring"], False),
    ("willow", "Willow",
     "A young American woman softly whispering close to the microphone, ASMR style, breathy and intimate, very slow and calm, audible gentle breaths between phrases, tender and soothing, every word whispered.",
     "A young American woman whispering softly and intimately close to the microphone, ASMR style", ["asmr", "whisper", "sleep"], True),
    ("sage", "Sage",
     "A young American woman in her early twenties speaking very softly, close to the microphone, breathy soft-spoken ASMR voice, barely above a whisper but voiced, slow and soothing, gentle breaths and long calm pauses, warm and comforting.",
     "A young American woman in her early twenties with a breathy, soft-spoken, close-mic ASMR voice", ["asmr", "soft-spoken", "breathy"], False),
]


def median_f0(path):
    a = S.load_mono(path)
    f = torchaudio.functional.detect_pitch_frequency(torch.from_numpy(a).unsqueeze(0), S.SR).squeeze().numpy()
    f = f[(f > 60) & (f < 500)]
    return float(np.median(f)) if len(f) else 0.0


def pick_reference(key, desc, script, whisper, tries=8):
    best = None
    for i in range(tries):
        out = S.TMP / f"seed_{key}_{i}.wav"
        r = S.qwen3_generate("design", {"text": script, "instruct": desc}, out, {"seed": 1000 + i})
        d, f0 = r["duration"], median_f0(out)
        ok_len, ok_pitch = 8.0 <= d <= 14.0, whisper or f0 > 165
        print(f"   take {i}: {d:.1f}s f0={f0:.0f}Hz in {r['elapsed']:.1f}s {'OK' if ok_len and ok_pitch else 'retry'}",
              flush=True)
        score = (ok_len and ok_pitch, ok_pitch, -max(0.0, 8.0 - d, d - 14.0))  # else: right pitch, closest length
        if best is None or score > best[0]:
            best = (score, out)
        if ok_len and ok_pitch:
            break
    return best[1]


def main():
    for key, name, qdesc, desc, tags, whisper in VOICES:
        vid = f"voice-{key}"
        d = S.VOICES / vid
        if all((d / f).exists() for f in ("ref.wav", "clone_prompt.pt", "preview.wav")):
            print(f"skip {vid} (exists)")
            continue
        asmr = "asmr" in tags
        script = S.REF_SENTENCE_ASMR if asmr else S.REF_SENTENCE
        print(f"seeding {vid}", flush=True)
        d.mkdir(parents=True, exist_ok=True)
        S.write_json(d / "voice.json", {
            "id": vid, "name": name, "gender": "female", "description": desc, "qwen3_description": qdesc,
            "instruct": "", "tags": ["american", *tags], "default_speed": None, "default_engine": "qwen3",
            "ref_text": script, "preview_line": f"Hey... I'm {name}. Let's tell your story." if not asmr else
            f"Hi... I'm {name}. Just relax.", "created_at": time.time(), "origin": "preset"})
        src = pick_reference(key, qdesc, script, whisper)
        S.finalize_voice(vid, src, script)
        for f in S.TMP.glob(f"seed_{key}_*.wav"):
            f.unlink()
    print("\nvoice library:")
    for v in S.list_voices():
        p = S.voice_public(v)
        d = S.VOICES / v["id"]
        ok = all((d / f).exists() for f in ("ref.wav", "clone_prompt.pt", "preview.wav")) and v.get("ref_text")
        print(f"  {v['name']:<8} ref={p['ref_duration']}s preview={p['preview_duration']}s "
              f"{'complete' if ok else 'INCOMPLETE'}")


if __name__ == "__main__":
    main()
