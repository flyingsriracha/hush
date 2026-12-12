# Hush

Local web app for voice-overs (formerly Voice Studio): paste a script or import subtitles, give each speaker a voice,
generate every line, fit lines to time slots, match loudness, and export joined audio, subtitles or a video.

Start: double-click `Hush.command` in the folder above this one (or run `./run.sh` here); stop with
`Stop Hush.command`. Setup and model downloads are in the top-level README.

## Layout
- Five tabs: **Projects, Studio, Voices, Pronunciation, Settings**. **Queue**, **History** and **Quick take** are
  slide-over panels from the nav on every tab. Create voice lives in Voices; Models live in Settings.
- **Studio** is one screen: lines on the left (speaker, text with highlighted markup, state chip draft / queued /
  generating / done / stale / too long / warning / failed, fit dot, duration) and an inspector on the right (take
  player with waveform, quality warnings that seek on click, takes, markup toolbar, voice and engine, Timing, Finish,
  Tune with AI).
- **Themes**: Dark (default), Light, Kawaii; switch in the nav, Settings or the palette. Saved in localStorage and
  the `kv` table (`GET/PUT /api/prefs`). Favicon and nav mark follow the theme.
- **Keyboard**: Cmd/Ctrl K palette (fuzzy over actions, projects, voices, lexicon words), `?` cheatsheet, J/K or
  arrows move between lines, Space plays the selected take, Cmd Enter generates the selected line, Esc closes panels.
- Every bulk generate shows a **plan** first: generate N, reuse M (or switch to an older matching take), K won't fit,
  estimated time. Staleness is a fingerprint of text, lexicon spellings, engine, voice, delivery, params and seed
  (`takes.fp`), so changing a line's voice or engine also marks it stale.

## Script markup (parsed on the server only, `POST /api/markup`)
`[pause 500ms]`, `[pause 1.2s]`, `[emotion: tender]` (DramaBox, Qwen3 described voices; ignored with a note
elsewhere), `[slow]...[/slow]` and `[fast]...[/fast]` (0.85x / 1.15x, pitch kept), `[[TERM|say it like this]]`
(overrides the lexicon once), `# Chapter title` lines, `NAME:` speaker labels. Markup is excluded from QC and captions.
Pauses are filled with room tone. Golden tests: `scripts/check_phase2.py`.

## Timing, loudness, export
- **Fit to slot**: a line gets a slot (seconds, or start/end timecodes; importing an `.srt`/`.vtt` creates slotted
  lines). Export trims edges, cuts pauses over 0.3 s, then speeds up (pitch kept) up to 1.35x; consecutive lines of
  one speaker share one factor; never slowed down; classes fits / fits with speed-up / tight / overflow. Before
  generation a pace estimate (median chars/s per voice and engine) gives the green / amber / red dot; red offers
  **Shorten to fit** (Gemma, diff review before accepting).
- **Loudness**: per project target -16 LUFS (or -14, -19, -23), two-pass loudnorm, true peak -1 dBTP; peaks are
  limited first when linear gain would exceed the ceiling. Per-clip before/after readout: Export menu, Loudness report.
- **Gaps**: per-line "gap after" plus a project default; room tone (spectrum of the quietest 100 ms windows, seeded
  noise, 40 ms crossfades) instead of digital silence, with a level trim. Optional "Tighten edges" at export.
- **Background bed**: upload music in Project settings; looped, ducked about 15 dB under speech (50 ms attack, 250 ms
  hold, 300 ms release), level slider.
- **Exports**: WAV, MP3 and M4A (chapters from `# Heading` / chapter lines), ZIP of lines, SRT / VTT (max 42
  chars per line, 2 lines, Whisper word timings when available), MP4 (attach a video: stream copy of the video plus
  the joined voice-over, optional original audio ducked, written atomically). The video panel plays the muted video
  with the joined voice-over in sync; selecting a line seeks.
- **Script cleaner** ("Clean for speech") shows before/after; English number/time/currency/abbreviation
  normalization is a per-project toggle (applied when generating, the text stays as written).
- **Quality warnings** per take: clipping, very quiet stretches, long silences, loud/quiet imbalance, with times.

New endpoints: `/api/markup`, `/api/clean`, `/api/normalize`, `/api/estimate`, `/api/projects/{id}/plan`,
`/fit`, `/loudness`, `/preview`, `/video` (POST/GET/DELETE), `/bed` (POST/DELETE), `/export.m4a|srt|vtt|mp4`,
`/api/quality`, `/api/shorten`, `/api/prefs`.

## Run
```bash
./run.sh            # http://127.0.0.1:7860  (VOICE_STUDIO_PORT to change)
```
Python 3.14 venv in `.venv` (`uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python torch torchaudio -e ../OmniVoice/repo fastapi uvicorn python-multipart httpx`).
On startup the harness loads OmniVoice and starts the Qwen3 worker if it is not running. All harness-side GPU jobs run
serially on one worker thread; each worker process serializes its own requests.

## Engines and ports
| Engine | Where | Port | Use it for |
|---|---|---|---|
| **Qwen3-TTS** (default) | `../Qwen3TTS/worker.py`, MLX, own venv | 7863 | natural, breathy, relaxed narration. Library voice = `/clone` from the voice's `ref.wav` + exact `ref_text` (same voice every clip); "Describe a voice" = `/design` from free text |
| **DramaBox** | `../DreamBox/worker.py`, MPS | 7862 | acted emotion: laughs, sighs, crying, whispers. Speaker description = the voice's `description` + emotion. Draft = 16 Euler steps (~8 s vs ~15 s denoise for 12 s audio) |
| **OmniVoice** | in-process (harness) | — | fast fallback. Library voices default to speed 0.9 |
| Gemma 3 12B (AI director) | inside the DramaBox worker | 7862 `/chat` | directing, voice profiles, tuning. Reuses DramaBox's own Gemma (never loaded twice); "gemma-only" load (~24 GB) when DramaBox itself is not loaded |

Generations start/load what they need and show the phase ("loading DramaBox…") on the clip. DramaBox outputs 48 kHz
stereo; the joined export resamples everything to 24 kHz mono (the ZIP keeps each take's native format).
Qwen3 has no speed parameter: pace comes from punctuation (`...`, commas) and, in Describe mode, the description.

Qwen3 worker: `../Qwen3TTS/run_worker.sh` — `GET /health`, `POST /load|/unload {model: design|clone}`, `POST /design`,
`POST /clone`, `POST /transcribe` (mlx-whisper large-v3-turbo). Long text is not chunked: a 227-word (~72 s) passage
came back complete (whisper transcript matched). Set `QWEN3_CHUNK_CHARS=250` to split on sentences if that ever degrades.

DramaBox repo patch (minimal, marked `# steps:` in `../DreamBox/repo/src/inference_server.py`): `generate(steps=30)`.

## Models panel (Settings)
Load / Unload per model, Start / Stop per worker, Unload all, live memory = macOS `footprint` of each process
(includes GPU memory). Loading something that would push past ~52 GB of 64 asks to unload the others first.
DramaBox ≈ 35 GB (Gemma included), Gemma alone ≈ 24 GB, Qwen3 ≈ 4.5 GB per model, OmniVoice ≈ 2–3 GB.

## AI director
- **Direct with AI** (clip): DramaBox → scene prompt `description, "dialogue" direction "dialogue"`; the quoted words are
  checked against the clip text (sounds like Hahaha/Hehehe/Mmm ignored) and a rule-based splitter with mild
  emotion-specific directions replaces it if the check fails or there are < 2 quoted parts. Qwen3 → delivery description
  (Describe mode). OmniVoice → non-verbal tags.
- **Direct all** (Studio toolbar): engine + emotion + prompt per clip; review, untick, apply.
- **Draft profile** (Create Voice): loose idea → name, Qwen3 description, DramaBox description, reference script,
  preview line, tags.
- **Tune with AI** (inspector): feedback + automatic analysis of the take (duration, words/min, pauses from an energy
  scan, median pitch, whisper transcript + WER) → validated parameter diff (unknown params rejected, values clamped),
  optional revised prompt/description/punctuation-only text → "Apply & regenerate" makes a new take (A/B stays).
- **Quality check**: every take is transcribed; WER > 15 % shows a ⚠ badge and "Retry · new seed".
- **Scene** (DramaBox): tested — a café/rain line raises the level between phrases by ~6–12 dB (still ~−55 dB), i.e.
  a little room tone, not a real ambience bed.

Self-check of the deterministic parts: `.venv/bin/python scripts/check_director.py`

## How voices are made
`.venv/bin/python scripts/seed_voices.py` (idempotent; needs the Qwen3 worker) seeds 10 young American women
(8 styles + 2 ASMR). For each: Qwen3 VoiceDesign reads a reference script (pause, breath, question, smile; separate
ASMR line) — up to 8 takes, keep the first that is 8–14 s with median F0 > 165 Hz (whispers skip the pitch check),
else the closest. The take becomes `ref.wav`, the script becomes `ref_text`, an OmniVoice `clone_prompt.pt` is built
from it, and the 2–3.5 s preview is rendered with Qwen3 `/clone` from the reference (= what Studio produces).
Old presets live in `data/voices_archive/`.
Create Voice: Designer · Qwen3 (primary), Attributes · OmniVoice, Upload / record.

## Voice designer and persona voices
- Persona chips 成熟 Mature, 贵妇 Noble lady, 御姐 Onee-san (combine freely) plus age (adults only), pitch (5 levels),
  pace, texture, attitude and accent compose the instruct text live (`POST /api/designer/compose`); the text stays
  editable. Explicit chips replace the persona's defaults; lowness is spelled out, authority becomes prosody
  (falling endings, short decisive pauses). Conflicts (breathy + commanding, high pitch + authority, cold + tender…)
  show inline. EN/ZH toggle: a single Chinese persona gives its verbatim template.
- Audition (`POST /api/designer/audition`) renders N candidates (default 3) through the queue; each shows median Hz,
  pitch range, pace and the first-two-seconds slope with a plain reading, and can be compared with a library voice
  (`GET /api/voices/{id}/metrics`). Lower pitch 0.5 to 2 semitones: `POST /api/designer/pitch`.
- Save as voice trims a reference over 20 s at the last pause (ref_text cut to match) and keeps the full clip as
  the locked persona preview. Make a variant reopens the designer prefilled.
- voice.json keys: `persona` (one line, 120), `backstory` (2000), `preview_text` (1200), `preview_locked`,
  `persona_attrs` (the designer chips), `favorite`. Persona + backstory + description go to the AI director as
  character context; the DramaBox speaker description is description + persona (`speaker_description`); the
  backstory is never spoken and never changes a take's fingerprint. Persona changes stale only DramaBox takes,
  and only when the speaker description actually changes.
- A locked preview is never regenerated (`make_preview`, `finalize_voice`, `POST /api/voices/{id}/preview` → 409).
  Replace preview (with a confirm) is the only overwrite. Any voice can take a locked preview from a Studio take
  or a candidate: `POST /api/voices/{id}/preview_from`. Write backstory: `POST /api/director/backstory` (Gemma;
  409 unless loaded or `allow_load`).

## Chinese and mixed scripts
Project default language (auto / en / zh) and per-line override. The language goes to Qwen3 (`English`/`Chinese`)
and OmniVoice, Whisper QC runs in that language with character error rate for Chinese, pace estimates use
Chinese characters per second, captions split by characters, lexicon entries can be limited to a language, and
number normalisation applies to English lines only. Language is added to the fingerprint only when not English.

## Acting, mirroring, drafts
- Act this line (DramaBox, `POST /api/act`): 2 or 3 directed readings; directions outside the quotes, sounds like
  Mm inside, never sigh or gasp inside quotes. Rule-based without Gemma.
- Mirror my delivery (`POST /api/mirror`): record or upload a rough read; it is measured (pace, pauses after which
  word, pitch quarters and slopes, loudness contour) against the take, never cloned. Suggestions become inline
  markup (one click, undoable) and a director note for Tune with AI.
- Plans over 60 s offer a faster draft (DramaBox 16 steps, OmniVoice 16 steps), never applied silently. Draft
  takes are marked and stay stale. Pace per voice + engine + language once a voice has 5 takes:
  `GET /api/pace/eval` reports in-sample vs held-out error.

## Lexicon import / export
`GET /api/lexicon/export?fmt=pls|csv`; `POST /api/lexicon/import {format, content, apply}` previews add / update /
same and duplicates, then applies. PLS alias = Qwen3/DramaBox spelling, phoneme (CMU ARPAbet) = OmniVoice.
No DTDs or entities, 1 MB cap. Nothing is deleted on import.

## Studio editing
Tick lines for bulk voice / engine / regenerate / delete; drag the grip to reorder; Cmd Z undoes delete line,
delete take (soft delete, `POST /api/projects/{p}/clips/{c}/takes/{t}/delete`), bulk edits, reorders and applied
markup within the session. Per-project notes sit above the lines.

## Where files go
- `data/studio.db` — SQLite (WAL): projects, clips, takes (+ Quick history), pronunciation lexicon (with learn
  candidates/scores), the job queue, presets, settings (`kv`). Settings → **Back up database** writes a consistent copy
  to `data/backups/studio-<time>.db` (sqlite backup API). Old `data/projects/*.json` were migrated once (counts checked)
  and renamed `*.json.bak`.
- `data/voices/<id>/` — still JSON: `voice.json` (`description`, `qwen3_description`, `default_engine`, `ref_text`,
  `preview_line`, `style`/`finish` defaults), `ref.wav`, `clone_prompt.pt`, `preview.wav`
- `data/lexicon/<id>/sample.wav` — your recording of a taught word
- `outputs/<project>/NN_<speaker|voice>_<slug>.wav` — active take per clip; `outputs/<project>/takes/` — every take;
  `takes/fx/` — Finish-processed copies (raw take kept); `outputs/_quick/` — Quick panel
- `data/uploads/`, `data/tmp/` (design candidates, learn candidates, previews — safe to clear)
- Logs: `data/server.log`, `data/qwen3.log`, `data/dramabox.log` (workers started by the harness)

## Scripts, projects, history
- **Guided start** (no project open): 1 paste or import a script (`.txt`, `.md`, `.docx` parsed with zipfile+xml,
  `.srt`, `.vtt`), split by line / blank line / sentence; 2 pick a voice, or one voice per speaker when ≥ 2 lines carry `NAME:` or `[NAME]`
  labels (label removed from the spoken text); 3 create / create & generate.
- **Speakers** row in Studio re-maps a speaker to another voice for all its clips.
- **Exports**: per clip WAV/MP3 buttons, ZIP (WAV or MP3 128/192/320 kbps), joined file (WAV or MP3). Names:
  `NN_<speaker-or-voice>_<slug>.<ext>`. Clips without audio are skipped and reported (header `X-Skipped-Clips`).
  MP3 is encoded at 44.1 kHz (at 24 kHz LAME caps at 160 kbps).
- **Projects** tab: search, open, rename, duplicate (takes copied), delete (confirm). Reopening restores clips,
  takes, active take, settings and the selected clip.
- **Stale takes**: editing a clip's text marks its active take *stale*; **Regenerate stale**
  regenerates only those.
- **History** panel: every Studio take and Quick generation — play, WAV/MP3, open in project, send to a new clip.

## Queue
One GPU worker drains a persistent queue (`jobs` table). The queue button (top right, badge = active count) opens a
drawer: label, engine, voice, state, elapsed, ETA (from each engine's measured real-time factor), drag or ↑/↓ to
reorder, cancel, retry failed, clear finished, pause/resume (the running item finishes). Options: smart order (prefer
the already-loaded engine; never reorders clips within a project; an item you moved to the top runs first), unload
models when done, macOS notification (osascript, off by default), and what to do with an item that was running when the
harness stopped: re-queue (default) or mark interrupted.

**Job monitor.** A pill at the bottom right shows "N running, M queued" (or "All done", or a failure count); click it for
a card with active then recent jobs: engine and status chips, a progress bar with percent (striped when unknown), phase,
elapsed and ETA, cancel (queued) and retry (failed). Expand a row for its error and **Show log** (timestamped steps plus
the Python traceback, with Copy). Drag it by its header; Esc collapses it; the eye-off button hides it (the Queue button
or Cmd K "Show job monitor" brings it back). It pops up when a job is queued unless "Don't pop up" is ticked; position
and state are saved in this browser. While hidden, finished or failed jobs raise a toast. The card and the queue drawer
share one poller (1.5 s while busy or open, 10 s idle, paused in a background tab).
Server side: `set_phase(job, text, done, total)` / `set_progress(job, done, total)` store `progress` (0..1, never
backwards; learn = step of 7 per engine, design = take of N; single renders estimate elapsed / ETA capped at 0.95;
otherwise null; done = 1). Every phase is appended to a bounded log (200 lines x 300 chars); a failure keeps the
one-line `error` plus the traceback in `error_detail` (20 000 chars). `GET /api/jobs/{id}/log` returns
`{log: [{t, text}], error, error_detail}`; `/api/queue` `recent` holds the last 50 finished jobs with `duration_s`.
Self-check: `.venv/bin/python scripts/check_monitor.py`.

## Pronunciation (Words tab)
Teach the app a word once; it is respelled per engine just before synthesis (clip text never changes).
- Matching: whole word, case-sensitive by default; possessives/plurals (`ETAS's`, `ETASs`) and punctuation kept;
  `[tags]` untouched. DramaBox: only inside the quoted dialogue. OmniVoice accepts CMU phonemes `[IY1 T AA0 S]`.
  Per-voice override spellings win over the engine spelling.
- **Teach a word** (also: select a word in a clip's text → "Teach “word”" chip): word, optional "sounds like" hint,
  optional recording (big button, auto-stops after ~0.7 s of silence, 5 s max, level meter). Steps: trim → phonemes
  of your recording (plain "EE · t · ah · z" + IPA) → candidates (from your phonemes incl. a CMU one for OmniVoice,
  your hint, simple rules, optionally the AI director) → each candidate synthesized bare and in the carrier sentence →
  scored by phoneme distance to your recording → refine: variants of the best 2, up to 3 rounds or until no gain →
  top 3 with % match beside your recording, best preselected, Save. Below 70 % it says so. Generalization (2 other
  voices, bare + a different sentence) is shown. Improve match / Re-record later.
- Phoneme recognizer: `facebook/wav2vec2-lv-60-espeak-cv-ft` (1.26 GB weights, CPU, ~1.3 GB RAM; listed in Models,
  loaded on demand). Scores compare phonemes, so they are speaker-independent but noisy on single bare words —
  treat ±10 % as noise. A respelling steers the model; it is not a guarantee on every take.
- QC is lexicon-aware: a taught word may match 1–3 transcript tokens (Whisper writes "OSCIMO" for "Oskeemo").
  Inspector → **Pronunciation check** (takes that used a taught word) finds each taught word in the take's phonemes and scores it.

## Style and Finish sliders
- **Style** (generation-side; what it really does depends on the engine — sliders with no effect are greyed with
  the reason): Qwen3 design → delivery phrases added to the description (shown, editable); Qwen3 clone → temperature /
  top_p, punctuation-based pauses, post time-stretch (energy/warmth/breathiness/pitch: use "Make a variant voice");
  DramaBox → description + stage pauses + cfg/stg/duration multiplier; OmniVoice → speed, temperatures, design
  attributes.
- **Finish** (ffmpeg, non-destructive, cached): tempo, pitch (resample-based, no formant preservation — artificial past
  ±2 st), warmth (low shelf 220 Hz), air (high shelf 6.5 kHz), de-ess, loudness (EBU R128 target), room (early
  reflections), tighten pauses. Live preview with A/B. No breath slider (nothing credible in this ffmpeg build).
- Each slider: plain explanation + a line computed from the clip (duration, LUFS, pitch), recommended range on the
  track, warning colour outside it, reset dot. Presets (5 built-in, save your own) and voice-level defaults that
  clips inherit. "Explain my settings" asks Gemma (only if loaded, or after you confirm the load).

Self-check: `.venv/bin/python scripts/check_lexicon.py` (replacement rules, lexicon-aware WER, phoneme helpers,
Finish filter mapping, Style mapping, queue persistence/order).

## Notes
- `normalize_text` needs WeTextProcessing/pynini (no macOS wheel) — shown disabled.
- A described (not library) voice is new on every take; keep one in Create Voice for a stable voice.

## Security
The harness only answers requests from its own page: non-GET calls need the header `X-Voice-Studio: 1`, and Host must be `127.0.0.1`/`localhost`. The Qwen3/DramaBox workers only read/write files under `harness/data`, `harness/outputs`, `DreamBox/repo/assets`, `Qwen3TTS/samples` (override with `VS_ALLOWED_ROOTS`). Re-check any time: `.venv/bin/python scripts/check_security.py`.

Checks: `scripts/check_security.py` (needs the server running), `check_director.py`, `check_lexicon.py`, `check_phase2.py`, `check_phase3.py`, `check_monitor.py`.
