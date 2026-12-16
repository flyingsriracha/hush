# Hush

A local voice-over studio for Apple Silicon Macs. Paste a script, give each speaker a voice, generate every line,
fit lines to time slots, match loudness, and export audio, subtitles or a muxed video. All speech and AI processing runs on
your own machine: no cloud services, no accounts. (The page loads its fonts and icons from Google Fonts and unpkg.)

Hush is a web app (FastAPI + plain JavaScript, no build step) that drives three open text-to-speech models and one
language model through small local workers.

- Voice library with personas, a voice designer, and voice cloning from a short reference
- Script import (text, Markdown, .docx, SRT/VTT) with speakers, time slots and chapters
- Pronunciation dictionary, including "teach a word from my recording"
- An AI director (Gemma) that suggests delivery, stage directions and shorter rewrites
- Fit to time slot, loudness matching, room tone, subtitles (SRT/VTT), MP4 export
- English and Chinese scripts
- Persistent job queue with a floating job monitor, history, undo, three themes

Feature details, script markup and the API are in [harness/README.md](harness/README.md).

## Requirements

- macOS on Apple Silicon. Developed on an M5 Pro with 64 GB of memory. DramaBox needs about 35 GB loaded and the
  Gemma director about 24 GB; Qwen3-TTS and OmniVoice are far lighter.
- Python 3.14
- `ffmpeg` and `ffprobe` on your PATH
- [`uv`](https://docs.astral.sh/uv/) (or plain `venv` + `pip`)
- The Hugging Face CLI `hf` for model downloads: `uv tool install huggingface_hub`
- About 45 GB of disk for all models. Qwen3-TTS alone is enough to start.

## Models

No model weights are in this repository. Download the ones you want from Hugging Face.

| Model | Used for | Hugging Face | Where it goes |
|---|---|---|---|
| Qwen3-TTS 1.7B VoiceDesign (MLX, bf16) | Designing new voices from a text description | [mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16) | Hugging Face cache (downloads on first use) |
| Qwen3-TTS 1.7B Base (MLX, bf16) | Default engine: speaking with a library voice (cloning) | [mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16) | Hugging Face cache |
| Whisper large-v3-turbo (MLX) | Transcript check of every take, captions | [mlx-community/whisper-large-v3-turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo) | Hugging Face cache |
| OmniVoice | Fast engine, phoneme-exact pronunciation | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | `OmniVoice/model/` |
| DramaBox | Acted delivery: sighs, pauses, emotion | [ResembleAI/Dramabox](https://huggingface.co/ResembleAI/Dramabox) | `DreamBox/model/` |
| Gemma 3 12B (instruction tuned) | DramaBox text encoder and the AI director | [google/gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it) (mirror used here: [unsloth/gemma-3-12b-it](https://huggingface.co/unsloth/gemma-3-12b-it)) | `DreamBox/gemma-3-12b-it/` |
| wav2vec2 phoneme recognizer | Learning a word from your recording, pronunciation check | [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | Hugging Face cache (downloads on first use) |

Code the workers import (clone these next to the weights):

| Project | Repository | Where it goes |
|---|---|---|
| OmniVoice | [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) | `OmniVoice/repo/` |
| DramaBox | [resemble-ai/DramaBox](https://github.com/resemble-ai/DramaBox) | `DreamBox/repo/` |

### Model licenses

Each model has its own license, and they are not all the same. Read them before commercial use.

- Qwen3-TTS: Apache-2.0 according to its model card.
- DramaBox: its own "LTX-2 Community License" (see the model card).
- OmniVoice, Gemma, Whisper, wav2vec2: see each model card.

## Folder layout

```
Hush/
  harness/            the app: server.py, static/, scripts/ (checks), run.sh
  Qwen3TTS/           worker.py for Qwen3-TTS and Whisper (port 7863)
  DreamBox/           worker.py for DramaBox and Gemma (port 7862)
    repo/             clone of resemble-ai/DramaBox      (you add this)
    model/            ResembleAI/Dramabox weights        (you add this)
    gemma-3-12b-it/   Gemma weights                      (you add this)
  OmniVoice/
    repo/             clone of k2-fsa/OmniVoice          (you add this)
    model/            k2-fsa/OmniVoice weights           (you add this)
  setup/              pinned package lists and the DramaBox patch
  worker_guard.py     request guards shared by both workers (path allow-list, Host and Origin checks)
  Hush.command        start (double-click)
  Stop Hush.command   stop
```

## Setup

```bash
git clone https://github.com/flyingsriracha/hush.git Hush && cd Hush

# 1. The app and OmniVoice share one environment
git clone https://github.com/k2-fsa/OmniVoice OmniVoice/repo
hf download k2-fsa/OmniVoice --local-dir OmniVoice/model
uv venv harness/.venv --python 3.14
(cd harness && uv pip install --python .venv/bin/python -r ../setup/requirements-harness.txt)

# 2. Qwen3-TTS worker (weights download on first use)
uv venv Qwen3TTS/.venv --python 3.14
uv pip install --python Qwen3TTS/.venv/bin/python -r setup/requirements-qwen3tts.txt

# 3. Optional: DramaBox and the AI director
git clone https://github.com/resemble-ai/DramaBox DreamBox/repo
git -C DreamBox/repo checkout b612085
git -C DreamBox/repo apply ../../setup/patches/dramabox-mps.patch
hf download ResembleAI/Dramabox --local-dir DreamBox/model
hf download unsloth/gemma-3-12b-it --local-dir DreamBox/gemma-3-12b-it
uv venv DreamBox/.venv --python 3.14
uv pip install --python DreamBox/.venv/bin/python -r setup/requirements-dreambox.txt
```

The patch makes DramaBox run on the Mac GPU (MPS) and adds a step-count override. It was made against DramaBox
commit `b612085`, which the checkout above pins.

## Run

Double-click `Hush.command`, or:

```bash
./harness/run.sh
```

Then open http://127.0.0.1:7860. The Qwen3-TTS worker starts on demand; DramaBox and Gemma load only when you ask
for them (Settings, Models). `Stop Hush.command` stops everything and frees the memory.

The voice library starts empty: create voices in Voices, Create voice. All data (database, voices, takes, exports)
lives in `harness/data/` and `harness/outputs/`, which are not tracked by git.

## Checks

```bash
cd harness && for s in scripts/check_*.py; do .venv/bin/python "$s" || echo "FAILED: $s"; done
```

`check_security.py` probes live servers: start Hush first (it starts the Qwen3-TTS worker). It also probes the
DramaBox worker when one is listening on port 7862. `HUSH_URL`, `QWEN3_URL` and `DRAMABOX_URL` point it at other
addresses.

## Security

Hush is a single-user local app. It listens on 127.0.0.1 only, rejects cross-site requests, and has no login. Do
not expose its ports to a network.

## Credits

Built on [OmniVoice](https://github.com/k2-fsa/OmniVoice), [DramaBox](https://github.com/resemble-ai/DramaBox),
[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) via [mlx-audio](https://github.com/Blaizzy/mlx-audio), Gemma and
Whisper. Some features were inspired by [Voicebox](https://github.com/jamiepine/voicebox) (MIT); no code was copied.

## License

The Hush code is released under the [MIT License](LICENSE). The models it drives are not part of this repository
and keep their own licenses (see Model licenses above).
