# MP3 Transcriber

`transcribe_mp3.py` transcribes an MP3 file and writes a Markdown transcript.

## Features

- 30-second timestamp sections by default.
- Backends:
  - `openai` (API-based)
  - `mlx-whisper` (Apple Silicon local inference)
  - `faster-whisper` (local inference)
- Optional speaker diarization via `pyannote.audio`.
- Structured logging with configurable log level.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Optional backend installs:

```bash
pip install mlx-whisper
pip install faster-whisper
pip install pyannote.audio
```

## Usage

Default (auto backend selection):

```bash
python3 transcribe_mp3.py input.mp3
```

OpenAI backend:

```bash
export OPENAI_API_KEY="your_key"
python3 transcribe_mp3.py input.mp3 --backend openai --model gpt-4o-mini-transcribe
```

MLX backend:

```bash
python3 transcribe_mp3.py input.mp3 --backend mlx-whisper --mlx-model mlx-community/whisper-tiny
```

Faster-Whisper backend:

```bash
python3 transcribe_mp3.py input.mp3 --backend faster-whisper --whisper-model small.en
```

With diarization (best-effort):

```bash
export HUGGINGFACE_TOKEN="your_hf_token"
python3 transcribe_mp3.py input.mp3 --diarize
```

Useful options:

- `--output out.md`
- `--interval 30`
- `--language en`
- `--log-level DEBUG`

Recommended output location:

```bash
mkdir -p artifacts/transcripts
python3 transcribe_mp3.py input.mp3 --output artifacts/transcripts/input.md
```

## Backend Selection (`--backend auto`)

`auto` selects in this order:

1. `openai` if `OPENAI_API_KEY` is set and `openai` is installed
2. `mlx-whisper` if installed
3. `faster-whisper` if installed

## Tests

Run unit tests:

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```
