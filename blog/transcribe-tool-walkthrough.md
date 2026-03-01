# From MP3 To Readable Notes: Building a Practical Transcript Tool in Python

If you record interviews, podcasts, calls, or voice memos, one thing matters more than anything else: turning audio into something you can actually scan.

This project does exactly that:

- Takes an MP3 input
- Transcribes it with a selectable backend
- Writes clean Markdown output
- Inserts timestamp sections every 30 seconds
- Attempts speaker identification when available

It is designed to be practical first: run it from the terminal, get a file you can read, edit, and commit.

## Why this tool exists

Raw transcript output is often hard to use in real workflows. Huge plain text blobs are painful to navigate, and many tools produce formats that do not fit lightweight note-taking or version control.

This script focuses on:

- Terminal-first usage
- Human-readable Markdown
- Predictable structure with time buckets
- Flexible backend support (cloud and local)
- Safe fallbacks when optional features are unavailable

## Quick usage

```bash
python3 transcribe_mp3.py input.mp3
```

You can also choose a backend explicitly:

```bash
python3 transcribe_mp3.py input.mp3 --backend mlx-whisper
python3 transcribe_mp3.py input.mp3 --backend faster-whisper
python3 transcribe_mp3.py input.mp3 --backend openai
```

## Code walkthrough: highlights

The script is a single CLI file: [transcribe_mp3.py](/Users/kurt/Library/Mobile Documents/com~apple~CloudDocs/dev/transcribe/transcribe_mp3.py).

### 1) Backend auto-selection with clear fallback rules

`resolve_backend(...)` decides which engine to use:

1. `openai` (if key + package are available)
2. `mlx-whisper` (if installed)
3. `faster-whisper` (if installed)

This gives a predictable “just work” behavior on machines with different capabilities, while still allowing full manual control via `--backend`.

### 2) Multiple transcription engines behind one output shape

Each backend converts its native response into a shared `Segment` dataclass:

- `transcribe_with_openai(...)`
- `transcribe_with_mlx_whisper(...)`
- `transcribe_with_faster_whisper(...)`

Because they all return `List[Segment]`, the rest of the pipeline (speaker assignment and Markdown rendering) stays backend-agnostic.

### 3) Best-effort speaker labeling without hard failure

When diarization is enabled, the tool tries `pyannote`:

- `diarize_with_pyannote(...)` returns speaker time turns
- `assign_speakers(...)` maps each transcript segment to the speaker with highest overlap

If diarization is missing or not configured, transcription still succeeds and records that diarization was unavailable. This keeps the CLI reliable in mixed environments.

### 4) Readable transcript structure by time buckets

`build_markdown(...)` groups segments into fixed intervals (default 30 seconds).  
That means you can jump through a long transcript quickly and see context without scrubbing audio.

Output structure includes:

- Source metadata
- Backend/model used
- Interval size
- Speaker identification status
- Timestamped bullet items per section

### 5) Logging that helps in real runs

`configure_logging(...)` adds structured logs with configurable verbosity:

```bash
python3 transcribe_mp3.py input.mp3 --log-level DEBUG
```

During long transcriptions this matters: you can see which backend was selected, when diarization was attempted, and where output was written.

### 6) Tests for behavior that should not regress

The unit tests in [test_transcribe_mp3.py](/Users/kurt/Library/Mobile Documents/com~apple~CloudDocs/dev/transcribe/tests/test_transcribe_mp3.py) cover:

- Timestamp formatting
- Backend resolution behavior
- Speaker assignment overlap logic
- Markdown interval grouping

That gives confidence to keep iterating on features without silently breaking output quality.

## Final thoughts

This is intentionally not an over-engineered framework. It is a focused tool for one job: convert MP3 audio into maintainable Markdown transcripts with sensible defaults and production-friendly behavior.

If you want to extend it next, good candidates are:

- Per-word timestamps
- Alternative output formats (SRT/VTT)
- Better named-speaker mapping from user-provided hints
