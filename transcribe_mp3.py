#!/usr/bin/env python3
"""
Transcribe an MP3 file to Markdown with 30-second timestamp sections.

Features:
- OpenAI speech-to-text transcription (segment timestamps).
- MLX Whisper transcription for Apple Silicon.
- Faster-Whisper local transcription.
- Optional speaker diarization via pyannote (if installed and configured).
- Markdown output grouped into fixed timestamp intervals.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

LOGGER = logging.getLogger("transcribe_mp3")


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: Optional[str] = None


@dataclass
class DiarizationTurn:
    start: float
    end: float
    speaker: str


def module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
    )


def format_ts(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def resolve_backend(
    requested_backend: str,
    has_openai_key: bool,
    module_exists: Callable[[str], bool] = module_available,
) -> str:
    if requested_backend == "openai":
        if not has_openai_key:
            raise RuntimeError("Backend 'openai' requested but OPENAI_API_KEY is not set.")
        if not module_exists("openai"):
            raise RuntimeError("Backend 'openai' requested but package 'openai' is not installed.")
        return "openai"

    if requested_backend == "mlx-whisper":
        if not module_exists("mlx_whisper"):
            raise RuntimeError(
                "Backend 'mlx-whisper' requested but package 'mlx-whisper' is not installed."
            )
        return "mlx-whisper"

    if requested_backend == "faster-whisper":
        if not module_exists("faster_whisper"):
            raise RuntimeError(
                "Backend 'faster-whisper' requested but package 'faster-whisper' is not installed."
            )
        return "faster-whisper"

    # auto backend
    if has_openai_key and module_exists("openai"):
        return "openai"
    if module_exists("mlx_whisper"):
        return "mlx-whisper"
    if module_exists("faster_whisper"):
        return "faster-whisper"

    raise RuntimeError(
        "No available transcription backend found. Install one of: openai, mlx-whisper, faster-whisper."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe an MP3 file and write Markdown output."
    )
    parser.add_argument("input_mp3", type=Path, help="Path to input .mp3 file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Path to output .md file (default: same name as input)",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini-transcribe",
        help="OpenAI transcription model (used when backend is openai)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "openai", "mlx-whisper", "faster-whisper"],
        default="auto",
        help="Transcription backend: auto/openai/mlx-whisper/faster-whisper (default: auto)",
    )
    parser.add_argument(
        "--mlx-model",
        default="mlx-community/whisper-tiny",
        help="MLX Whisper model repo/name (default: mlx-community/whisper-tiny)",
    )
    parser.add_argument(
        "--whisper-model",
        default="small.en",
        help="Local faster-whisper model size/name (default: small.en)",
    )
    parser.add_argument(
        "--faster-whisper-device",
        default="cpu",
        help="faster-whisper device (default: cpu)",
    )
    parser.add_argument(
        "--faster-whisper-compute-type",
        default="int8",
        help="faster-whisper compute type (default: int8)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language hint (e.g. 'en')",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Timestamp section interval in seconds (default: 30)",
    )
    parser.add_argument(
        "--diarize",
        dest="diarize",
        action="store_true",
        help="Attempt speaker diarization via pyannote (default behavior)",
    )
    parser.add_argument(
        "--no-diarize",
        dest="diarize",
        action="store_false",
        help="Disable speaker diarization attempt",
    )
    parser.add_argument(
        "--hf-token",
        default=os.getenv("HUGGINGFACE_TOKEN"),
        help="Hugging Face token for pyannote diarization (or HUGGINGFACE_TOKEN env var)",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Optional minimum speaker count for diarization",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Optional maximum speaker count for diarization",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity (default: INFO)",
    )
    parser.set_defaults(diarize=True)
    return parser.parse_args()


def transcribe_with_openai(input_mp3: Path, model: str, language: Optional[str]) -> List[Segment]:
    try:
        from openai import NOT_GIVEN, OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: openai. Install with `pip install openai`."
        ) from exc

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=api_key)
    language_arg = language if language else NOT_GIVEN

    with input_mp3.open("rb") as audio_file:
        result = client.audio.transcriptions.create(
            model=model,
            file=audio_file,
            response_format="verbose_json",
            timestamp_granularities=["segment"],
            language=language_arg,
        )

    segments: List[Segment] = []
    for seg in getattr(result, "segments", []) or []:
        text = (getattr(seg, "text", "") or "").strip().replace("\n", " ")
        if not text:
            continue
        segments.append(
            Segment(
                start=float(getattr(seg, "start", 0.0) or 0.0),
                end=float(getattr(seg, "end", 0.0) or 0.0),
                text=text,
            )
        )

    if not segments and getattr(result, "text", None):
        # Fallback if segments are unavailable.
        segments.append(
            Segment(
                start=0.0,
                end=0.0,
                text=str(result.text).strip().replace("\n", " "),
            )
        )
    return segments


def transcribe_with_faster_whisper(
    input_mp3: Path,
    model_name: str,
    language: Optional[str],
    device: str,
    compute_type: str,
) -> List[Segment]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: faster-whisper. Install with `pip install faster-whisper`."
        ) from exc

    whisper_model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments_iter, _ = whisper_model.transcribe(
        str(input_mp3),
        language=language,
        vad_filter=True,
    )

    segments: List[Segment] = []
    for seg in segments_iter:
        text = (getattr(seg, "text", "") or "").strip().replace("\n", " ")
        if not text:
            continue
        segments.append(
            Segment(
                start=float(getattr(seg, "start", 0.0) or 0.0),
                end=float(getattr(seg, "end", 0.0) or 0.0),
                text=text,
            )
        )
    return segments


def transcribe_with_mlx_whisper(
    input_mp3: Path,
    model_name: str,
    language: Optional[str],
) -> List[Segment]:
    try:
        from mlx_whisper import transcribe
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: mlx-whisper. Install with `pip install mlx-whisper`."
        ) from exc

    result = transcribe(
        str(input_mp3),
        path_or_hf_repo=model_name,
        language=language,
        word_timestamps=False,
        verbose=False,
    )

    raw_segments = result.get("segments", []) if isinstance(result, dict) else []
    segments: List[Segment] = []
    for seg in raw_segments:
        try:
            start = float(seg.get("start", 0.0) or 0.0)
            end = float(seg.get("end", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        text = str(seg.get("text", "") or "").strip().replace("\n", " ")
        if not text:
            continue
        segments.append(Segment(start=start, end=end, text=text))
    return segments


def diarize_with_pyannote(
    input_mp3: Path,
    hf_token: Optional[str],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
) -> List[DiarizationTurn]:
    if not hf_token:
        raise RuntimeError(
            "Diarization requested but no Hugging Face token provided. "
            "Set HUGGINGFACE_TOKEN or pass --hf-token."
        )

    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Diarization requested but pyannote.audio is not installed. "
            "Install with `pip install pyannote.audio`."
        ) from exc

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )
    diarization = pipeline(
        str(input_mp3),
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    turns: List[DiarizationTurn] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append(
            DiarizationTurn(
                start=float(turn.start),
                end=float(turn.end),
                speaker=str(speaker),
            )
        )
    return turns


def overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_speakers(segments: List[Segment], turns: List[DiarizationTurn]) -> None:
    if not segments or not turns:
        return

    label_map: Dict[str, str] = {}
    next_id = 1

    for seg in segments:
        scores: Dict[str, float] = defaultdict(float)
        for turn in turns:
            ov = overlap(seg.start, seg.end, turn.start, turn.end)
            if ov > 0:
                scores[turn.speaker] += ov
        if not scores:
            continue

        winner = max(scores, key=scores.get)
        if winner not in label_map:
            label_map[winner] = f"Speaker {next_id}"
            next_id += 1
        seg.speaker = label_map[winner]


def build_markdown(
    input_mp3: Path,
    output_md: Path,
    backend: str,
    model: str,
    segments: List[Segment],
    interval: int,
    diarization_status: str,
) -> str:
    last_end = max((s.end for s in segments), default=0.0)
    last_bucket = int(math.floor(last_end / interval) * interval) if interval > 0 else 0

    buckets: Dict[int, List[Segment]] = defaultdict(list)
    for seg in segments:
        bucket = int(seg.start // interval) * interval if interval > 0 else 0
        buckets[bucket].append(seg)

    lines: List[str] = []
    lines.append(f"# Transcript: {input_mp3.name}")
    lines.append("")
    lines.append(f"- Source: `{input_mp3}`")
    lines.append(f"- Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- Backend: `{backend}`")
    lines.append(f"- Model: `{model}`")
    lines.append(f"- Timestamp interval: {interval} seconds")
    lines.append(f"- Speaker identification: {diarization_status}")
    lines.append("")

    if not segments:
        lines.append("_No transcript text was returned._")
    else:
        for bucket_start in range(0, last_bucket + interval, interval):
            lines.append(f"## {format_ts(bucket_start)}")
            bucket_segments = buckets.get(bucket_start, [])
            if not bucket_segments:
                lines.append("_No speech detected in this interval._")
                lines.append("")
                continue

            for seg in bucket_segments:
                speaker_prefix = f"**{seg.speaker}:** " if seg.speaker else ""
                lines.append(
                    f"- [{format_ts(seg.start)} - {format_ts(seg.end)}] {speaker_prefix}{seg.text}"
                )
            lines.append("")

    text = "\n".join(lines).rstrip() + "\n"
    output_md.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)

    input_mp3 = args.input_mp3.expanduser().resolve()
    if not input_mp3.exists():
        LOGGER.error("Input file does not exist: %s", input_mp3)
        return 1
    if input_mp3.suffix.lower() != ".mp3":
        LOGGER.error("Input file must be an .mp3")
        return 1

    output_md = args.output.expanduser().resolve() if args.output else input_mp3.with_suffix(".md")
    if args.interval <= 0:
        LOGGER.error("--interval must be > 0")
        return 1

    has_openai_key = bool(os.getenv("OPENAI_API_KEY"))
    try:
        backend = resolve_backend(args.backend, has_openai_key=has_openai_key)
    except Exception as exc:
        LOGGER.error("Backend resolution failed: %s", exc)
        return 1

    LOGGER.info("Starting transcription")
    LOGGER.info("Input: %s", input_mp3)
    LOGGER.info("Output: %s", output_md)
    LOGGER.info("Requested backend: %s | Resolved backend: %s", args.backend, backend)

    try:
        if backend == "openai":
            segments = transcribe_with_openai(
                input_mp3=input_mp3,
                model=args.model,
                language=args.language,
            )
            used_model = args.model
        elif backend == "mlx-whisper":
            segments = transcribe_with_mlx_whisper(
                input_mp3=input_mp3,
                model_name=args.mlx_model,
                language=args.language,
            )
            used_model = args.mlx_model
        else:
            segments = transcribe_with_faster_whisper(
                input_mp3=input_mp3,
                model_name=args.whisper_model,
                language=args.language,
                device=args.faster_whisper_device,
                compute_type=args.faster_whisper_compute_type,
            )
            used_model = (
                f"{args.whisper_model}"
                f" (device={args.faster_whisper_device}, compute={args.faster_whisper_compute_type})"
            )
    except Exception as exc:  # pragma: no cover - CLI error path
        LOGGER.error("Transcription failed: %s", exc)
        return 1

    LOGGER.info("Transcription completed with %d segments", len(segments))

    diarization_status = "not requested"
    if args.diarize:
        try:
            turns = diarize_with_pyannote(
                input_mp3=input_mp3,
                hf_token=args.hf_token,
                min_speakers=args.min_speakers,
                max_speakers=args.max_speakers,
            )
            assign_speakers(segments, turns)
            diarization_status = "enabled"
            LOGGER.info("Speaker diarization enabled with %d diarization turns", len(turns))
        except Exception as exc:
            diarization_status = f"requested, but unavailable ({exc})"
            LOGGER.warning("Speaker diarization unavailable: %s", exc)

    build_markdown(
        input_mp3=input_mp3,
        output_md=output_md,
        backend=backend,
        model=used_model,
        segments=segments,
        interval=args.interval,
        diarization_status=diarization_status,
    )
    LOGGER.info("Wrote transcript: %s", output_md)
    print(f"Wrote transcript: {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
