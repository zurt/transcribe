import tempfile
import unittest
from pathlib import Path

import transcribe_mp3
from transcribe_mp3 import DiarizationTurn, Segment


class FormatTimestampTests(unittest.TestCase):
    def test_format_ts_minutes(self) -> None:
        self.assertEqual(transcribe_mp3.format_ts(65), "01:05")

    def test_format_ts_hours(self) -> None:
        self.assertEqual(transcribe_mp3.format_ts(3661), "01:01:01")


class BackendResolutionTests(unittest.TestCase):
    def test_auto_prefers_openai_when_key_and_module_available(self) -> None:
        def module_exists(name: str) -> bool:
            return name in {"openai", "mlx_whisper", "faster_whisper"}

        backend = transcribe_mp3.resolve_backend(
            requested_backend="auto",
            has_openai_key=True,
            module_exists=module_exists,
        )
        self.assertEqual(backend, "openai")

    def test_auto_falls_back_to_mlx(self) -> None:
        def module_exists(name: str) -> bool:
            return name == "mlx_whisper"

        backend = transcribe_mp3.resolve_backend(
            requested_backend="auto",
            has_openai_key=False,
            module_exists=module_exists,
        )
        self.assertEqual(backend, "mlx-whisper")

    def test_auto_falls_back_to_faster_whisper(self) -> None:
        def module_exists(name: str) -> bool:
            return name == "faster_whisper"

        backend = transcribe_mp3.resolve_backend(
            requested_backend="auto",
            has_openai_key=False,
            module_exists=module_exists,
        )
        self.assertEqual(backend, "faster-whisper")

    def test_explicit_openai_requires_key(self) -> None:
        with self.assertRaises(RuntimeError):
            transcribe_mp3.resolve_backend(
                requested_backend="openai",
                has_openai_key=False,
                module_exists=lambda _: True,
            )


class SpeakerAssignmentTests(unittest.TestCase):
    def test_assign_speakers_by_max_overlap(self) -> None:
        segments = [
            Segment(start=0.0, end=5.0, text="A"),
            Segment(start=5.0, end=10.0, text="B"),
        ]
        turns = [
            DiarizationTurn(start=0.0, end=4.0, speaker="X"),
            DiarizationTurn(start=4.0, end=10.0, speaker="Y"),
        ]
        transcribe_mp3.assign_speakers(segments, turns)
        self.assertEqual(segments[0].speaker, "Speaker 1")
        self.assertEqual(segments[1].speaker, "Speaker 2")


class MarkdownOutputTests(unittest.TestCase):
    def test_build_markdown_groups_by_interval(self) -> None:
        segments = [
            Segment(start=1.2, end=2.0, text="Hello", speaker="Speaker 1"),
            Segment(start=31.0, end=33.0, text="World", speaker=None),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.md"
            text = transcribe_mp3.build_markdown(
                input_mp3=Path("sample.mp3"),
                output_md=out,
                backend="mlx-whisper",
                model="mlx-community/whisper-tiny",
                segments=segments,
                interval=30,
                diarization_status="enabled",
            )

            self.assertIn("## 00:00", text)
            self.assertIn("## 00:30", text)
            self.assertIn("**Speaker 1:** Hello", text)
            self.assertIn("- [00:31 - 00:33] World", text)
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
