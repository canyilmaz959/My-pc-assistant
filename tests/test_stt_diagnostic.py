from __future__ import annotations

from collections import deque
from pathlib import Path
from queue import Empty, Queue
import struct
import tempfile
from threading import Event, Thread, enumerate as enumerate_threads
import time
import unittest

from comp_assistant.config import Settings
from comp_assistant.microphone import AudioChunk
from comp_assistant.stt_diagnostic import run_diagnostic
from comp_assistant.vosk_recognizer import (
    VoskModelError,
    VoskReadiness,
    VoskSpeechRecognizer,
)


class FakeMicrophone:
    sample_rate = 16_000

    def __init__(self) -> None:
        self.frames: Queue[AudioChunk] = Queue()
        self.dropped_frames = 0
        self.is_capturing = False
        self.start_count = 0
        self.close_count = 0

    def start(self) -> None:
        self.is_capturing = True
        self.start_count += 1

    def stop(self) -> None:
        self.is_capturing = False
        while True:
            try:
                self.frames.get_nowait()
            except Empty:
                return

    def close(self) -> None:
        self.stop()
        self.close_count += 1

    def read_frame(self, timeout: float | None = None) -> AudioChunk:
        try:
            return self.frames.get(timeout=timeout)
        except Empty as error:
            raise TimeoutError from error

    def submit_frame(self) -> None:
        self.frames.put(AudioChunk(struct.pack("<hh", 100, -100), 2))


class FakeKaldiRecognizer:
    def __init__(self, accepted: deque[bool]) -> None:
        self.accepted = accepted

    def AcceptWaveform(self, _audio: bytes) -> bool:
        return self.accepted.popleft() if self.accepted else True

    def PartialResult(self) -> str:
        return '{"partial": "hello"}'

    def Result(self) -> str:
        return '{"text": "hello comp"}'

    def FinalResult(self) -> str:
        return '{"text": "hello comp"}'


class FakeVosk:
    def __init__(self, model_error: Exception | None = None) -> None:
        self.paths: list[str] = []
        self.model_error = model_error

    def Model(self, path: str) -> object:
        self.paths.append(path)
        if self.model_error is not None:
            raise self.model_error
        return object()

    def KaldiRecognizer(self, _model: object, _sample_rate: int) -> FakeKaldiRecognizer:
        return FakeKaldiRecognizer(deque((False, True)))


class DiagnosticInput:
    def __init__(self, microphone: FakeMicrophone, *, interrupt_after_result: bool = True):
        self.microphone = microphone
        self.calls = 0
        self.feeder: Thread | None = None
        self.interrupt_after_result = interrupt_after_result

    def __call__(self, _prompt: str) -> str:
        self.calls += 1
        if self.calls > 1:
            if self.interrupt_after_result:
                raise KeyboardInterrupt
            raise EOFError

        def feed_audio() -> None:
            deadline = time.monotonic() + 2
            while not self.microphone.is_capturing and time.monotonic() < deadline:
                time.sleep(0.005)
            if not self.microphone.is_capturing:
                return
            self.microphone.submit_frame()
            self.microphone.submit_frame()

        self.feeder = Thread(target=feed_audio)
        self.feeder.start()
        return ""


class VoskReadinessTests(unittest.TestCase):
    def test_readiness_transitions_from_missing_to_ready_and_back(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model"
            microphone = FakeMicrophone()
            recognizer = VoskSpeechRecognizer(
                microphone,
                model_path,
                vosk_module=FakeVosk(),
            )
            self.assertIs(recognizer.readiness, VoskReadiness.UNAVAILABLE)

            model_path.mkdir()
            self.assertIs(recognizer.readiness, VoskReadiness.NOT_INITIALIZED)
            recognizer.open()
            microphone.submit_frame()
            microphone.submit_frame()
            self.assertEqual(recognizer.recognize(Event()), "hello comp")
            self.assertIs(recognizer.readiness, VoskReadiness.READY)
            self.assertTrue(recognizer.is_available)

            recognizer.close()
            self.assertIs(recognizer.readiness, VoskReadiness.NOT_INITIALIZED)
            self.assertFalse(recognizer.is_available)

    def test_invalid_model_initialization_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model"
            model_path.mkdir()
            recognizer = VoskSpeechRecognizer(
                FakeMicrophone(),
                model_path,
                vosk_module=FakeVosk(RuntimeError("invalid model")),
            )
            recognizer.open()

            with self.assertRaises(VoskModelError):
                recognizer.recognize(Event())
            self.assertIs(recognizer.readiness, VoskReadiness.UNAVAILABLE)
            self.assertIn("invalid model", recognizer.last_error or "")

    def test_unsupported_vosk_locale_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model"
            model_path.mkdir()
            vosk = FakeVosk()
            recognizer = VoskSpeechRecognizer(
                FakeMicrophone(),
                model_path,
                vosk_module=vosk,
                locale="de-DE",
            )
            recognizer.open()

            with self.assertRaisesRegex(VoskModelError, "not configured"):
                recognizer.recognize(Event())
            self.assertIs(recognizer.readiness, VoskReadiness.UNAVAILABLE)
            self.assertEqual(vosk.paths, [])


class SttDiagnosticTests(unittest.TestCase):
    def test_explicit_locale_uses_its_configured_model_and_shared_queue(self) -> None:
        for locale in ("en-US", "tr-TR"):
            with self.subTest(locale=locale), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                english_model = root / "english"
                turkish_model = root / "turkish"
                english_model.mkdir()
                turkish_model.mkdir()
                settings = Settings(
                    vosk_english_model_directory=str(english_model),
                    vosk_model_directory=str(turkish_model),
                    stt_language="tr-TR",
                )
                microphone = FakeMicrophone()
                input_fn = DiagnosticInput(microphone)
                vosk = FakeVosk()
                output: list[str] = []

                result = run_diagnostic(
                    locale,
                    settings,
                    microphone_manager=microphone,
                    vosk_module=vosk,
                    input_fn=input_fn,
                    output=output.append,
                )
                if input_fn.feeder is not None:
                    input_fn.feeder.join(timeout=1)

                selected_model = english_model if locale == "en-US" else turkish_model
                self.assertEqual(vosk.paths, [str(selected_model)])
                self.assertIn("PARTIAL", "\n".join(output))
                self.assertIn("FINAL", "\n".join(output))
                self.assertIn("initialized in", "\n".join(output))
                self.assertEqual(microphone.start_count, 1)
                self.assertGreaterEqual(microphone.close_count, 1)
                self.assertFalse(
                    any(
                        thread.name == "CompAssistantAudio" and thread.is_alive()
                        for thread in enumerate_threads()
                    )
                )
                self.assertEqual(result, 130)

    def test_missing_english_model_does_not_use_existing_turkish_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            turkish_model = root / "turkish"
            turkish_model.mkdir()
            settings = Settings(
                vosk_english_model_directory=str(root / "missing-english"),
                vosk_model_directory=str(turkish_model),
            )
            microphone = FakeMicrophone()
            vosk = FakeVosk()
            output: list[str] = []

            result = run_diagnostic(
                "en-US",
                settings,
                microphone_manager=microphone,
                vosk_module=vosk,
                output=output.append,
            )

            self.assertEqual(result, 1)
            self.assertEqual(vosk.paths, [])
            self.assertEqual(microphone.start_count, 0)
            self.assertTrue(any("UNAVAILABLE" in line for line in output))

    def test_invalid_model_reports_error_and_releases_worker_and_microphone(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model"
            model_path.mkdir()
            settings = Settings(vosk_english_model_directory=str(model_path))
            microphone = FakeMicrophone()
            input_fn = DiagnosticInput(microphone)
            output: list[str] = []

            result = run_diagnostic(
                "en-US",
                settings,
                microphone_manager=microphone,
                vosk_module=FakeVosk(RuntimeError("bad model contents")),
                input_fn=input_fn,
                output=output.append,
            )
            if input_fn.feeder is not None:
                input_fn.feeder.join(timeout=1)

            self.assertEqual(result, 1)
            self.assertTrue(any("UNAVAILABLE" in line for line in output))
            self.assertGreaterEqual(microphone.close_count, 1)
            self.assertFalse(microphone.is_capturing)


if __name__ == "__main__":
    unittest.main()
