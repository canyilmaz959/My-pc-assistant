"""Validate local Vosk speech recognition through the shared microphone queue.

Run from the repository root with ``python -m comp_assistant.stt_diagnostic
--locale en-US`` or ``--locale tr-TR``.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from threading import Event, Lock
import time
from typing import Protocol

from .config import Settings
from .lifecycle import RuntimeState
from .microphone import MicrophoneManager
from .runtime import AssistantRuntime
from .voice import AudioService, MockWakeWordDetector
from .vosk_recognizer import VoskReadiness, VoskSpeechRecognizer


class _MicrophoneManager(Protocol):
    sample_rate: int
    dropped_frames: int

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


class _DiagnosticOutput:
    def __init__(self, output: Callable[[str], None]) -> None:
        self._output = output
        self._lock = Lock()
        self._started_at: float | None = None

    def write(self, message: str) -> None:
        with self._lock:
            self._output(message)

    def begin_session(self) -> float:
        started_at = time.perf_counter()
        with self._lock:
            self._started_at = started_at
        return started_at

    def partial(self, text: str) -> None:
        with self._lock:
            started_at = self._started_at
            elapsed = time.perf_counter() - started_at if started_at is not None else 0.0
            self._output(f"PARTIAL (+{elapsed:.2f}s): {text}")

    def final(self, text: str) -> None:
        with self._lock:
            started_at = self._started_at
            elapsed = time.perf_counter() - started_at if started_at is not None else 0.0
            self._output(f"FINAL (+{elapsed:.2f}s): {text}")


class _DiagnosticRecognizer:
    """Print results and suppress them before AudioService can dispatch commands."""

    def __init__(self, recognizer: VoskSpeechRecognizer, output: _DiagnosticOutput) -> None:
        self.recognizer = recognizer
        self.output = output
        self.completed = Event()

    def open(self) -> None:
        self.recognizer.open()

    def recognize(self, stop_event: Event) -> None:
        self.completed.clear()
        try:
            result = self.recognizer.recognize(stop_event)
            if result:
                self.output.final(result)
            else:
                self.output.write("INFO: Recognition ended without a final transcript.")
        finally:
            self.completed.set()
        return None

    def close(self) -> None:
        self.recognizer.close()


class _SilentSynthesizer:
    def open(self) -> None:
        pass

    def speak(self, text: str, stop_event: Event) -> None:
        del text, stop_event

    def close(self) -> None:
        pass


def run_diagnostic(
    locale: str,
    settings: Settings | None = None,
    *,
    microphone_manager: _MicrophoneManager | None = None,
    vosk_module=None,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
) -> int:
    """Run repeated push-to-listen tests; return 0 on normal exit, 1 on failure."""
    diagnostic_output = _DiagnosticOutput(output)
    if locale not in {"en-US", "tr-TR"}:
        diagnostic_output.write(f"ERROR: Vosk STT is not configured for locale {locale!r}.")
        return 1

    selected_settings = settings or Settings.load()
    model_directory = selected_settings.vosk_model_directory_for_locale(locale)
    if model_directory is None:
        diagnostic_output.write(f"ERROR: No Vosk model is configured for {locale}.")
        return 1
    model_path = Path(model_directory).expanduser()
    diagnostic_output.write(f"Locale: {locale}")
    diagnostic_output.write(f"Model directory: {model_path}")
    if not model_path.is_dir():
        setting_name = (
            "vosk_english_model_directory" if locale == "en-US" else "vosk_model_directory"
        )
        diagnostic_output.write(
            f"UNAVAILABLE: model directory does not exist; check {setting_name}."
        )
        return 1

    microphone = microphone_manager
    if microphone is None:
        microphone = MicrophoneManager(
            sample_rate=selected_settings.sample_rate,
            channels=selected_settings.channels,
            block_size=selected_settings.block_size,
            input_device=selected_settings.input_device,
            dtype=selected_settings.dtype,
        )
    wake_detector = MockWakeWordDetector()
    recognizer = VoskSpeechRecognizer(
        microphone,
        model_path,
        sample_rate=selected_settings.sample_rate,
        dtype=selected_settings.dtype,
        channels=selected_settings.channels,
        vosk_module=vosk_module,
        on_partial_result=diagnostic_output.partial,
        locale=locale,
    )
    observed_recognizer = _DiagnosticRecognizer(recognizer, diagnostic_output)
    audio_service = AudioService(
        wake_detector,
        observed_recognizer,
        _SilentSynthesizer(),
    )
    runtime: AssistantRuntime | None = None
    initialization_reported = False
    status = 0

    try:
        runtime = AssistantRuntime(
            command_wait_seconds=1,
            audio_service=audio_service,
            microphone_manager=microphone,
        )
        diagnostic_output.write("Ready. Press Enter to listen; press Ctrl+C to exit.")
        while True:
            try:
                input_fn("Listen > ")
            except EOFError:
                diagnostic_output.write("Input ended; stopping diagnostic.")
                break

            started_at = diagnostic_output.begin_session()
            wake_detector.trigger()
            while not observed_recognizer.completed.is_set():
                readiness = recognizer.readiness
                if readiness is VoskReadiness.READY and not initialization_reported:
                    diagnostic_output.write(
                        f"READY: model and recognizer initialized in "
                        f"{time.perf_counter() - started_at:.2f}s."
                    )
                    initialization_reported = True
                elif readiness is VoskReadiness.UNAVAILABLE:
                    detail = recognizer.last_error or "model is unavailable"
                    diagnostic_output.write(f"UNAVAILABLE: {detail}")
                    status = 1
                    return status

                if runtime.microphone_error:
                    diagnostic_output.write(f"MICROPHONE ERROR: {runtime.microphone_error}")
                    status = 1
                    return status
                if runtime.state is RuntimeState.STOPPED:
                    detail = recognizer.last_error or "audio worker stopped unexpectedly"
                    diagnostic_output.write(f"ERROR: {detail}")
                    status = 1
                    return status
                time.sleep(0.05)

            if recognizer.readiness is VoskReadiness.READY and not initialization_reported:
                diagnostic_output.write(
                    f"READY: model and recognizer initialized in "
                    f"{time.perf_counter() - started_at:.2f}s."
                )
                initialization_reported = True
            elif recognizer.readiness is VoskReadiness.UNAVAILABLE:
                detail = recognizer.last_error or "model is unavailable"
                diagnostic_output.write(f"UNAVAILABLE: {detail}")
                status = 1
                return status

            if runtime.microphone_error:
                diagnostic_output.write(f"MICROPHONE ERROR: {runtime.microphone_error}")
                status = 1
                return status
            while runtime.state is RuntimeState.ACTIVE:
                if runtime.microphone_error:
                    diagnostic_output.write(f"MICROPHONE ERROR: {runtime.microphone_error}")
                    status = 1
                    return status
                time.sleep(0.01)
            if runtime.state is RuntimeState.STOPPED:
                detail = recognizer.last_error or "audio worker stopped unexpectedly"
                diagnostic_output.write(f"ERROR: {detail}")
                status = 1
                return status
    except KeyboardInterrupt:
        diagnostic_output.write("Interrupted; stopping diagnostic.")
        status = 130
    except Exception as error:
        diagnostic_output.write(f"ERROR: {type(error).__name__}: {error}")
        status = 1
    finally:
        if runtime is not None:
            try:
                runtime.shutdown()
            except Exception as error:
                diagnostic_output.write(f"SHUTDOWN ERROR: {type(error).__name__}: {error}")
                status = 1
        else:
            try:
                microphone.close()
            except Exception as error:
                diagnostic_output.write(f"SHUTDOWN ERROR: {type(error).__name__}: {error}")
                status = 1
        diagnostic_output.write("Diagnostic resources released.")

    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate local Vosk speech recognition through Comp's microphone queue."
    )
    parser.add_argument(
        "--locale",
        required=True,
        choices=("en-US", "tr-TR"),
        help="Explicit recognition locale; no language fallback is performed.",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        help="Optional settings JSON path (defaults to the normal Comp settings file).",
    )
    args = parser.parse_args(argv)
    settings = Settings.load(args.settings) if args.settings is not None else Settings.load()
    return run_diagnostic(args.locale, settings=settings)


if __name__ == "__main__":
    raise SystemExit(main())
