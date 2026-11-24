"""Queued Windows SAPI5 speech synthesis and playback."""
from __future__ import annotations

from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
import logging
from typing import Any

from .languages import LANGUAGES, get_language, validate_locale

logger = logging.getLogger(__name__)
_QUEUE_CAPACITY = 8
_MAX_UTTERANCE_CHARS = 700
_SVSF_ASYNC = 1
_SVSF_PURGE_BEFORE_SPEAK = 2
_SVSF_IS_NOT_XML = 16


@dataclass(frozen=True)
class VoiceInfo:
    display_name: str
    language: str
    lcid: int
    voice_id: str
    gender: str | None = None
    age: str | None = None
    vendor: str | None = None


@dataclass
class _SpeechJob:
    text: str
    stop_event: Event
    finished: Event
    cancelled: Event


class SapiSpeechSynthesizer:
    """SAPI5 implementation of the existing speech synthesizer protocol.

    COM objects are initialized and used only on the dedicated audio worker
    thread. Speech jobs are serialized by the existing bounded queue.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        language: str = "en-US",
        voice_id: str | None = None,
        rate: int = 180,
        volume: float = 1.0,
        com_api: Any | None = None,
    ) -> None:
        if not 80 <= rate <= 350:
            raise ValueError("Speech rate must be between 80 and 350")
        if not 0.0 <= volume <= 1.0:
            raise ValueError("Speech volume must be between 0 and 1")
        self.enabled = enabled
        self.language = validate_locale(language)
        self.voice_id = voice_id
        self.rate = rate
        self.volume = volume
        self._com_api = com_api
        self._lock = Lock()
        self._queue: Queue[_SpeechJob | None] = Queue(maxsize=_QUEUE_CAPACITY)
        self._worker: Thread | None = None
        self._voice: Any | None = None
        self._current_job: _SpeechJob | None = None
        self._ready = Event()
        self._shutdown = Event()
        self._opened = False
        self._error: str | None = None
        self._available_voices: tuple[tuple[str, str], ...] = ()
        self._voice_details: tuple[VoiceInfo, ...] = ()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._opened

    @property
    def worker_alive(self) -> bool:
        with self._lock:
            return self._worker is not None and self._worker.is_alive()

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def available_voices(self) -> tuple[tuple[str, str], ...]:
        with self._lock:
            return self._available_voices

    @property
    def voice_details(self) -> tuple[VoiceInfo, ...]:
        with self._lock:
            return self._voice_details

    def open(self) -> None:
        with self._lock:
            if self._opened:
                return
            self._opened = True
            self._error = None
            self._ready = Event()
            self._shutdown = Event()
            if not self.enabled:
                self._ready.set()
                return
            worker = Thread(
                target=self._worker_main,
                name="CompAssistantSapiSpeech",
                daemon=False,
            )
            self._worker = worker
            try:
                worker.start()
            except Exception:
                self._worker = None
                self._opened = False
                raise

    def speak(self, text: str, stop_event: Event) -> None:
        text = text.strip()
        if not self.enabled or not text or stop_event.is_set():
            return
        if not self.is_open:
            logger.warning("Speech requested while SAPI5 synthesizer is closed")
            return
        if not self._ready.wait(timeout=8.0):
            self._set_error("Windows SAPI5 speech service did not initialize in time")
            return
        if self.last_error:
            return
        job = _SpeechJob(
            text=text,
            stop_event=stop_event,
            finished=Event(),
            cancelled=Event(),
        )
        try:
            self._queue.put_nowait(job)
        except Full:
            self._set_error("Speech output queue is full; response was not spoken")
            return
        while not job.finished.wait(timeout=0.05):
            if stop_event.is_set():
                job.cancelled.set()
                self.clear_queue()
        if stop_event.is_set():
            job.cancelled.set()

    def clear_queue(self) -> None:
        while True:
            try:
                job = self._queue.get_nowait()
            except Empty:
                return
            if job is not None:
                job.cancelled.set()
                job.finished.set()
            self._queue.task_done()

    def stop_playback(self) -> None:
        self.clear_queue()
        with self._lock:
            current = self._current_job
        if current is not None:
            current.cancelled.set()

    def close(self) -> None:
        with self._lock:
            if not self._opened:
                return
            self._opened = False
            worker = self._worker
            shutdown = self._shutdown
        self.stop_playback()
        shutdown.set()
        if worker is not None:
            try:
                self._queue.put_nowait(None)
            except Full:
                self.clear_queue()
                self._queue.put_nowait(None)
            worker.join()
        self.clear_queue()
        with self._lock:
            self._worker = None
            self._voice = None
            self._current_job = None

    def _set_error(self, message: str, error: Exception | None = None) -> None:
        with self._lock:
            self._error = message
        if error is None:
            logger.error("%s", message)
        else:
            logger.error("%s: %s", message, error, exc_info=error)

    def _load_com_api(self) -> Any:
        if self._com_api is not None:
            return self._com_api
        try:
            import comtypes
            from comtypes.client import CreateObject
        except ImportError as error:
            raise RuntimeError(
                "Windows SAPI5 için comtypes paketi eksik. "
                "requirements-tray.txt dosyasındaki bağımlılıkları kurun."
            ) from error
        return _ComApi(comtypes=comtypes, create_object=CreateObject)


    def _worker_main(self) -> None:
        try:
            api = self._load_com_api()
        except Exception as error:
            message = (
                str(error)
                if isinstance(error, RuntimeError)
                else "Windows SAPI5 COM provider could not be loaded."
            )
            self._set_error(message, error)
            self._ready.set()
            self._fail_pending_jobs()
            return
        try:
            api.comtypes.CoInitialize()
        except Exception as error:
            self._set_error("Windows COM worker başlatılamadı.", error)
            self._ready.set()
            self._fail_pending_jobs()
            return
        try:
            try:
                voice = api.create_object("SAPI.SpVoice", dynamic=True)
            except TypeError:
                voice = api.create_object("SAPI.SpVoice")
            with self._lock:
                self._voice = voice
            voices = tuple(voice.GetVoices())
            details = tuple(_voice_info(item) for item in voices)
            with self._lock:
                self._voice_details = details
                self._available_voices = tuple(
                    (item.voice_id, item.display_name) for item in details
                )
            logger.info(
                "SAPI5 voices available: %s",
                ", ".join(
                    f"{item.display_name} | {item.language} | {item.voice_id}"
                    for item in details
                ) or "none",
            )
            selected = self._select_voice(voices)
            if selected is None:
                raise RuntimeError(
                    f"SAPI5 için {self.language} dilinde kurulu bir ses bulunamadı."
                )
            voice.Voice = selected
            voice.Rate = max(-10, min(10, round((self.rate - 180) / 17)))
            voice.Volume = round(max(0.0, min(1.0, self.volume)) * 100)
            self._ready.set()
            self._consume_jobs(voice)
        except Exception as error:
            if isinstance(error, RuntimeError):
                self._set_error(str(error), error)
            else:
                self._set_error(
                    "Windows SAPI5 başlatılamadı. "
                    "Kurulu SAPI5 seslerini ve ses çıkışını kontrol edin.",
                    error,
                )
            self._ready.set()
            self._fail_pending_jobs()
        finally:
            with self._lock:
                self._voice = None
                self._current_job = None
            try:
                api.comtypes.CoUninitialize()
            except Exception:
                logger.exception("Could not uninitialize COM for SAPI5")

    def _select_voice(self, voices: tuple[Any, ...]) -> Any | None:
        if self.voice_id:
            requested = self.voice_id.casefold()
            for item in voices:
                info = _voice_info(item)
                if (
                    info.voice_id.casefold() == requested
                    or info.display_name.casefold() == requested
                    or info.language.casefold() == requested
                ):
                    return item
            raise RuntimeError(
                f"tts_voice_id ayarındaki SAPI5 sesi bulunamadı: {self.voice_id}"
            )
        language = get_language(self.language)
        if language.tts_provider is None:
            return None
        matching = tuple(
            item for item in voices
            if _canonical_locale(_voice_info(item).language) == self.language
        )
        if language.preferred_tts_voice:
            preferred = next(
                (
                    item for item in matching
                    if _voice_info(item).display_name.casefold()
                    == language.preferred_tts_voice.casefold()
                ),
                None,
            )
            if preferred is not None:
                return preferred
        return matching[0] if matching else None

    def _consume_jobs(self, voice: Any) -> None:
        while not self._shutdown.is_set():
            try:
                job = self._queue.get(timeout=0.1)
            except Empty:
                continue
            if job is None:
                self._queue.task_done()
                break
            with self._lock:
                self._current_job = job
            try:
                for part in _split_text(job.text):
                    if job.cancelled.is_set() or job.stop_event.is_set() or self._shutdown.is_set():
                        break
                    voice.Speak(part, _SVSF_ASYNC | _SVSF_IS_NOT_XML)
                    while not job.cancelled.is_set() and not job.stop_event.is_set() and not self._shutdown.is_set():
                        if voice.WaitUntilDone(50):
                            break
                    if not job.cancelled.is_set() and not job.stop_event.is_set() and not self._shutdown.is_set():
                        continue
                    voice.Speak("", _SVSF_PURGE_BEFORE_SPEAK)
                    break
            except Exception as error:
                self._set_error(
                    f"Windows SAPI5 synthesis or playback failed: {error}",
                    error,
                )
            finally:
                job.finished.set()
                with self._lock:
                    self._current_job = None
                self._queue.task_done()

    def _fail_pending_jobs(self) -> None:
        while True:
            try:
                job = self._queue.get_nowait()
            except Empty:
                return
            if job is not None:
                job.finished.set()
            self._queue.task_done()


@dataclass(frozen=True)
class _ComApi:
    comtypes: Any
    create_object: Any


def _safe_attribute(token: Any, name: str) -> str | None:
    try:
        value = token.GetAttribute(name)
    except Exception:
        return None
    return str(value) if value is not None else None


def _voice_info(token: Any) -> VoiceInfo:
    language_hex = _safe_attribute(token, "Language") or ""
    try:
        lcid = int(language_hex, 16)
    except (TypeError, ValueError):
        lcid = 0
    language = _lcid_to_bcp47(lcid)
    return VoiceInfo(
        display_name=str(token.GetDescription()),
        language=language,
        lcid=lcid,
        voice_id=str(token.Id),
        gender=_safe_attribute(token, "Gender"),
        age=_safe_attribute(token, "Age"),
        vendor=_safe_attribute(token, "Vendor"),
    )


def _lcid_to_bcp47(lcid: int) -> str:
    primary = {
        0x0409: "en-US",
        0x0407: "de-DE",
        0x041F: "tr-TR",
    }
    return primary.get(lcid & 0xFFFF, f"x-lcid-{lcid & 0xFFFF:04x}")


def _canonical_locale(language: str) -> str:
    normalized = language.strip().replace("_", "-").casefold()
    return next(
        (
            locale for locale in LANGUAGES
            if locale.casefold() == normalized
        ),
        "",
    )


def list_sapi_voices(com_api: Any | None = None) -> tuple[VoiceInfo, ...]:
    """Enumerate SAPI5 voices outside the queued worker."""
    if com_api is None:
        try:
            import comtypes
            from comtypes.client import CreateObject
        except ImportError as error:
            raise RuntimeError("SAPI5 tanılaması için comtypes paketi kurun.") from error
        comtypes.CoInitialize()
        try:
            voice = CreateObject("SAPI.SpVoice", dynamic=True)
            return tuple(_voice_info(item) for item in voice.GetVoices())
        finally:
            comtypes.CoUninitialize()
    voice = com_api.create_object("SAPI.SpVoice")
    return tuple(_voice_info(item) for item in voice.GetVoices())


def _split_text(text: str, maximum: int = _MAX_UTTERANCE_CHARS) -> tuple[str, ...]:
    parts: list[str] = []
    remaining = text.strip()
    while len(remaining) > maximum:
        split_at = max(
            remaining.rfind(". ", 0, maximum),
            remaining.rfind("? ", 0, maximum),
            remaining.rfind("! ", 0, maximum),
            remaining.rfind(" ", 0, maximum),
        )
        if split_at <= 0:
            split_at = maximum
        parts.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        parts.append(remaining)
    return tuple(parts)
