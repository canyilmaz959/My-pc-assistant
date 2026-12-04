from __future__ import annotations

import threading
import time
import unittest
from types import SimpleNamespace

from comp_assistant.sapi_synthesizer import (
    SapiSpeechSynthesizer,
    list_sapi_voices,
)


class FakeToken:
    def __init__(self, name: str, language: str, voice_id: str) -> None:
        self.name = name
        self.language = language
        self.Id = voice_id

    def GetDescription(self) -> str:
        return self.name

    def GetAttribute(self, name: str) -> str | None:
        return {
            "Language": self.language,
            "Gender": "Female",
            "Age": "Adult",
            "Vendor": "Microsoft",
        }.get(name)


class FakeVoice:
    def __init__(self) -> None:
        self.tokens = (
            FakeToken(
                "Microsoft Zira Desktop - English (United States)",
                "409",
                "HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Speech\\Voices\\Tokens\\ZIRA",
            ),
            FakeToken(
                "Microsoft Hedda Desktop - German",
                "407",
                "HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Speech\\Voices\\Tokens\\HEDDA",
            ),
        )
        self.Voice = None
        self.Rate = 0
        self.Volume = 100
        self.texts: list[str] = []
        self.speak_threads: list[int] = []
        self.wait_calls = 0
        self.wait_gate = None

    def GetVoices(self):
        return self.tokens

    def Speak(self, text: str, flags: int) -> None:
        self.texts.append(text)
        self.speak_threads.append(threading.get_ident())

    def WaitUntilDone(self, milliseconds: int) -> bool:
        self.wait_calls += 1
        if self.wait_gate is not None:
            return self.wait_gate.wait(milliseconds / 1000)
        return True


class FakeComtypes:
    initialized = 0
    uninitialized = 0

    @classmethod
    def CoInitialize(cls) -> None:
        cls.initialized += 1

    @classmethod
    def CoUninitialize(cls) -> None:
        cls.uninitialized += 1


class SapiSpeechSynthesizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.voice = FakeVoice()
        self.com_api = SimpleNamespace(
            comtypes=FakeComtypes,
            create_object=lambda _prog_id, **_options: self.voice,
        )
        FakeComtypes.initialized = 0
        FakeComtypes.uninitialized = 0

    def wait_for(self, predicate, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.005)
        self.fail("Condition was not reached before timeout")

    def test_enumerates_lcids_and_token_ids(self) -> None:
        details = list_sapi_voices(self.com_api)
        self.assertEqual(len(details), 2)
        self.assertEqual(details[0].language, "en-US")
        self.assertEqual(details[0].lcid, 0x0409)
        self.assertIn("ZIRA", details[0].voice_id)
        self.assertEqual(details[1].language, "de-DE")

    def test_initializes_and_uninitializes_com_on_worker_thread(self) -> None:
        synth = SapiSpeechSynthesizer(com_api=self.com_api)
        synth.open()
        self.assertTrue(synth._ready.wait(1))
        try:
            self.assertTrue(synth.worker_alive)
            self.assertEqual(FakeComtypes.initialized, 1)
        finally:
            synth.close()
        self.assertEqual(FakeComtypes.uninitialized, 1)
        self.assertFalse(synth.worker_alive)

    def test_provider_load_failure_is_reported_without_readiness_timeout(self) -> None:
        synth = SapiSpeechSynthesizer(com_api=self.com_api)
        synth._load_com_api = lambda: (_ for _ in ()).throw(
            RuntimeError("mock COM provider unavailable")
        )
        synth.open()
        self.assertTrue(synth._ready.wait(1))
        try:
            self.assertIn("mock COM provider unavailable", synth.last_error)
            self.assertFalse(synth.worker_alive)
        finally:
            synth.close()

    def test_prefers_english_when_no_explicit_voice_is_configured(self) -> None:
        synth = SapiSpeechSynthesizer(com_api=self.com_api, language="en-US")
        synth.open()
        self.assertTrue(synth._ready.wait(1))
        try:
            self.assertIs(self.voice.Voice, self.voice.tokens[0])
        finally:
            synth.close()

    def test_prefers_german_voice_for_german_locale(self) -> None:
        synth = SapiSpeechSynthesizer(com_api=self.com_api, language="de-DE")
        synth.open()
        self.assertTrue(synth._ready.wait(1))
        try:
            self.assertIs(self.voice.Voice, self.voice.tokens[1])
        finally:
            synth.close()

    def test_explicit_token_configuration_is_honored(self) -> None:
        synth = SapiSpeechSynthesizer(
            com_api=self.com_api,
            voice_id=self.voice.tokens[1].Id,
        )
        synth.open()
        self.assertTrue(synth._ready.wait(1))
        try:
            self.assertIs(self.voice.Voice, self.voice.tokens[1])
        finally:
            synth.close()

    def test_speaks_and_reports_missing_voice_configuration(self) -> None:
        synth = SapiSpeechSynthesizer(
            com_api=self.com_api,
            voice_id="missing-token",
        )
        synth.open()
        self.assertTrue(synth._ready.wait(1))
        try:
            self.assertIn("sesi bulunamadı", synth.last_error)
        finally:
            synth.close()

    def test_missing_locale_voice_does_not_fall_back_to_another_language(self) -> None:
        synth = SapiSpeechSynthesizer(com_api=self.com_api, language="tr-TR")
        synth.open()
        self.assertTrue(synth._ready.wait(1))
        try:
            self.assertIn("tr-TR", synth.last_error)
            self.assertIsNone(self.voice.Voice)
        finally:
            synth.close()

    def test_speech_runs_through_worker_queue(self) -> None:
        synth = SapiSpeechSynthesizer(com_api=self.com_api, language="en-US")
        synth.open()
        self.assertTrue(synth._ready.wait(1))
        try:
            synth.speak("Merhaba, ses testi.", threading.Event())
            self.assertIn("Merhaba, ses testi.", self.voice.texts)
            self.assertGreater(self.voice.wait_calls, 0)
        finally:
            synth.close()

    def test_playback_cancellation_keeps_com_calls_on_worker_thread(self) -> None:
        self.voice.wait_gate = threading.Event()
        synth = SapiSpeechSynthesizer(com_api=self.com_api, language="en-US")
        synth.open()
        self.assertTrue(synth._ready.wait(1))
        speaking = threading.Thread(
            target=synth.speak,
            args=("Long response", threading.Event()),
        )
        try:
            speaking.start()
            self.wait_for(lambda: bool(self.voice.texts))
            synth.stop_playback()
            speaking.join(1)
            self.assertFalse(speaking.is_alive())
            self.assertEqual(self.voice.texts[-1], "")
            self.assertEqual(self.voice.speak_threads[-1], synth._worker.ident)
        finally:
            synth.close()


if __name__ == "__main__":
    unittest.main()
