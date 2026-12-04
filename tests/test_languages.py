from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from comp_assistant.config import Settings
from comp_assistant.languages import LANGUAGES, get_language, validate_locale
from comp_assistant.responses import get_response


class LanguageFoundationTests(unittest.TestCase):
    def test_old_settings_file_preserves_turkish_default_and_english_tts_test_locale(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text('{"command_wait_seconds": 12}', encoding="utf-8")

            settings = Settings.load(path)

        self.assertEqual(settings.command_wait_seconds, 12)
        self.assertEqual(settings.default_language, "tr-TR")
        self.assertEqual(settings.tts_language, "en-US")

    def test_supported_locales_are_validated(self) -> None:
        for locale in ("en-US", "de-DE", "tr-TR"):
            with self.subTest(locale=locale):
                self.assertEqual(validate_locale(locale), locale)
        with self.assertRaises(ValueError):
            validate_locale("fr-FR")
        with self.assertRaises(ValueError):
            validate_locale("en-us")

    def test_registry_only_advertises_configured_verified_providers(self) -> None:
        self.assertIsNone(LANGUAGES["en-US"].stt_provider)
        self.assertEqual(LANGUAGES["en-US"].tts_provider, "sapi5")
        self.assertIsNone(LANGUAGES["de-DE"].stt_provider)
        self.assertEqual(LANGUAGES["de-DE"].tts_provider, "sapi5")
        self.assertEqual(LANGUAGES["tr-TR"].stt_provider, "vosk")
        self.assertIsNone(LANGUAGES["tr-TR"].tts_provider)
        self.assertIsNone(LANGUAGES["en-US"].tts_fallback_locale)
        self.assertIsNone(LANGUAGES["de-DE"].tts_fallback_locale)
        self.assertIsNone(LANGUAGES["tr-TR"].stt_fallback_locale)

    def test_language_profiles_are_retrievable_without_cross_locale_fallback(self) -> None:
        profile = get_language("de-DE")
        self.assertEqual(profile.display_name, "German (Germany)")
        with self.assertRaises(ValueError):
            get_language("fr-FR")

    def test_spoken_response_resources_are_locale_specific(self) -> None:
        self.assertIn("not available", get_response("en-US", "capability_unavailable"))
        self.assertIn("nicht", get_response("de-DE", "capability_unavailable"))
        self.assertIn("henüz", get_response("tr-TR", "capability_unavailable"))
        with self.assertRaises(KeyError):
            get_response("de-DE", "unknown-response")


if __name__ == "__main__":
    unittest.main()
