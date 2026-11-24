"""Supported language metadata and verified provider capabilities."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class LanguageProfile:
    locale: str
    display_name: str
    stt_provider: str | None
    tts_provider: str | None
    preferred_tts_voice: str | None = None
    stt_fallback_locale: str | None = None
    tts_fallback_locale: str | None = None


LANGUAGES: Mapping[str, LanguageProfile] = MappingProxyType({
    "en-US": LanguageProfile(
        locale="en-US",
        display_name="English (United States)",
        stt_provider=None,
        tts_provider="sapi5",
        preferred_tts_voice="Microsoft Zira Desktop - English (United States)",
    ),
    "de-DE": LanguageProfile(
        locale="de-DE",
        display_name="German (Germany)",
        stt_provider=None,
        tts_provider="sapi5",
        preferred_tts_voice="Microsoft Hedda Desktop - German",
    ),
    "tr-TR": LanguageProfile(
        locale="tr-TR",
        display_name="Turkish (Turkey)",
        stt_provider="vosk",
        tts_provider=None,
    ),
})


def validate_locale(locale: str) -> str:
    """Return a supported locale, rejecting unknown or differently-cased IDs."""
    if not isinstance(locale, str) or locale not in LANGUAGES:
        raise ValueError(f"Unsupported language locale: {locale!r}")
    return locale


def get_language(locale: str) -> LanguageProfile:
    return LANGUAGES[validate_locale(locale)]
