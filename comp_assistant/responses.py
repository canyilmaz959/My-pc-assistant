"""Small locale-keyed resources for spoken assistant responses."""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from .languages import validate_locale


RESPONSE_TEMPLATES: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "en-US": MappingProxyType({
        "capability_unavailable": "That language capability is not available yet.",
    }),
    "de-DE": MappingProxyType({
        "capability_unavailable": "Diese Sprachfunktion ist noch nicht verfügbar.",
    }),
    "tr-TR": MappingProxyType({
        "capability_unavailable": "Bu dil özelliği henüz kullanılamıyor.",
    }),
})


def get_response(locale: str, response_id: str) -> str:
    """Look up a spoken response without falling back to another locale."""
    supported_locale = validate_locale(locale)
    try:
        return RESPONSE_TEMPLATES[supported_locale][response_id]
    except KeyError as error:
        raise KeyError(
            f"No response template {response_id!r} is registered for {supported_locale}"
        ) from error
