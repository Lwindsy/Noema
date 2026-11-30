"""Select the diagnostic adapter by explicit language or repository contents."""

from pathlib import Path

from .base import LanguageAdapter
from .python import PythonAdapter


_ADAPTERS = {"python": PythonAdapter()}


def get_adapter(language: str | None = None, *, repo: Path | None = None) -> LanguageAdapter | None:
    if language is not None:
        return _ADAPTERS.get(language.strip().lower())
    if repo is not None:
        return next((adapter for adapter in _ADAPTERS.values() if adapter.detect(repo)), None)
    return None
