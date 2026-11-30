"""Language adapter contract for CI diagnostics and repair."""

from abc import ABC, abstractmethod
from pathlib import Path

from ..signature import SignatureRule


class LanguageAdapter(ABC):
    @abstractmethod
    def detect(self, repo: Path) -> bool: ...

    @abstractmethod
    def extract_errors(self, log: str) -> list[dict]: ...

    @abstractmethod
    def signature_rules(self) -> tuple[SignatureRule, ...]: ...

    @abstractmethod
    def cheat_patterns(self) -> tuple[tuple[str, ...], ...]: ...

    def env_spec(self, workflow, repo):
        raise NotImplementedError("Repair environment selection is not implemented")

    def related_tests(self, changed_files):
        raise NotImplementedError("Related test selection is not implemented")

    def run_tests(self, selection):
        raise NotImplementedError("Test execution is not implemented")
