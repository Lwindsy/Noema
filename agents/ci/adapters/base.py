"""Language adapter contract for CI diagnostics and repair."""

from abc import ABC, abstractmethod
from pathlib import Path

from ..diagnosis.signature import SignatureRule


class LanguageAdapter(ABC):
    @abstractmethod
    def detect(self, repo: Path) -> bool: ...

    @abstractmethod
    def extract_errors(self, log: str) -> list[dict]: ...

    @abstractmethod
    def signature_rules(self) -> tuple[SignatureRule, ...]: ...

    @abstractmethod
    def cheat_patterns(self) -> tuple[tuple[str, ...], ...]: ...

    def is_test_file(self, path: str) -> bool:
        return False

    def is_collected_test_file(self, path: str) -> bool:
        return False

    def test_ids(self, source: str) -> set[str] | None:
        return set()

    def test_definitions(self, source: str) -> dict[str, tuple[str | None, int | None]] | None:
        ids = self.test_ids(source)
        return None if ids is None else dict.fromkeys(ids, (None, None))

    def config_findings(self, path: str, before: str | None, after: str | None) -> list[tuple[str, str]]:
        return []

    def is_policy_source(self, path: str, source: str) -> bool:
        return False

    def skip_lines(self, source: str) -> list[int]:
        return []

    def skip_sites(self, source: str, hits: list[int]) -> dict[str, list[int]] | None:
        """Group existing directive hits by owner, or return None for file-level comparison."""
        return None

    def suppression_lines(self, source: str) -> list[int]:
        return []

    def suppression_count(self, source: str) -> int:
        return len(self.suppression_lines(source))

    def env_spec(self, workflow, repo):
        raise NotImplementedError("Repair environment selection is not implemented")

    def related_tests(self, changed_files, repo, limit=20):
        raise NotImplementedError("Related test selection is not implemented")

    def run_tests(self, selection):
        raise NotImplementedError("Test execution is not implemented")
