"""Common reproduction backend interface."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..bench.task import Task


@dataclass(frozen=True)
class Env:
    task_id: str
    container_id: str
    checkout: Path
    image: str


class ReproBackend(ABC):
    @abstractmethod
    def prepare(self, task: Task) -> Env: ...

    @abstractmethod
    def run(self, env: Env, cmd: str, timeout: float) -> tuple[int, str]: ...

    @abstractmethod
    def cleanup(self, env: Env) -> None: ...

    @contextmanager
    def session(self, task: Task) -> Iterator[Env]:
        env = self.prepare(task)
        try:
            yield env
        finally:
            self.cleanup(env)
