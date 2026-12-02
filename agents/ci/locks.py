"""Cross-platform advisory locking for directory writers."""

import os
from contextlib import contextmanager
from functools import partial


@contextmanager
def directory_lock(path, *, busy_message="Another process is writing this directory"):
    """Hold a nonblocking advisory lock until the stream closes or the process exits."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError(busy_message) from exc
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(busy_message) from exc
        yield


pilot_batch_lock = partial(directory_lock, busy_message="Another pilot is writing this result directory")
