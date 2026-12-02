"""Small file and path helpers shared across the CI package."""

import json
import os
from uuid import uuid4

from .github.github_api import component


def artifact_path(root, directory, task_id, suffix):
    base = root.resolve() / directory
    path = base / (component(task_id) + suffix)
    if path.resolve() != path:
        raise ValueError("Invalid evaluation artifact location")
    return path


def atomic_write(path, content):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("xb") as out:
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def compact_json(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
