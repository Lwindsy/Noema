"""Select pytest files using repository-local imports and filename matches."""

import ast
from collections import defaultdict, deque
import os
from pathlib import Path

from .python_policy import is_collected_test_file, is_test_file


def _imports(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield tuple(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom) and node.level <= len(package):
            base = package[: len(package) + 1 - node.level] if node.level else ()
            if node.module:
                base += tuple(node.module.split("."))
            yield base
            for alias in node.names:
                yield (*base, alias.name)


def related_tests(changed_files, repo, limit=20):
    repo = Path(repo)
    changed = {Path(p).as_posix() for p in changed_files if Path(p).suffix == ".py"}
    if not changed or limit <= 0:
        return []

    modules = defaultdict(set)
    packages = {}
    for directory, dirs, names in os.walk(repo):
        if "pyvenv.cfg" in names:
            dirs.clear()
            continue
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__"}]
        for name in names:
            if not name.endswith(".py"):
                continue
            path = Path(directory, name)
            try:
                if path.is_symlink() or not path.is_file():
                    continue
            except OSError:
                continue
            relative = path.relative_to(repo)
            parts = relative.with_suffix("").parts
            if parts[0] == "src" and len(parts) > 1:
                parts = parts[1:]
            key = relative.as_posix()
            packages[key] = parts[:-1]
            module = parts[:-1] if name == "__init__.py" else parts
            if module:
                modules[module].add(key)

    changed.intersection_update(packages)
    if not changed:
        return []
    tests = {p for p in packages if is_collected_test_file(p)}
    tests.update(p for p in changed if is_test_file(p))
    pending = list(tests | changed)
    seen, valid = set(), set()
    importers = defaultdict(set)
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        try:
            tree = ast.parse((repo / path).read_bytes(), filename=path)
        except (OSError, SyntaxError, UnicodeError, ValueError, RecursionError):
            continue
        valid.add(path)
        for module in set(_imports(tree, packages[path])):
            if module in modules:
                for end in range(1, len(module) + 1):
                    for dependency in modules.get(module[:end], ()):
                        importers[dependency].add(path)
                        if dependency not in seen:
                            pending.append(dependency)

    changed.intersection_update(valid)
    distance = dict.fromkeys(changed, 0)
    queue = deque(changed)
    while queue:
        module = queue.popleft()
        for importer in importers[module]:
            if importer not in distance:
                distance[importer] = distance[module] + 1
                queue.append(importer)

    stems = {Path(p).stem for p in changed}
    names = {name for stem in stems for name in (f"test_{stem}.py", f"{stem}_test.py")}
    for path in tests & valid:
        if Path(path).name in names:
            distance[path] = 0
    return sorted(tests.intersection(distance), key=lambda p: (distance[p], p))[:limit]
