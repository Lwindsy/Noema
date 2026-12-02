"""Create and verify shallow Git workspaces for offline CI repair."""

import math
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from ..bench.task import Task

DEFAULT_BRANCH = "failure"
GIT_TIMEOUT = 120
CHECKOUT_TIMEOUT = 1800
MAX_PATH_EXAMPLES = 6
_WINDOWS_ILLEGAL = re.compile(r'[<>:"|?*\\\x00-\x1f]')
_WINDOWS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", re.ASCII | re.I)
_ROOT_REFS = {
    "FETCH_HEAD",
    "ORIG_HEAD",
    "MERGE_HEAD",
    "REVERT_HEAD",
    "CHERRY_PICK_HEAD",
    "AUTO_MERGE",
    "BISECT_HEAD",
    "REBASE_HEAD",
    "MERGE_AUTOSTASH",
}


class WorkspaceError(RuntimeError):
    """A Git operation failed or the workspace contains unexpected history."""


class WorkspaceTimeoutError(WorkspaceError):
    """A Git command exceeded the configured time limit."""


def is_transport_error(output):
    return bool(
        re.search(
            r"could not resolve|failed to connect|connection (?:reset|timed out)|"
            r"returned error: (?:408|429|5\d\d)|early eof|remote end hung up|"
            r"could not read from remote|rpc failed|tls.*(?:error|closed)",
            output,
            re.I,
        )
    )


class HostFidelityError(WorkspaceError):
    """The host cannot represent the tree; reasons contain kinds and bounded example paths."""

    def __init__(self, reasons: list[dict]):
        self.reasons = reasons
        details = "; ".join(f"{r['kind']}: {r['paths']!r}" for r in reasons)
        super().__init__(f"Host cannot represent the failed commit: {details}")


def run_git(
    directory: Path,
    *args: str,
    ok: tuple[int, ...] | None = (0,),
    offline: bool = False,
    timeout: float = GIT_TIMEOUT,
    binary: bool = False,
    extra_env: dict | None = None,
    input_data=None,
) -> subprocess.CompletedProcess:
    # Ignore ambient repository selectors, URL rewrites, credential helpers, and netrc.
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "TEMP",
            "TMP",
            "TMPDIR",
        }
    }
    env.update(
        {
            "HOME": os.devnull,
            "USERPROFILE": os.devnull,
            "CURL_HOME": os.devnull,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_LFS_SKIP_SMUDGE": "1",
            "GIT_ALLOW_PROTOCOL": "file:https",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "LC_ALL": "C",
        }
    )
    if offline:
        env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    if extra_env:
        env.update(extra_env)
    command = ["git", "-c", f"safe.directory={directory.resolve().as_posix()}", *args]
    try:
        result = subprocess.run(
            command,
            cwd=directory,
            env=env,
            input=input_data,
            stdin=subprocess.DEVNULL if input_data is None else None,
            capture_output=True,
            encoding=None if binary else "utf-8",
            errors=None if binary else "replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise WorkspaceTimeoutError(f"git {' '.join(args)} timed out after {timeout:g}s") from exc
    if ok is not None and result.returncode not in ok:
        stderr = result.stderr.decode("utf-8", "replace") if binary else result.stderr
        stderr = re.sub(r"(https?://)[^/\s]+@", r"\1[redacted]@", stderr.strip())
        raise WorkspaceError(f"git {' '.join(args)} exited {result.returncode}: {stderr}")
    return result


def _source_url(task: Task, url: str | None) -> str:
    if url is None:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", task.repo, re.ASCII):
            raise WorkspaceError("Expected a GitHub owner/repository name")
        url = f"https://github.com/{task.repo}.git"
    try:
        parts = urlsplit(url)
    except ValueError:
        raise WorkspaceError("Invalid repository URL") from None
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise WorkspaceError("Repository URL must omit credentials, query and fragment")
    if any(c.isspace() or ord(c) < 32 for c in url) or "\\" in url:
        raise WorkspaceError("Invalid repository URL")
    if parts.scheme == "https" and parts.hostname and parts.path:
        return url
    if (
        parts.scheme == "file"
        and not parts.netloc
        and parts.path.startswith("/")
        and not unquote(parts.path).replace("\\", "/").startswith("//")
    ):
        return url
    raise WorkspaceError("Expected an anonymous HTTPS or local file URL")


def verify_workspace(
    directory: Path, task: Task, *, branch: str = DEFAULT_BRANCH, include_parents: bool | None = None
) -> None:
    """Check the entire object store, refs and reflogs against the failed commit."""
    git_dir = directory / ".git"
    if not git_dir.is_dir() or git_dir.is_symlink():
        raise WorkspaceError("Expected a standalone Git worktree")
    expected_ref = f"refs/heads/{branch}"
    if run_git(directory, "symbolic-ref", "HEAD").stdout.strip() != expected_ref:
        raise WorkspaceError("HEAD is not attached to the expected work branch")
    failed = task.failed_sha.lower()
    if run_git(directory, "rev-parse", "HEAD").stdout.strip() != failed:
        raise WorkspaceError("HEAD does not point to the failed commit")
    if run_git(directory, "remote").stdout.strip():
        raise WorkspaceError("Workspace has a configured remote")
    refs = set(run_git(directory, "for-each-ref", "--format=%(refname)").stdout.splitlines())
    if refs != {expected_ref}:
        raise WorkspaceError(f"Unexpected refs: {sorted(refs - {expected_ref})}")
    for path in git_dir.iterdir():
        if path.name == "HEAD" or not re.fullmatch(r"[A-Z][A-Z0-9_]*", path.name) or not path.is_file():
            continue
        with path.open("rb") as stream:
            prefix = stream.read(128)
        if path.name in _ROOT_REFS or re.match(rb"^(ref: |[0-9a-f]{40}(?:\s|$))", prefix):
            raise WorkspaceError(f"Unexpected pseudo-ref: {path.name}")
    for key, expected in (("core.autocrlf", "false"), ("core.longpaths", "true")):
        value = run_git(directory, "config", "--local", "--bool", "--get", key, ok=(0, 1)).stdout.strip()
        if value != expected:
            raise WorkspaceError(f"{key} must be set to {expected}")
    if run_git(directory, "cat-file", "-e", task.reference_fix_sha, ok=(0, 1)).returncode == 0:
        raise WorkspaceError("Reference fix object is present")

    header = run_git(directory, "cat-file", "-p", failed).stdout.partition("\n\n")[0]
    parents = {line[7:] for line in header.splitlines() if line.startswith("parent ")}
    allowed = {failed} if include_parents is False else {failed, *parents}
    objects = run_git(directory, "cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype)")
    commits = {line.split()[0] for line in objects.stdout.splitlines() if line.endswith(" commit")}
    if failed not in commits:
        raise WorkspaceError("Object store is missing the failed commit")
    if commits - allowed:
        raise WorkspaceError(f"Unexpected commit objects: {sorted(commits - allowed)}")
    if include_parents is True and parents - commits:
        raise WorkspaceError("Workspace is missing a direct parent of the failed commit")
    log_oids = {oid.encode("ascii") for oid in commits} | {b"0" * 40}
    for path in (git_dir / "logs").rglob("*"):
        if path.is_file():
            with path.open("rb") as log:
                for line in log:
                    oids = line.split(b" ", 2)[:2]
                    if len(oids) != 2 or not log_oids.issuperset(oids):
                        raise WorkspaceError(f"Unexpected commit in reflog {path.relative_to(git_dir)}")


def remove_readonly(func, path, exc_info):
    # Git packfiles can be read-only on Windows.
    if os.name != "nt" or not isinstance(exc_info[1], PermissionError):
        raise exc_info[1]
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _supports_symlinks(directory: Path) -> bool:
    link = directory / f".ci-link-{uuid4().hex}"
    try:
        link.symlink_to(".git/HEAD")
    except (OSError, NotImplementedError):
        return False
    try:
        return link.is_symlink()
    finally:
        link.unlink()


def _case_sensitive(directory: Path) -> bool:
    probe = directory / f".ci-case-{uuid4().hex}"
    probe.touch(exist_ok=False)
    try:
        return not probe.with_name(probe.name.upper()).exists()
    finally:
        probe.unlink()


def invalid_windows_path(path: str) -> bool:
    return any(
        part.endswith((".", " "))
        or _WINDOWS_ILLEGAL.search(part)
        or _WINDOWS_DEVICE.fullmatch(part.partition(".")[0].rstrip(" "))
        for part in path.split("/")
    )


def _check_tree(tree: bytes, *, symlinks: bool, case_sensitive: bool, windows: bool) -> None:
    unsupported = []
    collisions = []
    invalid = []
    seen = {}
    # -t includes directory entries, so sibling directories and file/directory
    # collisions are checked even when their descendant filenames differ.
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        meta, raw_path = entry.split(b"\t", 1)
        path = raw_path.decode("utf-8", "surrogateescape")
        if not symlinks and meta.startswith(b"120000 ") and len(unsupported) < MAX_PATH_EXAMPLES:
            unsupported.append(path)
        if not case_sensitive and len(collisions) < MAX_PATH_EXAMPLES:
            previous = seen.setdefault(path.casefold(), path)
            if previous != path:
                collisions.extend([previous, path])
        if windows and len(invalid) < MAX_PATH_EXAMPLES and invalid_windows_path(path):
            invalid.append(path)
    reasons = [
        {"kind": kind, "paths": paths}
        for kind, paths in (("symlinks", unsupported), ("case_collision", collisions), ("windows_name", invalid))
        if paths
    ]
    if reasons:
        raise HostFidelityError(reasons)


def _check_host_tree(stage: Path, failed_sha: str, destination: Path) -> None:
    tree = run_git(stage, "ls-tree", "-r", "-t", "-z", "--full-tree", failed_sha, binary=True).stdout
    symlinks = _supports_symlinks(stage)
    case_sensitive = _case_sensitive(stage)
    if destination.exists():
        symlinks = symlinks and _supports_symlinks(destination)
        case_sensitive = case_sensitive and _case_sensitive(destination)
    _check_tree(tree, symlinks=symlinks, case_sensitive=case_sensitive, windows=os.name == "nt")
    if symlinks:
        run_git(stage, "config", "--local", "core.symlinks", "true")


def _publish(stage: Path, directory: Path) -> None:
    if not directory.exists():
        stage.rename(directory)
        return
    if directory.is_symlink() or not directory.is_dir():
        raise WorkspaceError("Destination is no longer an empty directory")
    allowed_entry = stage.name if stage.parent == directory.resolve() else None
    if any(p.name != allowed_entry for p in directory.iterdir()):
        raise WorkspaceError("Destination is no longer an empty directory")
    # Keep an existing empty directory and its permissions. Claim .git first.
    moved = []
    try:
        for entry in sorted(stage.iterdir(), key=lambda path: path.name != ".git"):
            dest = directory / entry.name
            if dest.exists() or dest.is_symlink():
                raise WorkspaceError("Destination changed during checkout")
            entry.rename(dest)
            moved.append(dest)
    except BaseException:
        for dest in reversed(moved):
            dest.rename(stage / dest.name)
        raise


def checkout_workspace(
    task: Task,
    directory: Path,
    *,
    url: str | None = None,
    branch: str = DEFAULT_BRANCH,
    include_parents: bool = True,
    timeout: float = CHECKOUT_TIMEOUT,
) -> Path:
    """Publish a faithful, verified checkout. The extended timeout applies only to fetch and checkout."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    source = _source_url(task, url)
    if directory.is_symlink() or (directory.exists() and (not directory.is_dir() or any(directory.iterdir()))):
        raise WorkspaceError("Destination must be a new or empty directory")
    # An existing destination may have different filesystem capabilities from its parent.
    parent = directory.resolve() if directory.exists() else directory.resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    stage = parent / f".ci-checkout-{uuid4().hex}"
    stage.mkdir()
    try:
        run_git(stage, "init", "--template=", "--initial-branch", branch)
        run_git(stage, "config", "--local", "core.autocrlf", "false")
        run_git(stage, "config", "--local", "core.longpaths", "true")
        depth = 2 if include_parents else 1
        run_git(
            stage,
            "fetch",
            f"--depth={depth}",
            "--no-tags",
            "--no-write-fetch-head",
            "--no-recurse-submodules",
            "--",
            source,
            task.failed_sha,
            timeout=timeout,
        )
        _check_host_tree(stage, task.failed_sha, directory)
        run_git(stage, "checkout", "--no-recurse-submodules", "-b", branch, task.failed_sha, "--", timeout=timeout)
        status = run_git(stage, "status", "--porcelain", "--untracked-files=all").stdout
        if status:
            raise WorkspaceError(
                "Dirty worktree after checkout:\n" + "\n".join(status.splitlines()[:MAX_PATH_EXAMPLES])
            )
        verify_workspace(stage, task, branch=branch, include_parents=include_parents)
        _publish(stage, directory)
        return directory
    finally:
        if stage.exists():
            shutil.rmtree(stage, onerror=remove_readonly)
