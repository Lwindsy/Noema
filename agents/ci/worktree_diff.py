"""Read the complete worktree change relative to a base using an isolated Git index."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .workspace import run_git


def quoted_git_path(path: Path) -> str:
    """Quote an absolute alternate object directory using Git's C-style syntax."""
    value = path.as_posix().replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return '"' + value + '"'


def _index(workspace, base, scratch):
    """Snapshot tracked and visible untracked paths using a private index and object store."""

    def read(*args, **kwargs):
        return run_git(workspace, "-c", "core.fsmonitor=false", *args, offline=True, **kwargs)

    tree = read("rev-parse", "--verify", "--end-of-options", base + "^{tree}").stdout.strip()
    objects = read("rev-parse", "--path-format=absolute", "--git-path", "objects").stdout.rstrip("\n")
    run_git(scratch, "init", "--template=", offline=True)
    private = scratch / ".git"
    (private / "objects/info/alternates").write_text(
        quoted_git_path(Path(objects)) + "\n", encoding="utf-8", newline="\n"
    )
    for key in ("core.filemode", "core.symlinks", "core.autocrlf", "core.longpaths"):
        setting = read("config", "--get", key, ok=(0, 1))
        if not setting.returncode:
            run_git(scratch, "config", key, setting.stdout.strip(), offline=True)
    env = {
        "GIT_DIR": str(private),
        "GIT_INDEX_FILE": str(scratch / "index"),
        "GIT_WORK_TREE": str(workspace),
        "GIT_LITERAL_PATHSPECS": "1",
    }

    def git(*args, **kwargs):
        return run_git(workspace, *args, extra_env=env, offline=True, binary=True, **kwargs).stdout

    # The real index supplies tracked names (including force-added files) and modes,
    # but stat-cache and assume-unchanged flags must not hide worktree edits.
    entries = read("ls-files", "--stage", "-z", binary=True).stdout
    if entries:
        git("update-index", "-z", "--index-info", input_data=entries)
        git("add", "-u")
    untracked = read("ls-files", "--others", "--exclude-standard", "-z", binary=True).stdout
    if untracked:
        git("add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul", input_data=untracked)
    return tree, git


def _entries(tree, git):
    records = iter(git("diff-index", "--cached", "--raw", "--no-abbrev", "-z", "-M", tree, "--").split(b"\0")[:-1])

    for header in records:
        old_mode, new_mode, old_oid, new_oid, status = header[1:].split()
        path = next(records).decode("utf-8", "surrogateescape")
        dest = next(records).decode("utf-8", "surrogateescape") if status.startswith(b"R") else path
        old = None if status == b"A" else path
        new = None if status == b"D" else dest
        yield old, new, old_mode, old_oid, new_mode, new_oid


def changes(workspace, base):
    """Yield paths and text for policy inspection from one private snapshot."""
    with TemporaryDirectory(prefix="noema-snapshot-") as tmp:
        tree, git = _index(Path(workspace).resolve(), base, Path(tmp))

        def content(mode, oid):
            if mode not in (b"100644", b"100755", b"120000"):
                return None
            return git("cat-file", "blob", oid.decode("ascii")).decode("utf-8", "surrogateescape")

        for old, new, old_mode, old_oid, new_mode, new_oid in _entries(tree, git):
            yield old, new, content(old_mode, old_oid), content(new_mode, new_oid)


def worktree_patch(workspace, base, *, scratch_parent=None, with_stat=False):
    """Return the patch, its paths and optionally the text-line totals for the same private index."""
    with TemporaryDirectory(prefix="noema-snapshot-", dir=scratch_parent) as tmp:
        tree, git = _index(Path(workspace).resolve(), base, Path(tmp))
        paths = {path for old, new, *_ in _entries(tree, git) for path in (old, new) if path is not None}
        patch = git(
            "diff",
            "--cached",
            "--binary",
            "--full-index",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "-M",
            tree,
            "--",
        )
        if with_stat:
            added = deleted = 0
            for row in git(
                "diff", "--cached", "--numstat", "--no-ext-diff", "--no-textconv", "-M", tree, "--"
            ).splitlines():
                plus, minus, _ = row.split(b"\t", 2)
                if plus != b"-":
                    added += int(plus)
                    deleted += int(minus)
            return patch, sorted(paths), (added, deleted)
        return patch, sorted(paths)
