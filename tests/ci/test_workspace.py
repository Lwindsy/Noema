import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from agents.ci.bench.task import Task
from agents.ci.environment import workspace
from agents.ci.environment.workspace import (
    HostFidelityError,
    WorkspaceError,
    WorkspaceTimeoutError,
    checkout_workspace,
    verify_workspace,
)


def git(repo, *args, data=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", LC_ALL="C")
    return subprocess.run(
        ["git", "-c", "user.name=CI Test", "-c", "user.email=ci@example.invalid", *args],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        input=data,
        encoding="utf-8",
        timeout=30,
    ).stdout.strip()


def commit(repo, name):
    (repo / name).write_text(name + "\n", encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-m", name)
    return git(repo, "rev-parse", "HEAD")


def task(failed, fix):
    return Task(
        id="fixture",
        source="crb",
        split="dev",
        language="python",
        repo="owner/example",
        failed_sha=failed,
        failed_at="2025-01-01T00:00:00Z",
        workflow_path="ci.yml",
        job_name=None,
        step_name=None,
        repro_command=None,
        env=None,
        log_snapshot="logs/fixture.txt",
        reference_fix_sha=fix,
    )


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    repo = tmp_path_factory.mktemp("source")
    git(repo, "init", "--template=", "-b", "main")
    git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    root = commit(repo, "ancestor")
    parent = commit(repo, "parent")
    failed = commit(repo, "failed")
    fix = commit(repo, "fix")
    git(repo, "tag", "future-fix")
    git(repo, "switch", "-c", "other", root)
    other = commit(repo, "other-file")
    git(repo, "switch", "main")
    git(repo, "merge", "--no-ff", "other", "-m", "merge")
    merge = git(repo, "rev-parse", "HEAD")
    merge_fix = commit(repo, "merge-fix")
    return repo.as_uri(), task(failed, fix), {parent}, task(merge, merge_fix), {other, fix}


@pytest.mark.parametrize(("merged", "include_parents"), [(False, True), (False, False), (True, True)])
def test_checkout_inventory(history, tmp_path, merged, include_parents):
    url, ordinary, parents, merge, merge_parents = history
    record, direct = (merge, merge_parents) if merged else (ordinary, parents)
    out = tmp_path / "work"
    out.mkdir()
    assert checkout_workspace(record, out, url=url, branch="ci/check", include_parents=include_parents) == out
    verify_workspace(out, record, branch="ci/check")
    allowed = {record.failed_sha} | (direct if include_parents else set())
    assert set(git(out, "log", "--all", "--format=%H").splitlines()) == allowed
    objects = git(out, "cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype)")
    assert {s.split()[0] for s in objects.splitlines() if s.endswith(" commit")} == allowed
    assert record.reference_fix_sha not in objects
    assert git(out, "for-each-ref", "--format=%(refname)") == "refs/heads/ci/check"
    assert git(out, "remote") == git(out, "tag") == ""
    assert not any((out / ".git" / name).exists() for name in ("FETCH_HEAD", "ORIG_HEAD"))
    assert url not in (out / ".git/config").read_text(encoding="utf-8")
    assert git(out, "config", "--local", "core.autocrlf") == "false"
    assert git(out, "config", "--local", "core.longpaths") == "true"
    assert (out / "failed").is_file()
    assert not (out / ("merge-fix" if merged else "fix")).exists()


def test_verify_detects_polluted_workspaces(history, tmp_path):
    url, record, parents, _, _ = history
    out = checkout_workspace(record, tmp_path / "work", url=url)
    git(out, "branch", "extra")
    with pytest.raises(WorkspaceError, match="Unexpected refs"):
        verify_workspace(out, record)
    git(out, "branch", "-D", "extra")
    git(out, "remote", "add", "origin", url)
    with pytest.raises(WorkspaceError, match="configured remote"):
        verify_workspace(out, record)
    git(out, "remote", "remove", "origin")
    pseudo = out / ".git/FETCH_HEAD"
    pseudo.write_text(record.failed_sha, encoding="ascii")
    with pytest.raises(WorkspaceError, match="FETCH_HEAD"):
        verify_workspace(out, record)
    pseudo.unlink()
    git(out, "config", "core.autocrlf", "true")
    with pytest.raises(WorkspaceError, match="core.autocrlf"):
        verify_workspace(out, record)
    git(out, "config", "core.autocrlf", "false")
    log = out / ".git/logs/HEAD"
    original = log.read_bytes()
    log.write_bytes(original.replace(b"0" * 40, record.reference_fix_sha.encode(), 1))
    with pytest.raises(WorkspaceError, match="reflog"):
        verify_workspace(out, record)
    log.write_bytes(original)
    git(out, "update-ref", "HEAD", next(iter(parents)))
    with pytest.raises(WorkspaceError, match="HEAD does not point"):
        verify_workspace(out, record)
    git(out, "update-ref", "HEAD", record.failed_sha)
    verify_workspace(out, record)
    # commit-tree adds an unreachable commit without changing any ref.
    extra = git(out, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "unreachable")
    with pytest.raises(WorkspaceError, match=extra):
        verify_workspace(out, record)
    git(out, "fetch", "--no-tags", "--no-write-fetch-head", url, record.reference_fix_sha)
    with pytest.raises(WorkspaceError, match="Reference fix object"):
        verify_workspace(out, record)


def test_refuse_nonempty_destination(history, tmp_path):
    url, record, *_ = history
    existing = tmp_path / "notes"
    existing.write_bytes(b"keep")
    with pytest.raises(WorkspaceError, match="empty directory"):
        checkout_workspace(record, tmp_path, url=url)
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"keep"


def test_failed_fetch_is_retryable(history, tmp_path):
    url, record, *_ = history
    out = tmp_path / "work"
    out.mkdir()
    with pytest.raises(WorkspaceError, match=r"git fetch .*exited \d+: .*") as error:
        checkout_workspace(record, out, url=(tmp_path / "missing").as_uri())
    assert "fatal:" in str(error.value)
    assert list(tmp_path.iterdir()) == [out] and not list(out.iterdir())
    checkout_workspace(record, out, url=url, include_parents=False)


def test_credential_urls_are_rejected_before_checkout(history, tmp_path):
    _, record, *_ = history
    for url in ("https://user:private-value@example.com/r.git", "https://example.com/r?token=private-value"):
        with pytest.raises(WorkspaceError) as error:
            checkout_workspace(record, tmp_path / "work", url=url)
        assert "private-value" not in str(error.value)
    assert not list(tmp_path.iterdir())


@pytest.fixture(scope="module")
def special_trees(tmp_path_factory):
    repo = tmp_path_factory.mktemp("tree-source")
    git(repo, "init", "--template=", "-b", "main")
    git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    blob = git(repo, "hash-object", "-w", "--stdin", data="target.txt")

    def tree(*entries):
        records = "".join(f"{mode} {kind} {oid}\t{name}\0" for mode, kind, oid, name in entries)
        return git(repo, "mktree", "-z", data=records)

    target = ("100644", "blob", blob, "target.txt")
    link = ("120000", "blob", blob, "alias")
    caps = [("100644", "blob", blob, name) for name in ("Test.py", "test.py")]
    dirs = [
        ("040000", "tree", tree(("100644", "blob", blob, leaf)), dirname)
        for dirname, leaf in (("Dir", "a"), ("dir", "b"))
    ]
    base = git(repo, "commit-tree", tree(target), "-m", "base")
    tasks = {}
    for name, entries in {
        "link": [target, link],
        "case": caps + dirs,
        "submodule": [("160000", "commit", base, "optional")],
    }.items():
        failed = git(repo, "commit-tree", tree(*entries), "-p", base, "-m", name)
        fix = git(repo, "commit-tree", tree(target), "-p", failed, "-m", "future")
        git(repo, "update-ref", f"refs/heads/{name}", fix)
        tasks[name] = task(failed, fix)
    return repo.as_uri(), tasks


def test_unavailable_symlinks_leave_empty_destination(special_trees, tmp_path, monkeypatch):
    url, tasks = special_trees
    out = tmp_path / "work"
    out.mkdir()
    monkeypatch.setattr(workspace, "_supports_symlinks", lambda path: False)
    with pytest.raises(HostFidelityError) as err:
        checkout_workspace(tasks["link"], out, url=url)
    assert err.value.reasons == [{"kind": "symlinks", "paths": ["alias"]}]
    assert list(out.iterdir()) == [] and list(tmp_path.iterdir()) == [out]
    checkout_workspace(tasks["submodule"], out, url=url)
    assert not (out / "optional/.git").exists() and not (out / ".git/modules").exists()


def _temp_supports(probe):
    with tempfile.TemporaryDirectory() as temp:
        return probe(Path(temp))


@pytest.mark.skipif(
    not _temp_supports(workspace._supports_symlinks), reason="Local test filesystem cannot create symlinks"
)
def test_checkout_materializes_real_symlink(special_trees, tmp_path):
    url, tasks = special_trees
    out = checkout_workspace(tasks["link"], tmp_path / "work", url=url)
    assert git(out, "config", "--local", "core.symlinks") == "true"
    assert (out / "alias").is_symlink() and (out / "alias").resolve() == (out / "target.txt").resolve()
    assert git(out, "status", "--porcelain") == ""


def test_case_collisions_include_directory_names(special_trees, tmp_path, monkeypatch):
    url, tasks = special_trees
    out = tmp_path / "work"
    monkeypatch.setattr(workspace, "_case_sensitive", lambda path: False)
    with pytest.raises(HostFidelityError) as err:
        checkout_workspace(tasks["case"], out, url=url)
    (reason,) = err.value.reasons
    assert reason["kind"] == "case_collision"
    assert set(reason["paths"]) == {"Dir", "dir", "Test.py", "test.py"}
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not _temp_supports(workspace._case_sensitive), reason="Local test filesystem folds filename case")
def test_case_sensitive_checkout_keeps_both_spellings(special_trees, tmp_path):
    url, tasks = special_trees
    out = checkout_workspace(tasks["case"], tmp_path / "work", url=url)
    assert all((out / name).is_file() for name in ("Dir/a", "dir/b", "Test.py", "test.py"))
    assert git(out, "status", "--porcelain") == ""


@pytest.mark.parametrize(
    "path",
    [
        "a/trailing.",
        "trailing /a",
        "a/CON",
        "Nul.data",
        "dir/COM1.out",
        "dir/LpT9.log",
        "aux.d/x",
        "CONIN$",
        "a<b",
        "a>b",
        "a:b",
        'a"b',
        "a|b",
        "a?b",
        "a*b",
        "a\\b",
        "a\tb",
        "a/\x1fb",
    ],
)
def test_windows_unrepresentable_names(path):
    assert workspace.invalid_windows_path(path)


@pytest.mark.parametrize("path", ["a.b", ".gitignore", "con_fig.py", "COM10", "auxiliary.d/x"])
def test_ordinary_windows_names(path):
    assert not workspace.invalid_windows_path(path)


def test_tree_reports_every_kind_with_bounded_examples():
    entries = [(b"040000 tree", b"Dir"), (b"040000 tree", b"dir"), (b"120000 blob", b"alias")]
    entries.extend((b"100644 blob", f"invalid{i}.".encode()) for i in range(12))
    tree = b"".join(mode + b" " + b"a" * 40 + b"\t" + path + b"\0" for mode, path in entries)
    with pytest.raises(HostFidelityError) as err:
        workspace._check_tree(tree, symlinks=False, case_sensitive=False, windows=True)
    reasons = err.value.reasons
    assert {r["kind"] for r in reasons} == {"symlinks", "case_collision", "windows_name"}
    assert all(0 < len(r["paths"]) <= workspace.MAX_PATH_EXAMPLES for r in reasons)
    workspace._check_tree(tree, symlinks=True, case_sensitive=True, windows=False)


def test_capable_filesystem_explicitly_enables_git_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "_supports_symlinks", lambda path: True)
    monkeypatch.setattr(workspace, "_case_sensitive", lambda path: True)
    tree = b"120000 blob hash\tAlias\0" + b"100644 blob hash\talias\0"
    calls = []

    def fake_git(path, *args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, tree if args[0] == "ls-tree" else "")

    monkeypatch.setattr(workspace, "run_git", fake_git)
    workspace._check_host_tree(tmp_path, "a" * 40, tmp_path / "new")
    assert calls[-1] == ("config", "--local", "core.symlinks", "true")


def test_dirty_checkout_is_not_published(history, tmp_path, monkeypatch):
    url, record, *_ = history
    original = workspace.run_git

    def leave_dirty(path, *args, **kwargs):
        result = original(path, *args, **kwargs)
        if args[0] == "checkout":
            (path / "untracked").touch()
        return result

    monkeypatch.setattr(workspace, "run_git", leave_dirty)
    with pytest.raises(WorkspaceError, match=r"Dirty worktree after checkout:\n\?\? untracked"):
        checkout_workspace(record, tmp_path / "work", url=url)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("options", "expected"), [({}, 1800), ({"timeout": 357}, 357)])
def test_only_fetch_and_checkout_receive_extended_timeout(history, tmp_path, monkeypatch, options, expected):
    url, record, *_ = history
    original = subprocess.run
    calls = []

    def capture(cmd, **kwargs):
        calls.append((cmd[3], kwargs["timeout"]))
        return original(cmd, **kwargs)

    monkeypatch.setattr(workspace.subprocess, "run", capture)
    checkout_workspace(record, tmp_path / "work", url=url, **options)
    assert {op for op, limit in calls if limit == expected} == {"fetch", "checkout"}
    assert all(limit == 120 for op, limit in calls if op not in ("fetch", "checkout"))


@pytest.mark.parametrize("operation", ["fetch", "checkout"])
def test_timeout_has_distinct_error_and_cleans_staging(history, tmp_path, monkeypatch, operation):
    url, record, *_ = history
    original = subprocess.run

    def expire(cmd, **kwargs):
        if cmd[3] == operation:
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        return original(cmd, **kwargs)

    monkeypatch.setattr(workspace.subprocess, "run", expire)
    with pytest.raises(WorkspaceTimeoutError, match=rf"git {operation} .*timed out after 321s"):
        checkout_workspace(record, tmp_path / "work", url=url, timeout=321)
    assert not list(tmp_path.iterdir())
