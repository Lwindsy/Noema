import os
import subprocess

import pytest

from agents.ci.task import Task
from agents.ci.workspace import WorkspaceError, checkout_workspace, verify_workspace


def git(repo, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", LC_ALL="C")
    return subprocess.run(
        ["git", "-c", "user.name=CI Test", "-c", "user.email=ci@example.invalid", *args],
        cwd=repo, env=env, check=True, capture_output=True, encoding="utf-8", timeout=30,
    ).stdout.strip()


def commit(repo, name):
    (repo / name).write_text(name + "\n", encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-m", name)
    return git(repo, "rev-parse", "HEAD")


def task(failed, fix):
    return Task(
        id="fixture", source="crb", split="dev", language="python", repo="owner/example",
        failed_sha=failed, failed_at="2025-01-01T00:00:00Z", workflow_path="ci.yml",
        job_name=None, step_name=None, repro_command=None, env=None,
        log_snapshot="logs/fixture.txt", reference_fix_sha=fix,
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
