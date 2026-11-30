import base64
from dataclasses import replace
import hashlib
import json
import os
import subprocess

import pytest

from agents.ci import outer_loop as outer
from agents.ci.github_api import GitHubAPI
from agents.ci.task import Task
from agents.ci.workspace import checkout_workspace, verify_workspace


@pytest.mark.parametrize(
    "trigger",
    [
        "on: push",
        "on: [push, pull_request]",
        "on: [ pull_request ]",
        '"on": pull_request',
        "'on': push",
        "on: # yamllint disable-line rule:truthy\n  push:\n    branches: [main]\n    paths-ignore:\n      - NEWS",
        "on:\n  schedule:\n    - cron: '0 0 * * *'\n  pull_request:",
        "on:\n- push\n- pull_request",
    ],
)
@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_only_trigger_is_replaced(trigger, eol):
    prefix = "\ufeff# notes\nname: Demo\n".replace("\n", eol)
    suffix = "\n# untouched\njobs:\n  unit:\n    steps:\n      - run: echo on:".replace("\n", eol)
    assert (
        outer.rewrite_trigger(prefix + trigger.replace("\n", eol) + eol + suffix)
        == prefix + "on: push" + eol + suffix
    )


def test_trigger_at_eof_and_missing_key():
    assert outer.rewrite_trigger("name: demo\non:\n  push:") == "name: demo\non: push"
    with pytest.raises(ValueError, match="top-level"):
        outer.rewrite_trigger("# on: push\njobs:\n  on: push\n")


def check(status="completed", conclusion="success", name="job", **extra):
    return dict(status=status, conclusion=conclusion, name=name, **extra)


@pytest.mark.parametrize(
    "bad", ["failure", "timed_out", "cancelled", "action_required", "startup_failure", "stale"]
)
def test_failure_conclusions(bad):
    rows = [check(conclusion=bad), check("queued", None)]
    assert outer.check_verdict(rows, 0) == "failed"
    assert outer.check_verdict(rows, 0, early_failure=False) is None
    assert outer.check_verdict(rows[:1], 0, early_failure=False) == "failed"


def test_check_verdict_no_signal_success_and_timeout():
    assert outer.check_verdict([check(), check(conclusion="skipped")], 0) == "passed"
    assert outer.check_verdict([check(conclusion="skipped"), check(conclusion="neutral")], 0) == "no_signal"
    assert outer.check_verdict([], 299) is None
    assert outer.check_verdict([], 300) == "no_signal"
    assert outer.check_verdict([check("in_progress", None)], 3600) == "timeout"


def git(root, *args, raw=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
    data = subprocess.check_output(
        ["git", "-c", "user.name=fixture", "-c", "user.email=test@example.invalid", *args],
        cwd=root,
        env=env,
        timeout=30,
    )
    return data if raw else data.decode().strip()


@pytest.fixture
def repos(tmp_path, monkeypatch):
    upstream, remote, work = (tmp_path / name for name in ("source", "bare", "workspace"))
    upstream.mkdir()
    git(upstream, "init", "--template=", "-b", "main")
    git(upstream, "config", "uploadpack.allowAnySHA1InWant", "true")
    git(upstream, "commit", "--allow-empty", "-m", "root")
    git(upstream, "commit", "--allow-empty", "-m", "parent")
    wf = upstream / ".github/workflows"
    wf.mkdir(parents=True)
    for name, body in {
        "ci.yml": "on: pull_request\n",
        "extra.yml": "on: push\n",
        "shared.yml": "on: workflow_call\njobs:\n  sub:\n    uses: './.github/workflows/sub.yml'\n",
        "sub.yml": "on: workflow_call\n",
    }.items():
        (wf / name).write_bytes(body.encode())
    for name in ("edit", "remove", ".gitignore"):
        (upstream / name).write_bytes(b"ignore-me\n")
    git(upstream, "add", "-A")
    git(upstream, "commit", "-m", "failed")
    sha = git(upstream, "rev-parse", "HEAD")
    git(upstream, "commit", "--allow-empty", "-m", "fix")
    t = Task(
        "crb-demo",
        "crb",
        "dev",
        "python",
        "user/demo",
        sha,
        "2024-01-01T00:00:00Z",
        ".github/workflows/ci.yml",
        None,
        None,
        None,
        None,
        "logs/demo.txt",
        git(upstream, "rev-parse", "HEAD"),
    )
    git(tmp_path, "clone", "--bare", upstream.as_uri(), str(remote))
    checkout_workspace(t, work, url=upstream.as_uri())
    (work / "edit").write_bytes(b"working copy\n")
    git(work, "add", "edit")
    git(work, "update-index", "--assume-unchanged", "edit")
    (work / "edit").write_bytes(b"final edit\n")
    (work / "remove").unlink()
    (work / "new").write_bytes(b"new\n")
    (work / "ignore-me").write_bytes(b"private\n")
    (work / t.workflow_path).write_bytes(b"agent edits\n")
    (work / ".github/workflows/shared.yml").write_bytes(b"untrusted replacement\n")
    monkeypatch.setattr(outer, "_remote_url", lambda target: remote.as_uri())
    workflow = (
        "name: Demo\r\non: [pull_request]\r\njobs:\r\n  main:\r\n    uses: ./.github/workflows/shared.yml\r\n"
    )
    return t, work, remote, workflow


def snapshot(work):
    status = git(work, "--no-optional-locks", "status", "--porcelain")
    files = {
        p.relative_to(work).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in work.rglob("*")
        if p.is_file()
    }
    return (
        status,
        git(work, "rev-parse", "HEAD"),
        git(work, "cat-file", "--batch-all-objects", "--batch-check"),
        files,
    )


class Clock:
    def __init__(self):
        self.now = 1000

    def __call__(self):
        return self.now

    def sleep(self, delay):
        self.now += delay


def run(repos, exchange, run_id="one", token="synthetic-evaluator-value", **kwargs):
    t, work, _, workflow = repos
    clock = Clock()
    return outer.run_outer_loop(
        t,
        work,
        workflow,
        "eval/demo",
        run_id,
        org="eval",
        token=token,
        api=GitHubAPI(token, exchange=exchange, clock=clock, sleep=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
        interval=2,
        **kwargs,
    )


def test_local_push_snapshot_poll_pages_and_no_credentials(repos, monkeypatch, capsys):
    t, work, remote, workflow = repos
    before = snapshot(work)
    token = "fake-private-eval-token"
    encoded = base64.b64encode(("x-access-token:" + token).encode()).decode()
    orig = outer._git
    pushes = []

    def spy(directory, *args, **kwargs):
        assert all(token not in a and encoded not in a for a in args)
        if args[0] == "push":
            pushes.append(kwargs["extra_env"])
            assert not any(arg.startswith(("--force", "+")) for arg in args)
            for p in directory.rglob("*"):
                if p.is_file():
                    body = p.read_bytes()
                    assert token.encode() not in body and encoded.encode() not in body
        return orig(directory, *args, **kwargs)

    monkeypatch.setattr(outer, "_git", spy)
    pages = []

    def exchange(method, path, payload, credential, timeout):
        assert method == "GET" and credential == token
        pages.append(path)
        if len(pages) == 1:
            return 429, {"Retry-After": "1"}, {}
        rows = (
            [check(conclusion="skipped")] * 100
            if path.endswith("page=1")
            else [
                check(
                    name="test " + token + encoded,
                    details_url="https://github.com/eval/demo/actions/runs/17/job/23",
                )
            ]
        )
        return 200, {}, dict(total_count=101, check_runs=rows)

    result = run(repos, exchange, token=token)
    assert result["verdict"] == "passed" and result["conclusions"] == {"skipped": 100, "success": 1}
    assert result["polls"] == 1 and result["elapsed_seconds"] == 1 and result["first_check"]
    assert result["actions_url"] == "https://github.com/eval/demo/actions/runs/17"
    assert len(pages) == 3 and pages[-1].endswith("page=2")
    sha = result["sha"]
    assert git(remote, "rev-parse", result["branch"]) == sha
    assert git(remote, "show", "-s", "--format=%P", sha) == t.failed_sha
    identity = git(remote, "show", "-s", "--format=%an|%ae|%cn|%ce", sha)
    assert (
        identity
        == "Noema CI Eval|noema-ci-eval@users.noreply.github.com|Noema CI Eval|noema-ci-eval@users.noreply.github.com"
    )
    assert git(remote, "show", "-s", "--format=%s", sha) == f"Evaluate {t.id} (one)"
    assert git(remote, "show", f"{sha}:edit") == "final edit" and git(remote, "show", f"{sha}:new") == "new"
    files = git(remote, "ls-tree", "-r", "--name-only", sha).splitlines()
    assert not {"remove", "ignore-me", ".github/workflows/extra.yml"}.intersection(files)
    assert {".github/workflows/shared.yml", ".github/workflows/sub.yml"} <= set(files)
    assert git(remote, "show", f"{sha}:.github/workflows/shared.yml", raw=True) == git(
        remote, "show", f"{t.failed_sha}:.github/workflows/shared.yml", raw=True
    )
    assert (
        git(remote, "show", f"{sha}:{t.workflow_path}", raw=True) == outer.rewrite_trigger(workflow).encode()
    )
    assert encoded in pushes[0]["GIT_CONFIG_VALUE_0"]
    public = json.dumps(result) + capsys.readouterr().out
    assert token not in public and encoded not in public
    assert before == snapshot(work)
    verify_workspace(work, t)
    assert not list(work.parent.glob(".noema-eval-*"))


def test_references_skip_script_content_and_support_quoted_paths():
    source = (
        'jobs:\n  a:\n    uses: "./.github/workflows/check one.yml" # shared\n'
        "  b:\n    steps:\n      - run: |\n          uses: ./.github/workflows/unused.yml\n"
    )
    assert list(outer._references(source)) == [".github/workflows/check one.yml"]


def test_receiver_rejects_new_shallow_boundary(repos, tmp_path, monkeypatch):
    bare = tmp_path / "empty-bare"
    git(tmp_path, "init", "--bare", "--template=", str(bare))
    git(bare, "config", "receive.shallowUpdate", "false")
    monkeypatch.setattr(outer, "_remote_url", lambda target: bare.as_uri())
    result = run(repos, lambda *a: pytest.fail("rejected push must not poll"))
    assert (result["verdict"], result["reason"]) == ("push_rejected", "shallow_history")
    assert git(bare, "for-each-ref") == ""


def test_existing_branch_at_identical_commit_is_not_success(repos, tmp_path):
    task, _, bare, _ = repos
    scratch = tmp_path / "sender"
    git(tmp_path, "clone", "--no-checkout", bare.as_uri(), str(scratch))
    git(bare, "update-ref", "refs/heads/already-there", task.failed_sha)
    assert outer._push(scratch, "eval/demo", task.failed_sha, "already-there", "dummy") == "branch_exists"
    assert git(bare, "rev-parse", "already-there") == task.failed_sha


def test_branch_created_during_push_is_not_overwritten(repos, monkeypatch):
    t, _, bare, _ = repos
    original = outer._git

    def race(path, *args, **kwargs):
        if args[0] == "push":
            hook = path / ".git/hooks/pre-push"
            with hook.open("ab") as stream:
                stream.write(b'git --git-dir="$RACE_BARE" update-ref "$RACE_REF" "$RACE_SHA"\n')
            kwargs["extra_env"].update(
                RACE_BARE=bare.as_posix(),
                RACE_REF="refs/heads/noema-eval/crb-demo/one",
                RACE_SHA=t.failed_sha,
            )
        return original(path, *args, **kwargs)

    monkeypatch.setattr(outer, "_git", race)
    result = run(repos, lambda *a: pytest.fail("unexpected poll"))
    assert (result["verdict"], result["reason"]) == ("push_rejected", "branch_exists")
    assert git(bare, "rev-parse", result["branch"]) == t.failed_sha


def test_existing_branch_and_unique_run_names(repos):
    t, work, remote, _ = repos
    git(remote, "update-ref", "refs/heads/noema-eval/crb-demo/one", t.failed_sha)
    before = snapshot(work)

    def success(*args):
        return 200, {}, dict(check_runs=[check()])

    rejected = run(repos, success)
    assert (rejected["verdict"], rejected["reason"], rejected["polls"]) == (
        "push_rejected",
        "branch_exists",
        0,
    )
    assert git(remote, "rev-parse", rejected["branch"]) == t.failed_sha
    accepted = run(repos, success, run_id="two")
    assert accepted["verdict"] == "passed" and accepted["branch"] != rejected["branch"]
    assert before == snapshot(work)


@pytest.mark.parametrize(
    ("rows", "kwargs", "expected", "polls"),
    [
        ([], dict(first_wait=5), "no_signal", 4),
        ([check("queued", None)], dict(timeout=5), "timeout", 3),
        ([check(conclusion="failure"), check("queued", None)], {}, "failed", 1),
    ],
)
def test_poll_timings(repos, rows, kwargs, expected, polls):
    result = run(repos, lambda *a: (200, {}, dict(check_runs=rows)), **kwargs)
    assert result["verdict"] == expected and result["polls"] == polls
    assert bool(result["first_check"]) == bool(rows)


def test_late_first_signal_and_wait_for_other_jobs(repos):
    observations = iter(
        [
            [],
            [],
            [],
            [check(conclusion="failure"), check("queued", None)],
            [],
            [check(conclusion="failure"), check()],
        ]
    )

    def exchange(*args):
        return 200, {}, dict(check_runs=next(observations))

    result = run(repos, exchange, first_wait=5, timeout=20, early_failure=False)
    assert result["polls"] == 6 and result["verdict"] == "failed" and result["elapsed_seconds"] == 9


def test_rate_limit_reaching_deadline_is_not_an_empty_check_list(repos):
    result = run(repos, lambda *args: (429, {"retry-after": "20"}, {}), timeout=5)
    assert result["verdict"] == "timeout" and result["first_check"] is None
    assert result["elapsed_seconds"] == 5 and result["polls"] == 1


def test_owner_guard_before_network_and_shallow_rejection(repos, monkeypatch):
    t, work, _, workflow = repos

    def forbidden(*a, **kw):
        pytest.fail("unexpected I/O")

    with monkeypatch.context() as m:
        m.setattr(outer, "_git", forbidden)
        with pytest.raises(ValueError, match="outside"):
            outer.run_outer_loop(t, work, workflow, "upstream/demo", "one", org="eval", api=forbidden)
    original = outer._git

    def reject(path, *args, **kwargs):
        if args[0] == "push":
            return subprocess.CompletedProcess(args, 1, "", "shallow update not allowed fake-private")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(outer, "_git", reject)
    result = run(repos, forbidden, token="fake-private")
    assert result["reason"] == "shallow_history" and result["verdict"] == "push_rejected"
    assert "fake-private" not in repr(result)
    with pytest.raises(ValueError, match="workflow path"):
        outer.run_outer_loop(
            replace(t, workflow_path="../bad"), work, workflow, "eval/demo", "one", org="eval", token="dummy"
        )


def test_eval_token_environment_is_separate_from_admin(repos, monkeypatch):
    t, work, _, workflow = repos
    secret = "synthetic-eval-credential"
    monkeypatch.setenv("CUSTOM_EVALUATOR", secret)
    monkeypatch.setenv("NOEMA_CI_ADMIN_TOKEN", "dummy-admin-not-for-evaluation")

    def authenticate(token, **kwargs):
        assert token == secret
        return GitHubAPI(token, exchange=lambda *a: (200, {}, dict(check_runs=[check()])), **kwargs)

    monkeypatch.setattr(outer, "GitHubAPI", authenticate)
    with pytest.raises(ValueError, match="role"):
        outer.run_outer_loop(
            t, work, workflow, "eval/demo", "one", org="eval", token_env="NOEMA_CI_ADMIN_TOKEN"
        )
    assert (
        outer.run_outer_loop(t, work, workflow, "eval/demo", "one", org="eval", token_env="CUSTOM_EVALUATOR")[
            "verdict"
        ]
        == "passed"
    )


def test_missing_reusable_workflow_preserves_workspace(repos):
    t, work, _, _ = repos
    before = snapshot(work)
    with pytest.raises(ValueError, match="Missing reusable workflow"):
        outer.run_outer_loop(
            t,
            work,
            "on: push\njobs:\n  call:\n    uses: ./.github/workflows/gone.yml\n",
            "eval/demo",
            "one",
            org="eval",
            token="dummy",
        )
    assert before == snapshot(work) and not list(work.parent.glob(".noema-eval-*"))
