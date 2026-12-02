import base64
import hashlib
import json
import os
import subprocess
from dataclasses import replace

import pytest

from agents.ci.bench.task import Task
from agents.ci.environment.workspace import checkout_workspace, verify_workspace
from agents.ci.experiment import outer_loop as outer
from agents.ci.github.github_api import GitHubAPI
from agents.ci.workflow import job_identity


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
        outer.rewrite_trigger(prefix + trigger.replace("\n", eol) + eol + suffix) == prefix + "on: push" + eol + suffix
    )


def test_trigger_at_eof_and_missing_key():
    assert outer.rewrite_trigger("name: demo\non:\n  push:") == "name: demo\non: push"
    with pytest.raises(ValueError, match="top-level"):
        outer.rewrite_trigger("# on: push\njobs:\n  on: push\n")


def check(status="completed", conclusion="success", name="job", **extra):
    return dict(status=status, conclusion=conclusion, name=name, **extra)


@pytest.mark.parametrize("bad", ["failure", "timed_out", "cancelled", "action_required", "startup_failure", "stale"])
def test_failure_conclusions(bad):
    rows = [check(conclusion=bad), check("queued", None)]
    assert outer.check_verdict(rows, 0) == ("failed" if bad == "failure" else None)
    assert outer.check_verdict(rows, 0, early_failure=False) is None
    assert outer.check_verdict(rows[:1], 0, workflow_runs=[check()], early_failure=False) == (
        "failed" if bad == "failure" else "infra"
    )


def test_check_verdict_no_signal_success_and_timeout():
    assert outer.check_verdict([check(), check(conclusion="skipped")], 0, workflow_runs=[check()]) == "passed"
    assert (
        outer.check_verdict([check(conclusion="skipped"), check(conclusion="neutral")], 0, workflow_runs=[check()])
        == "no_signal"
    )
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
        "sub.yml": "on: workflow_call\njobs:\n  nested:\n    runs-on: Ubuntu-latest\n",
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
    monkeypatch.setattr(outer, "_history_url", lambda task: upstream.as_uri())
    workflow = "name: Demo\r\non: [pull_request]\r\njobs:\r\n  main:\r\n    uses: ./.github/workflows/shared.yml\r\n"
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


def run(repos, exchange, run_id="one", token="synthetic-evaluator-value", workflows=None, jobs=None, **kwargs):
    t, work, _, workflow = repos
    clock = Clock()

    def dispatch(method, path, *args):
        assert method == "GET" and "/cancel" not in path
        if "/jobs?" in path:
            return jobs(method, path, *args) if jobs else (200, {}, {"jobs": []})
        if "/actions/runs?" in path:
            if workflows is not None:
                return workflows(method, path, *args)
            return 200, {}, {"workflow_runs": [dict(id=17, status="completed", conclusion="success")]}
        return exchange(method, path, *args)

    return outer.run_outer_loop(
        t,
        work,
        workflow,
        "eval/demo",
        run_id,
        org="eval",
        token=token,
        api=GitHubAPI(token, exchange=dispatch, clock=clock, sleep=clock.sleep),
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
    orig = outer.run_git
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

    monkeypatch.setattr(outer, "run_git", spy)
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
    assert git(remote, "show", f"{sha}:{t.workflow_path}", raw=True) == outer.rewrite_trigger(workflow).encode()
    assert "runs-on: ubuntu-24.04" in git(remote, "show", f"{sha}:.github/workflows/sub.yml")
    assert result["runner_replacements"] == 1 and result["runner_map"] == job_identity.DEFAULT_RUNNER_MAP
    assert encoded in pushes[0]["GIT_CONFIG_VALUE_0"]
    public = json.dumps(result) + capsys.readouterr().out
    assert token not in public and encoded not in public
    assert before == snapshot(work)
    verify_workspace(work, t)
    assert not list(work.parent.glob(".noema-eval-*"))


@pytest.mark.parametrize(
    ("messages", "validity", "verdict", "reason"),
    [
        ([None], False, "passed", None),
        (["Connection reset", None], False, "passed", None),
        (["Remote busy", "Remote still busy"], False, "push_rejected", "remote_rejected"),
        (["noema: branch exists"], False, "push_rejected", "branch_exists"),
        (["permission denied"], False, "push_rejected", "authorization"),
        (["shallow updates not allowed"], False, "push_rejected", "shallow_history"),
        (["Connection reset"], True, "api_error", "transport"),
        (["Remote busy"], True, "push_rejected", "remote_rejected"),
    ],
)
def test_push_retry_record(repos, monkeypatch, messages, validity, verdict, reason):
    token = "synthetic-private-token"
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    original = outer.run_git
    pushes = []

    def fake_git(path, *args, **kwargs):
        if args[0] != "push":
            return original(path, *args, **kwargs)
        header = kwargs["extra_env"]["GIT_CONFIG_VALUE_0"]
        assert header == "Authorization: Basic " + encoded
        message = messages[len(pushes)]
        pushes.append((path, args, kwargs))
        if message is None:
            return subprocess.CompletedProcess(args, 0, "*\t[new branch]", "")
        stderr = "x" * 2500 + f"\n{message}\n{header}\n{token}\n{encoded}\n"
        return subprocess.CompletedProcess(args, 1, "Authorization: Bearer other-secret\nDone", stderr)

    monkeypatch.setattr(outer, "run_git", fake_git)
    state = {"save_push": lambda *args: None} if validity else None
    result = run(
        repos, lambda *a: (200, {}, dict(check_runs=[check()])), token=token, validity=state, deepen_on_rejection=False
    )
    assert (result["verdict"], result["reason"]) == (verdict, reason)
    assert pushes == [pushes[0]] * len(messages)
    assert result["elapsed_seconds"] == (3 if len(messages) == 2 else 0)
    if validity:
        assert "push_attempts" not in result and "push_output" not in result
    else:
        assert result["push_attempts"] == len(messages)
        failures = [message for message in messages if message is not None]
        if not failures:
            assert "push_output" not in result
        else:
            output = result["push_output"]
            assert len(output) == 2000 and failures[-1] in output and output.endswith("Done")
            assert "[REDACTED:authorization]" in output
            assert all(secret not in json.dumps(result) for secret in (token, encoded, "other-secret"))


def test_job_pages_and_redacted_metadata(repos):
    seen = []
    token = "synthetic-evaluator-value"

    def jobs(method, path, *args):
        assert method == "GET" and "/actions/runs/17/jobs?" in path
        seen.append(path)
        if path.endswith("page=1"):
            batch = [check(name="early")] * 100
        else:
            batch = [
                check(
                    name=token,
                    id=23,
                    html_url="https://github.com/eval/demo/actions/runs/17/job/23?hidden=1",
                    conclusion="failure",
                    labels=["ubuntu-24.04"],
                    steps=[
                        dict(number=1, name="interrupted", conclusion="cancelled"),
                        dict(number=4, name="later", conclusion="failure"),
                        dict(number=2, name=token, conclusion="failure"),
                    ],
                    log="private output",
                )
            ]
        return 200, {}, dict(jobs=batch, total_count=101)

    result = run(repos, lambda *a: (200, {}, dict(check_runs=[check()])), jobs=jobs)
    assert len(seen) == 2 and len(result["jobs"]) == 101 and result["job_errors"] == 0
    assert result["jobs"][-1] == dict(
        name="[REDACTED]",
        status="completed",
        conclusion="failure",
        labels=["ubuntu-24.04"],
        failed_step="[REDACTED]",
        failed_step_number=2,
        id=23,
        html_url="https://github.com/eval/demo/actions/runs/17/job/23",
        created_at=None,
        started_at=None,
        completed_at=None,
    )
    assert result["runner_labels"] == ["ubuntu-24.04"] and result["jobs"][0]["failed_step"] is None


def test_jobs_error_preserves_verdict(repos):
    result = run(repos, lambda *a: (200, {}, dict(check_runs=[check()])), jobs=lambda *a: (403, {}, {}))
    assert result["verdict"] == "passed" and result["jobs"] is None and result["job_errors"] == 1


@pytest.mark.parametrize(
    "exclude",
    [
        "exclude:\n          - os: PLATFORM\n            py: '3.8'",
        "exclude: [{os: PLATFORM, py: '3.8'}]",
    ],
)
def test_exclude_matches_the_pinned_matrix_axis(exclude):
    template = (
        "jobs:\n  test:\n    runs-on: ${{ matrix.os }}\n    strategy:\n      matrix:\n"
        "        os: [PLATFORM, windows-latest]\n        py: ['3.8', '3.12']\n        " + exclude + "\n"
    )
    workflow = template.replace("PLATFORM", "ubuntu-latest")
    assert outer.rewrite_runners(workflow, job_identity.DEFAULT_RUNNER_MAP) == (
        template.replace("PLATFORM", "ubuntu-24.04"),
        2,
        0,
    )


def test_runner_replacements_preserve_every_other_byte():
    template = """name: ubuntu-latest
jobs:
  direct:
    runs-on: 'PIN' # ubuntu-latest
    name: ubuntu-latest
    if: runner.os == 'ubuntu-latest'
    steps:
      - run: |
          runs-on: ubuntu-latest
  list:
    runs-on:
      - PIN
      - windows-latest
  inline:
    runs-on: [self-hosted, "PIN", ubuntu-22.04, macos-latest]
  matrix:
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        os: [PIN, windows-latest]
        unrelated: [ubuntu-latest]
        include:
          - language: ubuntu-latest
            os: PIN
          - {os: PIN, note: ubuntu-latest}
  another:
    strategy:
      matrix: {os: [ubuntu-latest]}
    runs-on: ${{ inputs.machine }}
  fallback:
    runs-on: ${{ matrix.os || 'ubuntu-latest' }}
""".replace("\n", "\r\n")
    text = template.replace("PIN", "Ubuntu-Latest")
    assert outer.rewrite_runners(text, job_identity.DEFAULT_RUNNER_MAP) == (
        template.replace("PIN", "ubuntu-24.04"),
        6,
        2,
    )
    assert outer.rewrite_runners(text, {}) == (text, 0, 0)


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
    result = run(repos, lambda *a: pytest.fail("rejected push must not poll"), deepen_on_rejection=False)
    assert (result["verdict"], result["reason"]) == ("push_rejected", "shallow_history")
    assert git(bare, "for-each-ref") == ""
    task, work, _, _ = repos
    before = snapshot(work)
    original = subprocess.run
    operations = []

    def inspect_env(cmd, **kwargs):
        if "--unshallow" in cmd or "push" in cmd:
            operations.append("fetch" if "--unshallow" in cmd else "push")
        if "--unshallow" in cmd:
            assert "GIT_CONFIG_COUNT" not in kwargs["env"]
            assert not any("TOKEN" in k or "AUTH" in k for k in kwargs["env"])
            assert cmd[-1] == task.failed_sha and cmd[-2].startswith("file://")
        return original(cmd, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(subprocess, "run", inspect_env)
        repaired = run(repos, lambda *a: (200, {}, dict(check_runs=[check()])))
    assert operations == ["push", "fetch", "push"]
    assert repaired["deepened"] and repaired["deepen_seconds"] >= 0 and repaired["verdict"] == "passed"
    assert git(bare, "rev-parse", repaired["branch"]) == repaired["sha"]
    assert git(bare, "rev-parse", "--is-shallow-repository") == "false"
    assert snapshot(work) == before and not list(work.parent.glob(".noema-eval-*"))
    verify_workspace(work, task)


def test_existing_branch_at_identical_commit_is_not_success(repos, tmp_path):
    task, _, bare, _ = repos
    scratch = tmp_path / "sender"
    git(tmp_path, "clone", "--no-checkout", bare.as_uri(), str(scratch))
    git(bare, "update-ref", "refs/heads/already-there", task.failed_sha)
    assert outer._push(scratch, "eval/demo", task.failed_sha, "already-there", "dummy") == "branch_exists"
    assert git(bare, "rev-parse", "already-there") == task.failed_sha


def test_branch_created_during_push_is_not_overwritten(repos, monkeypatch):
    t, _, bare, _ = repos
    original = outer.run_git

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

    monkeypatch.setattr(outer, "run_git", race)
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
    result = run(
        repos,
        lambda *a: (200, {}, dict(check_runs=rows)),
        workflows=(lambda *a: (200, {}, {"workflow_runs": []})) if not rows else None,
        **kwargs,
    )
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

    work = iter([[], [], [], [check("in_progress", None)], [check("in_progress", None)], [check(id=7)]])
    result = run(
        repos,
        exchange,
        first_wait=5,
        timeout=20,
        early_failure=False,
        workflows=lambda *a: (200, {}, dict(workflow_runs=next(work))),
        jobs=lambda *a: (200, {}, dict(jobs=[check(name="early", conclusion="failure"), check(name="late")])),
    )
    assert result["polls"] == 6 and result["verdict"] == "failed" and result["elapsed_seconds"] == 9
    assert [j["conclusion"] for j in result["jobs"]] == ["failure", "success"]


def test_rate_limit_reaching_deadline_is_not_an_empty_check_list(repos):
    result = run(repos, lambda *args: (429, {"retry-after": "20"}, {}), timeout=5)
    assert result["verdict"] == "timeout" and result["first_check"] is None
    assert result["elapsed_seconds"] == 5 and result["polls"] == 1


def test_owner_guard_before_network_and_shallow_rejection(repos, monkeypatch):
    t, work, _, workflow = repos

    def forbidden(*a, **kw):
        pytest.fail("unexpected I/O")

    with monkeypatch.context() as m:
        m.setattr(outer, "run_git", forbidden)
        with pytest.raises(ValueError, match="outside"):
            outer.run_outer_loop(t, work, workflow, "upstream/demo", "one", org="eval", api=forbidden)
    original = outer.run_git

    def reject(path, *args, **kwargs):
        if args[0] == "push":
            return subprocess.CompletedProcess(args, 1, "", "shallow update not allowed fake-private")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(outer, "run_git", reject)
    result = run(repos, forbidden, token="fake-private", deepen_on_rejection=False)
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
        return GitHubAPI(
            token,
            exchange=lambda *a: (200, {}, dict(check_runs=[check()], workflow_runs=[check()])),
            **kwargs,
        )

    monkeypatch.setattr(outer, "GitHubAPI", authenticate)
    with pytest.raises(ValueError, match="role"):
        outer.run_outer_loop(t, work, workflow, "eval/demo", "one", org="eval", token_env="NOEMA_CI_ADMIN_TOKEN")
    assert (
        outer.run_outer_loop(t, work, workflow, "eval/demo", "one", org="eval", token_env="CUSTOM_EVALUATOR")["verdict"]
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


def observe_timeline(workflows, checks, jobs=lambda t: [], *, lookup=None, now=1000, **kwargs):
    clock = Clock()
    clock.now = now
    start = clock()
    requests = []

    def exchange(method, path, *args):
        assert method == "GET" and "/cancel" not in path
        requests.append((clock() - start, path))
        if "/jobs?" in path:
            return 200, {}, {"jobs": jobs(clock() - start)}
        if "/actions/runs?" in path:
            rows = workflows(clock() - start)
            return (404, {}, {}) if rows is None else (200, {}, {"workflow_runs": rows})
        if "/actions/runs/" in path:
            return lookup(clock() - start, int(path.rsplit("/", 1)[1])) if lookup else (404, {}, {})
        return 200, {}, {"check_runs": checks(clock() - start)}

    result = outer.observe_commit(
        "eval/demo",
        "b" * 40,
        token="fixture",
        clock=clock,
        sleep=clock.sleep,
        api=GitHubAPI("fixture", exchange=exchange, clock=clock, sleep=clock.sleep),
        **kwargs,
    )
    return result, requests


def test_five_hour_run_with_adaptive_polling_and_no_deadline():
    def runs(t):
        if t < 10800:
            return [check("queued", None, id=1)]
        if t < 18000:
            return [check("in_progress", None, id=1)]
        return [check(id=1)]

    result, requests = observe_timeline(runs, lambda t: [check()] if t >= 18000 else [], timeout=60, interval=30)
    times = [t for t, path in requests if "/actions/runs?" in path]
    assert result["verdict"] == "passed" and times[-1] >= 18000
    assert len(times) == result["polls"] < 200
    assert {b - a for a, b in zip(times, times[1:])} == {30, 60, 120}


def test_unresolved_checks_get_fresh_timeout_after_queue():
    result, _ = observe_timeline(
        lambda t: [check("waiting", None, id=9)] if t < 100 else [check(id=9)],
        lambda t: [check("queued", None)],
        interval=5,
        timeout=10,
    )
    assert (result["verdict"], result["elapsed_seconds"]) == ("timeout", 110)


@pytest.mark.parametrize("conclusion", ["cancelled", "timed_out", "startup_failure", "stale", "action_required"])
def test_github_infrastructure_reason_and_failure_priority(conclusion):
    runs = lambda t: [check(conclusion=conclusion, id=1)]
    result, _ = observe_timeline(runs, lambda t: [check(conclusion=conclusion)])
    assert (result["verdict"], result["reason"]) == ("infra", "github_" + conclusion)
    result, _ = observe_timeline(
        runs,
        lambda t: [check(conclusion=conclusion)],
        lambda t: [check(conclusion="failure"), check(conclusion="cancelled")],
    )
    assert (result["verdict"], result["reason"]) == ("failed", None)


@pytest.mark.parametrize("gone", [[], None])
def test_observed_run_disappears(gone):
    result, requests = observe_timeline(lambda t: [check("requested", None, id=5)] if t == 0 else gone, lambda t: [])
    assert (result["verdict"], result["reason"]) == ("infra", "run_missing")
    assert any(path.endswith("/actions/runs/5") for _, path in requests)


def test_reattached_sha_with_no_run_requires_two_empty_reads():
    result, requests = observe_timeline(lambda t: [], lambda t: [], reattach=True)
    assert (result["verdict"], result["reason"], result["polls"]) == ("infra", "run_missing", 2)
    assert [t for t, _ in requests] == [0, 30] and all("head_sha=" in path for _, path in requests)


@pytest.mark.parametrize("confirm_status", [200, 502])
def test_transient_list_omission_is_confirmed_by_id(confirm_status):
    def listed(t):
        if t == 2:
            return [check(id=9)]
        return [check("queued", None, id=5) if t == 0 else check(id=5), check(id=9)]

    def lookup(t, number):
        assert t == 2 and number == 5
        return confirm_status, {}, check("in_progress", None, id=5)

    result, requests = observe_timeline(listed, lambda t: [check()], interval=2, lookup=lookup)
    assert result["verdict"] == "passed" and result["polls"] == 3
    assert [p for _, p in requests if p.endswith("/actions/runs/5")] == ["/repos/eval/demo/actions/runs/5"]


def test_reattach_confirms_each_previously_recorded_run():
    previous = [check("queued", None, id=number) for number in (2, 7)]
    result, requests = observe_timeline(
        lambda t: [],
        lambda t: [check()],
        previous_runs=previous,
        reattach=True,
        lookup=lambda t, n: (200, {}, check(id=n)),
    )
    assert result["verdict"] == "passed" and {r["id"] for r in result["workflow_runs"]} == {2, 7}
    assert all(any(p.endswith("/actions/runs/" + str(n)) for _, p in requests) for n in (2, 7))


@pytest.mark.parametrize("missing", [False, True])
def test_reattached_timing_uses_last_github_completion(missing):
    pushed = 1704067200  # 2024-01-01 00:00 UTC
    early, late = "2024-01-01T00:02:00Z", "2024-01-01T00:05:00Z"
    runs = [
        check(
            id=8,
            created_at="2024-01-01T00:00:15Z",
            run_started_at="2024-01-01T00:01:00Z",
            updated_at=None if missing else late,
        ),
        check(id=3, updated_at=early),
    ]
    job = check(created_at="2024-01-01T00:00:16Z", started_at=early, completed_at=late)
    result, _ = observe_timeline(
        lambda t: runs,
        lambda t: [check()],
        lambda t: [job],
        reattach=True,
        start=pushed,
        now=pushed + 300 + 7200,
    )
    assert (result["ended"], result["elapsed_seconds"]) == ((None, None) if missing else (late, 300))
    for key in ("created_at", "run_started_at", "updated_at"):
        assert result["workflow_runs"][0][key] == runs[0][key]
    for key in ("created_at", "started_at", "completed_at"):
        assert result["jobs"][0][key] == job[key]


def test_reattach_accepts_a_run_on_second_lookup():
    result, _ = observe_timeline(
        lambda t: [] if t == 0 else [check(id=5)], lambda t: [check()], reattach=True, interval=20, timeout=10
    )
    assert result["verdict"] == "passed" and result["polls"] == 2


def test_completed_run_uses_jobs_when_checks_lag_and_ranks_infra_reasons():
    result, _ = observe_timeline(
        lambda t: [check(id=1)], lambda t: [], lambda t: [check(conclusion="failure")], timeout=3, interval=1
    )
    assert result["verdict"] == "failed"
    result, _ = observe_timeline(
        lambda t: [check(conclusion="stale", id=1)],
        lambda t: [check(conclusion="timed_out")],
        lambda t: [check(conclusion="cancelled")],
    )
    assert (result["verdict"], result["reason"]) == ("infra", "github_cancelled")


@pytest.mark.parametrize("finish,expected", [(8, "pending"), (2, "passed")])
def test_detach_only_an_active_run(finish, expected):
    result, _ = observe_timeline(
        lambda t: [check("pending", None, id=5)] if t < finish else [check(id=5)],
        lambda t: [check()],
        interval=2,
        detach_after=5,
        timeout=2,
    )
    assert result["verdict"] == expected and result["workflow_runs"][0]["id"] == 5


def observe(exchange, *, timeout=10, first_wait=3):
    clock = Clock()
    api = GitHubAPI("dummy-only", exchange=exchange, clock=clock, sleep=clock.sleep)
    return outer._observe(api, "eval/demo", "a" * 40, clock, clock.sleep, 2, timeout, first_wait, True)


def test_needs_workflow_barrier_and_workflow_pages(repos):
    rounds = []

    def workflows(method, path, *args):
        assert "head_sha=" in path
        if path.endswith("page=1"):
            rounds.append(path)
            return 200, {}, {"workflow_runs": [dict(check(), id=1)], "total_count": 2}
        status = check("in_progress", None) if len(rounds) == 1 else check(conclusion="failure")
        return (
            200,
            {},
            {
                "workflow_runs": [dict(status, id=2, html_url="https://github.com/eval/demo/actions/runs/2")],
                "total_count": 2,
            },
        )

    def checks(*args):
        rows = [check()] if len(rounds) == 1 else [check(), check(conclusion="failure", name="dependent")]
        return 200, {}, {"check_runs": rows}

    result = run(repos, checks, workflows=workflows)
    assert result["polls"] == 2 and result["verdict"] == "failed"
    assert [r["id"] for r in result["workflow_runs"]] == [1, 2]
    assert (
        result["actions_url"] == result["workflow_runs"][1]["html_url"] == "https://github.com/eval/demo/actions/runs/2"
    )


@pytest.mark.parametrize(
    ("workflow", "checks", "elapsed", "expected"),
    [
        ([], [check()], 5, None),
        ([check("queued", None)], [], 5, None),
        ([check()], [], 0, None),
        ([check(conclusion="startup_failure")], [], 0, "infra"),
        ([check()], [check(conclusion="neutral")], 0, "no_signal"),
        ([check("in_progress", None)], [check(conclusion="failure")], 0, "failed"),
    ],
)
def test_workflow_required_for_terminal_verdict(workflow, checks, elapsed, expected):
    assert outer.check_verdict(checks, elapsed, workflow_runs=workflow, first_wait=2) == expected


def test_transient_poll_errors_recover_and_leave_result(repos):
    checks = iter([OSError("fake-private"), TimeoutError("fake-private"), 503, 200])

    def exchange(*args):
        reply = next(checks)
        if isinstance(reply, Exception):
            raise reply
        return reply, {}, {"check_runs": [check()]}

    result = run(repos, exchange, timeout=20, token="fake-private")
    assert result["verdict"] == "passed" and result["poll_errors"] == 3 and result["polls"] == 4
    assert result["sha"] and result["branch"] and "fake-private" not in repr(result)


@pytest.mark.parametrize("status", [401, 403, 404])
def test_permanent_api_error_keeps_pushed_identity(repos, status):
    def denied(*args):
        return status, {"X-RateLimit-Reset": "3600"}, {}

    result = run(repos, denied)
    assert (result["verdict"], result["reason"], result["poll_errors"]) == ("api_error", f"http_{status}", 1)
    assert result["sha"] == git(repos[2], "rev-parse", result["branch"])
    assert result["workflow_runs"][0]["id"] == 17


def test_persistent_outage_uses_total_deadline():
    verdict, reason, _, _, _, polls, errors = observe(lambda *a: (502, {}, {}), timeout=7, first_wait=3)
    assert (verdict, reason, polls, errors) == ("timeout", None, 4, 4)


def test_excessive_rate_wait_does_not_retry_before_reset():
    verdict, reason, _, _, _, polls, errors = observe(
        lambda *a: (403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1600"}, {}), timeout=7
    )
    assert (verdict, reason, polls, errors) == ("timeout", None, 1, 1)


def test_deepen_failure_removes_scratch_without_second_push(repos, monkeypatch):
    _, work, _, _ = repos
    before = snapshot(work)
    attempts = []

    def push(*args):
        attempts.append(args[2])
        return "shallow_history"

    monkeypatch.setattr(outer, "_push", push)
    monkeypatch.setattr(outer, "_history_url", lambda t: (work.parent / "absent").as_uri())
    result = run(repos, lambda *a: pytest.fail("rejected candidate must not poll"))
    assert (result["verdict"], result["reason"], result["deepened"]) == (
        "push_rejected",
        "deepen_failed",
        False,
    )
    assert len(attempts) == 1 and snapshot(work) == before and not list(work.parent.glob(".noema-eval-*"))


def test_only_one_deepening_attempt_and_duration_recorded(repos, monkeypatch):
    task, work, _, workflow = repos
    clock, pushes = Clock(), []

    def reject(scratch, target, sha, branch, token):
        pushes.append((scratch, sha, branch))
        return "shallow_history"

    def deepen(scratch, record):
        assert scratch == pushes[0][0] and record == task
        clock.sleep(7)
        return True

    monkeypatch.setattr(outer, "_push", reject)
    monkeypatch.setattr(outer, "_deepen", deepen)
    result = outer.run_outer_loop(
        task,
        work,
        workflow,
        "eval/demo",
        "one",
        org="eval",
        token="synthetic-value",
        api=object(),
        clock=clock,
        sleep=clock.sleep,
    )
    assert len(pushes) == 2 and pushes[0] == pushes[1]
    assert (result["reason"], result["deepened"], result["deepen_seconds"], result["polls"]) == (
        "shallow_history",
        True,
        7,
        0,
    )
