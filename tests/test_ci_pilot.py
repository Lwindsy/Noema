import ast
import base64
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Barrier, Lock

import pytest

from agents.ci import cli, outer_loop, pilot
from agents.ci.github_api import GitHubAPI
from agents.ci.task import Task, write_tasks
from agents.ci.workspace import HostFidelityError, WorkspaceTimeoutError, checkout_workspace


SECRET = "dummy-only-evaluation-token"
FIXED = "synthetic reference repair payload"
PATCH = "diff --git a/item b/item\n--- a/item\n+++ b/item\n@@ -1 +1 @@\n-before\n+" + FIXED + "\n"
WORKFLOW = "on: pull_request\njobs: {}\n"


def record(key, repo="source/project"):
    return Task(
        key,
        "crb",
        "dev",
        "python",
        repo,
        "a" * 40,
        "2024-01-01T00:00:00Z",
        ".github/workflows/test.yml",
        None,
        None,
        None,
        None,
        "logs/demo",
        "b" * 40,
    )


def git(path, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    return subprocess.check_output(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", *args],
        cwd=path,
        env=env,
        timeout=30,
        encoding="utf-8",
    ).strip()


def setup_batch(tmp, tasks, monkeypatch):
    monkeypatch.setattr(pilot, "_history_url", lambda task: (tmp / "source").as_uri())
    root, work, out = (tmp / k for k in ("import", "pilot-work", "results"))
    for sub in ("tasks", "oracle", "workflows"):
        (root / sub).mkdir(parents=True)
    write_tasks(root / "tasks/dev.jsonl", tasks)
    targets = {}
    for t in tasks:
        (root / "oracle" / (t.id + ".json")).write_text(json.dumps({"diff": PATCH}), encoding="utf-8")
        (root / "workflows" / (t.id + ".yml")).write_bytes(WORKFLOW.encode())
        target = "eval/" + t.repo.split("/")[1]
        targets.setdefault(target, []).append({"repo": t.repo, "task_id": t.id})
    plan = {"org": "eval", "forks": [dict(target=k, tasks=v, state="ready") for k, v in targets.items()]}
    monkeypatch.setenv("TEST_PILOT_TOKEN", SECRET)
    return dict(
        task_ids=[t.id for t in tasks],
        import_dir=root,
        plan=plan,
        workspace_root=work,
        results_dir=out,
        token_env="TEST_PILOT_TOKEN",
        org="eval",
        reference="patch",
    )


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("n", [0, 2, 3, 5])
def test_repository_sampling(n):
    tasks = [
        record("a", "one/Repo"),
        record("b", "two/repo"),
        record("c", "one/R"),
        record("d", "three/r"),
        record("e", "three/extra"),
    ]
    ids = pilot.sample_tasks(tasks, n, 9)
    names = {t.id: t.repo.split("/")[1].casefold() for t in tasks}
    assert len(ids) == len(set(ids)) == n
    assert len({names[k] for k in ids[:3]}) == min(3, n)
    assert ids == pilot.sample_tasks(list(reversed(tasks)), n, 9)


def test_only_dev_before_any_checkout(tmp_path, monkeypatch):
    tasks = [record("ok"), replace(record("no"), split="test")]
    with pytest.raises(ValueError, match="development"):
        pilot.sample_tasks(tasks, 1, 0)
    args = setup_batch(tmp_path, tasks, monkeypatch)
    monkeypatch.setattr(pilot, "checkout_workspace", lambda *a, **k: pytest.fail("unexpected checkout"))
    with pytest.raises(ValueError, match="development"):
        pilot.run_pilot(**args)
    write_tasks(args["import_dir"] / "tasks/dev.jsonl", tasks[:1])
    with pytest.raises(ValueError, match="outside"):
        pilot.run_pilot(**args)
    assert not args["results_dir"].exists()


@pytest.fixture
def integration(tmp_path, monkeypatch):
    src = tmp_path / "source"
    src.mkdir()
    git(src, "init", "--template=", "-b", "main")
    git(src, "config", "uploadpack.allowAnySHA1InWant", "true")
    git(src, "commit", "--allow-empty", "-m", "parent")
    (src / "item").write_bytes(b"before\n")
    (src / "obsolete").write_bytes(b"old\n")
    git(src, "add", "item", "obsolete")
    git(src, "commit", "-m", "failed")
    task = replace(record("demo"), failed_sha=git(src, "rev-parse", "HEAD"))
    bare = tmp_path / "receiver"
    git(tmp_path, "init", "--bare", "--template=", "-b", "main", str(bare))
    (src / "item").write_bytes(b"commit replacement\n")
    (src / "obsolete").unlink()
    (src / "only-in-commit").write_bytes(b"added\n")
    wf = src / task.workflow_path
    wf.parent.mkdir(parents=True)
    wf.write_bytes(b"on: pull_request\n# reference version\n")
    git(src, "add", "-A")
    git(src, "commit", "-m", "repair")
    task = replace(task, reference_fix_sha=git(src, "rev-parse", "HEAD"))
    args = setup_batch(tmp_path, [task], monkeypatch)
    extra = (
        "diff --git a/new-file b/new-file\nnew file mode 100644\n--- /dev/null\n+++ b/new-file\n"
        "@@ -0,0 +1 @@\n+added\n"
        "diff --git a/obsolete b/obsolete\ndeleted file mode 100644\n--- a/obsolete\n+++ /dev/null\n"
        "@@ -1 +0,0 @@\n-old\n"
    )
    (args["import_dir"] / "oracle" / (task.id + ".json")).write_text(
        json.dumps({"diff": PATCH + extra}), encoding="utf-8"
    )

    def checkout(rec, dest, *, timeout):
        return checkout_workspace(rec, dest, url=src.as_uri(), timeout=timeout)

    monkeypatch.setattr(pilot, "checkout_workspace", checkout)
    monkeypatch.setattr(outer_loop, "_remote_url", lambda target: bare.as_uri())
    monkeypatch.setattr(outer_loop, "_history_url", lambda task: src.as_uri())

    def exchange(method, path, payload, token, timeout):
        assert method == "GET" and token == SECRET
        if "/actions/runs?" in path:
            return (
                200,
                {},
                {
                    "workflow_runs": [
                        dict(
                            id=88,
                            created_at="1970-01-01T00:15:00Z",
                            run_started_at="1970-01-01T00:15:20Z",
                            updated_at="1970-01-01T00:16:00Z",
                            status="completed",
                            conclusion="success",
                            html_url="https://github.com/eval/project/actions/runs/88",
                        )
                    ]
                },
            )
        if "/jobs?" in path:
            return (
                200,
                {},
                {
                    "jobs": [
                        dict(
                            name="checks",
                            status="completed",
                            conclusion="success",
                            labels=["ubuntu-24.04"],
                            created_at="1970-01-01T00:15:10Z",
                            started_at="1970-01-01T00:15:20Z",
                            completed_at="1970-01-01T00:15:59Z",
                            steps=[],
                        )
                    ]
                },
            )
        sha = path.split("/commits/")[1].split("/")[0]
        conclusion = "success" if git(bare, "show", f"{sha}:item") == FIXED else "failure"
        return 200, {}, {"check_runs": [dict(status="completed", conclusion=conclusion, name=SECRET + FIXED)]}

    def outer(*a, **kw):
        return outer_loop.run_outer_loop(
            *a,
            **kw,
            clock=lambda: 1000,
            sleep=lambda n: pytest.fail("unexpected wait"),
            api=GitHubAPI(SECRET, exchange=exchange, clock=lambda: 1000),
        )

    monkeypatch.setattr(pilot, "run_outer_loop", outer)
    return args, bare, task


def test_real_local_repair_baseline_and_cli_report(integration, tmp_path, capsys):
    args, bare, task = integration
    ids = tmp_path / "ids"
    assert (
        cli.main(
            [
                "pilot",
                "sample",
                "--tasks",
                str(args["import_dir"] / "tasks/dev.jsonl"),
                "-n",
                "1",
                "--seed",
                "7",
                "--out",
                str(ids),
            ]
        )
        == 0
    )
    assert ids.read_text().splitlines() == [task.id]
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(args["plan"]), encoding="utf-8")
    assert (
        cli.main(
            [
                "pilot",
                "run",
                "--reference",
                "patch",
                "--task-file",
                str(ids),
                "--import-dir",
                str(args["import_dir"]),
                "--plan",
                str(plan_file),
                "--org",
                "eval",
                "--eval-token-env",
                "TEST_PILOT_TOKEN",
                "--results-dir",
                str(args["results_dir"]),
                "--with-baseline",
            ]
        )
        == 0
    )
    path = args["results_dir"] / "results.jsonl"
    (result,) = rows(path)
    assert (result["verdict"], result["baseline"]["verdict"]) == ("passed", "failed")
    for arm, want in ((result, FIXED), (result["baseline"], "before")):
        assert arm["ended"] == "1970-01-01T00:16:40Z" and arm["elapsed_seconds"] == 0
        assert arm["workflow_runs"][0]["updated_at"] == "1970-01-01T00:16:00Z"
        assert arm["jobs"][0]["completed_at"] == "1970-01-01T00:15:59Z"
        assert git(bare, "show", arm["branch"] + ":item") == want
        assert git(bare, "rev-parse", arm["branch"] + "^") == task.failed_sha
        assert git(bare, "show", arm["branch"] + ":" + task.workflow_path).startswith("on: push")
        entries = git(bare, "ls-tree", "-r", "--name-only", arm["branch"]).splitlines()
        assert ("new-file" in entries) == (want == FIXED) and ("obsolete" in entries) == (want == "before")
    assert result["branch"] != result["baseline"]["branch"]
    assert not list((args["import_dir"].parent / "pilot-workspaces").iterdir())
    assert cli.main(["pilot", "report", "--results", str(path), "--out", str(tmp_path / "report")]) == 0
    report = (tmp_path / "report" / "report.md").read_text(encoding="utf-8")
    summary = json.loads((tmp_path / "report" / "summary.json").read_text(encoding="utf-8"))
    assert summary["effective"] == 1 and summary["overall"]["rate"] == 1
    public = report + json.dumps(summary) + path.read_text() + capsys.readouterr().out
    for private in (
        SECRET,
        FIXED,
        "diff --git",
        base64.b64encode(("x-access-token:" + SECRET).encode()).decode(),
    ):
        assert private not in public


@pytest.mark.parametrize("reference,bad_patch", [("both", False), ("both", True), ("commit", False)])
def test_reference_commit_arms_and_isolation(integration, tmp_path, monkeypatch, reference, bad_patch):
    args, bare, task = integration
    src = tmp_path / "source"
    other = tmp_path / "agent"
    checkout_workspace(task, other, url=src.as_uri())
    before = git(src, "show-ref")
    if reference == "commit":
        monkeypatch.setattr(pilot, "_read_patch", lambda *a: pytest.fail("unexpected patch read"))
    if bad_patch:
        (args["import_dir"] / "oracle/demo.json").write_text(
            json.dumps({"diff": PATCH.replace("-before", "-absent")})
        )
    args.update(reference=reference, with_baseline=True)
    outer = pilot.run_outer_loop
    calls = []

    def observe(task, work, *a, **kw):
        assert git(work, "rev-parse", "HEAD") == task.failed_sha
        assert kw["early_failure"] is False
        calls.append(a[-1])
        return outer(task, work, *a, **kw)

    monkeypatch.setattr(pilot, "run_outer_loop", observe)
    (result,) = rows(pilot.run_pilot(**args))
    arms = result["arms"]
    sha = arms["commit"]["sha"]
    assert result["sha"] == sha and result["verdict"] == arms["commit"]["verdict"]
    if reference == "commit":
        assert result["deepened"]
    assert git(bare, "rev-parse", sha + "^") == task.failed_sha
    assert git(bare, "show", sha + ":" + task.workflow_path) == "on: push\njobs: {}"
    assert git(bare, "ls-tree", "-r", sha, "--", "item", "only-in-commit", "obsolete", "new-file") == git(
        src, "ls-tree", "-r", task.reference_fix_sha, "--", "item", "only-in-commit", "obsolete", "new-file"
    )
    assert git(bare, "show", arms["baseline"]["sha"] + ":item") == "before"
    live = [a for a in arms.values() if a.get("sha")]
    assert len({a["branch"] for a in live}) == len(set(calls)) == len(live)
    assert sum(c.endswith("-baseline") for c in calls) == 1
    for arm in live:
        assert arm["checks"] and arm["workflow_runs"] and arm["conclusions"]
        assert arm["jobs"][0]["labels"] == result["runner_labels"] == ["ubuntu-24.04"]
    if reference == "both":
        assert arms["patch"]["verdict"] == ("apply_failed" if bad_patch else "passed")
    else:
        assert "patch" not in arms
    assert not list(args["workspace_root"].iterdir()) and before == git(src, "show-ref")
    for repo in [other, bare]:
        assert task.reference_fix_sha not in git(repo, "cat-file", "--batch-all-objects", "--batch-check")


@pytest.mark.parametrize("same", [True, False])
def test_preflight_both_compares_only_outside_workflows(integration, tmp_path, same):
    args, _, task = integration
    if same:
        diff = (
            git(
                tmp_path / "source",
                "diff",
                task.failed_sha,
                task.reference_fix_sha,
                "--",
                ".",
                ":(exclude).github/workflows/**",
            )
            + "\n"
        )
        (args["import_dir"] / "oracle/demo.json").write_text(json.dumps({"diff": diff}), encoding="utf-8")
    out = pilot.preflight(["demo"], args["import_dir"], args["workspace_root"], tmp_path / "preflight.jsonl")
    (row,) = rows(out)
    assert row["commit_available"] and row["commit_touches_workflows"] and row["commit_file_count"] == 4
    assert row["arms"] == {"patch": {"verdict": "ok"}, "commit": {"verdict": "ok"}}
    assert row["outside_workflows_equal"] is same and row["outside_workflows_file_count"] == (
        0 if same else 3
    )
    assert "only-in-commit" not in out.read_text() and not list(args["workspace_root"].iterdir())


def test_reference_unavailable_is_environmental(integration, tmp_path, monkeypatch):
    args, _, _ = integration
    monkeypatch.setattr(pilot, "_history_url", lambda t: (tmp_path / "absent").as_uri())
    args["reference"] = "commit"
    out = pilot.run_pilot(**args)
    (row,) = rows(out)
    assert row["verdict"] == "reference_unavailable" and row["commit_available"] is False
    assert pilot.summarize(out)["adjusted"]["total"] == 0
    (pre,) = rows(
        pilot.preflight(
            ["demo"], args["import_dir"], args["workspace_root"], tmp_path / "pre", reference="commit"
        )
    )
    assert pre["status"] == row["verdict"] and pre["commit_file_count"] is None


def test_apply_failed_never_pushes_even_with_baseline(integration, monkeypatch):
    args, _, task = integration
    patch = PATCH.replace("-before", "-unmatched synthetic context")
    (args["import_dir"] / "oracle" / (task.id + ".json")).write_text(
        json.dumps({"diff": patch}), encoding="utf-8"
    )
    monkeypatch.setattr(pilot, "run_outer_loop", lambda *a, **k: pytest.fail("apply failed before push"))
    path = pilot.run_pilot(**args, with_baseline=True)
    (outcome,) = rows(path)
    assert outcome["verdict"] == "apply_failed" and "git apply exited" in outcome["message"]
    assert "unmatched synthetic context" not in path.read_text() and FIXED not in path.read_text()
    assert "item" not in outcome["message"]
    assert not list(args["workspace_root"].iterdir())


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (HostFidelityError([{"kind": "symlinks", "paths": ["example"]}]), "host_fidelity"),
        (WorkspaceTimeoutError("fetch timed out"), "timeout"),
        (OSError("unavailable " + SECRET), "other"),
    ],
)
def test_checkout_reasons_and_timeout(tmp_path, monkeypatch, error, reason):
    args = setup_batch(tmp_path, [record("a")], monkeypatch)

    def fail(task, work, *, timeout):
        assert timeout == 321
        raise error

    monkeypatch.setattr(pilot, "checkout_workspace", fail)
    (row,) = rows(pilot.run_pilot(**args, checkout_timeout=321))
    assert (row["verdict"], row["reason"]) == ("checkout_failed", reason) and SECRET not in str(row)
    assert (row["reference_file_count"], row["reference_touches_workflows"]) == (1, False)
    if reason == "host_fidelity":
        assert row["reasons"] == error.reasons
    assert not list(args["workspace_root"].iterdir())


def stub_checkout(monkeypatch):
    monkeypatch.setattr(pilot, "checkout_workspace", lambda task, work, **kw: work.mkdir())
    monkeypatch.setattr(pilot, "_apply_reference", lambda patch, work: None)


def test_resume_retry_and_exception_isolation(tmp_path, monkeypatch, capsys):
    verdicts = ["passed", "failed", "no_signal", "timeout", "push_rejected", "api_error", "error"]
    args = setup_batch(tmp_path, [record(k) for k in verdicts], monkeypatch)
    stub_checkout(monkeypatch)

    def outer(task, work, wf, target, run_id, **kw):
        if task.id == "error":
            raise RuntimeError(f"bad {SECRET} {PATCH}")
        return dict(
            verdict=task.id,
            branch="test/" + run_id,
            reason="http_403" if task.id == "api_error" else None,
            deepened=task.id == "passed",
            logs=FIXED,
        )

    monkeypatch.setattr(pilot, "run_outer_loop", outer)
    path = pilot.run_pilot(**args)
    original = rows(path)
    assert len(original) == len(verdicts) and {r["verdict"] for r in original} == set(verdicts)
    monkeypatch.delenv("TEST_PILOT_TOKEN")
    with path.open("ab") as stream:
        stream.write(b'{"task')
    pilot.run_pilot(**args)
    assert rows(path) == original
    monkeypatch.setenv("TEST_PILOT_TOKEN", SECRET)
    monkeypatch.setattr(
        pilot,
        "run_outer_loop",
        lambda task, w, wf, target, run_id, **kw: dict(verdict="passed", branch="test/" + run_id),
    )
    pilot.run_pilot(**args, retry=["api_error"])
    later = rows(path)
    retried = later[-1]
    previous = next(r for r in original if r["task_id"] == "api_error")
    assert (
        len(later) == len(verdicts) + 1
        and retried["task_id"] == "api_error"
        and retried["branch"] != previous["branch"]
    )
    assert pilot.summarize(path)["verdicts"]["api_error"] == 0
    assert FIXED not in path.read_text() and SECRET not in path.read_text() + capsys.readouterr().out
    assert not list(args["workspace_root"].iterdir())


def test_concurrent_tasks_serialize_only_same_fork_pushes(tmp_path, monkeypatch):
    tasks = [record("a"), record("b", "other/second"), record("c")]
    args = setup_batch(tmp_path, tasks, monkeypatch)
    stub_checkout(monkeypatch)
    guard, gate = Lock(), Barrier(2)
    active, maximum, seen = Counter(), Counter(), set()
    peak = []

    def push(scratch, target, sha, branch, token):
        with guard:
            active[target] += 1
            maximum[target] = max(active[target], maximum[target])
            peak.append(sum(active.values()))
            first = target not in seen
            seen.add(target)
        try:
            if first:
                gate.wait(timeout=10)
        finally:
            with guard:
                active[target] -= 1

    monkeypatch.setattr(outer_loop, "_candidate", lambda *a: "a" * 40)
    monkeypatch.setattr(outer_loop, "_push", push)
    monkeypatch.setattr(outer_loop, "_observe", lambda *a, **kw: ("passed", None, [], [], None, 1, 0))
    path = pilot.run_pilot(**args, workers=3)
    result = rows(path)
    assert len(result) == len({r["task_id"] for r in result}) == 3
    assert {r["verdict"] for r in result} == {"passed"}
    assert max(peak) == 2 and maximum == {"eval/project": 1, "eval/second": 1}


def test_summary_confidence_latency_latest_rows_and_empty(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.touch()
    empty = pilot.write_report(path, tmp_path / "empty-report")
    assert empty["overall"]["wilson95"] is None and empty["latency"]["median"] is None
    data = [
        dict(task_id="a", verdict="failed"),
        dict(
            task_id="b",
            verdict="failed",
            elapsed_seconds=20,
            first_check="2025-01-01T00:00:07Z",
            baseline={"verdict": "passed"},
        ),
        dict(task_id="c", verdict="checkout_failed", elapsed_seconds=999),
        dict(task_id="d", verdict="api_error", deepened=True),
        dict(
            task_id="a",
            verdict="passed",
            elapsed_seconds=12,
            first_check="2025-01-01T00:00:03Z",
            baseline={"verdict": "failed"},
        ),
    ]
    path.write_text(
        "".join(
            json.dumps(dict(r, repo="sample/project", push_started="2025-01-01T00:00:00Z")) + "\n"
            for r in data
        ),
        encoding="utf-8",
    )
    s = pilot.summarize(path)
    assert s["sample_size"] == 4 and sum(s["verdicts"].values()) == 4 and s["deepened"] == 1
    assert s["overall"]["rate"] == 0.25 and s["overall"]["wilson95"] == pytest.approx(
        [0.045587, 0.699358], abs=1e-6
    )
    assert s["adjusted"]["rate"] == 0.5 and s["adjusted"]["wilson95"] == pytest.approx(
        [0.094531, 0.905469], abs=1e-6
    )
    assert s["latency"] == dict(median=16, p90=20, maximum=20, first_check_median=5)
    assert s["effective"] == 1 and len(s["baseline_pairs"]) == 2


def test_evaluation_answer_directory_isolated_in_source():
    modules = Path(pilot.__file__).parent.rglob("*.py")
    assert sorted(
        p.name for p in modules if re.search(r"\boracle\b", p.read_text(encoding="utf-8"), re.I)
    ) == ["crb_import.py", "pilot.py"]
    directory = Path(pilot.__file__).parent
    for path in directory.rglob("*.py"):
        relative = path.relative_to(directory).as_posix()
        if relative in {"crb_import.py", "task.py", "pilot.py"}:
            continue
        source = path.read_text(encoding="utf-8")
        if relative != "workspace.py":
            assert "reference_fix_sha" not in source, path
            continue
        assert source.count("reference_fix_sha") == 1
        verify = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "verify_workspace")
        probe = ast.parse(
            '_git(directory, "cat-file", "-e", task.reference_fix_sha, ok=(0, 1)).returncode == 0',
            mode="eval",
        ).body
        (guard,) = [n for n in verify.body if isinstance(n, ast.If) and ast.dump(n.test) == ast.dump(probe)]
        assert isinstance(guard.body[0], ast.Raise)


def test_partial_sample_denominators_and_report_projection(tmp_path):
    path = tmp_path / "results.jsonl"
    path.with_suffix(".sample.json").write_text(
        json.dumps({"a": "up/demo", "b": "up/demo", "c": "up/demo"}), encoding="utf-8"
    )
    data = [
        dict(
            task_id="a",
            repo="up/demo",
            verdict="passed",
            actions_url="https://github.com/eval/demo/actions/runs/5?token=" + SECRET,
            logs=FIXED,
            baseline=dict(verdict="failed", deepened=True),
        ),
        dict(task_id="b", repo="up/demo", verdict="push_rejected", deepened=True),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
    s = pilot.write_report(path, tmp_path / "report")
    assert s["pending"] == 1 and s["overall"]["total"] == 3 and s["adjusted"]["total"] == 2
    assert s["deepened"] == 1 and len(s["tasks"]) == 3
    text = (tmp_path / "report/report.md").read_text(encoding="utf-8") + json.dumps(s)
    assert FIXED not in text and SECRET not in text and "pending" in text


def test_non_evaluation_workspace_is_rejected(tmp_path, monkeypatch):
    args = setup_batch(tmp_path, [record("a")], monkeypatch)
    agent = tmp_path / "working-agent"
    (agent / ".git").mkdir(parents=True)
    for forbidden in (
        agent / "nested",
        args["import_dir"].parent / "workspaces" / "other",
        args["import_dir"],
    ):
        with pytest.raises(ValueError, match="separate pilot"):
            pilot.run_pilot(**dict(args, workspace_root=forbidden))
    assert not (agent / "nested").exists()


def test_error_redaction_precedes_clipping():
    error = RuntimeError("z" * 494 + SECRET)
    diagnostic = pilot._safe(pilot._error(error), SECRET)
    assert len(diagnostic["message"]) == 500 and SECRET[:5] not in diagnostic["message"]


def test_batch_lock_released_after_exception(tmp_path):
    lock = tmp_path / "writer.lock"
    with pytest.raises(LookupError):
        with pilot._batch_lock(lock):
            with pytest.raises(ValueError, match="Another pilot"):
                with pilot._batch_lock(lock):
                    pytest.fail("writers overlapped")
            raise LookupError("interrupted")
    with pilot._batch_lock(lock):
        assert lock.exists()


def added_file(name):
    return (
        f"diff --git a/{name} b/{name}\nnew file mode 100644\n--- /dev/null\n+++ b/{name}\n"
        f"@@ -0,0 +1 @@\n+{FIXED}\n"
    )


@pytest.mark.parametrize(
    ("names", "touches"),
    [
        ([".github/workflows/private-check.yml"], True),
        ([".github/workflows/private-check.yml", "src/private-patch.py"], True),
        (["src/private-patch.py", ".github/workflows-backup/private.yml"], False),
    ],
)
def test_preflight_check_only_and_run_agree_on_patch_scope(
    integration, tmp_path, monkeypatch, capsys, names, touches
):
    args, _, task = integration
    root = args["import_dir"]
    (root / "oracle" / (task.id + ".json")).write_text(
        json.dumps({"diff": "".join(map(added_file, names))}), encoding="utf-8"
    )
    output = tmp_path / "pre" / "checks.jsonl"
    task_file = tmp_path / "sample"
    task_file.write_text(task.id + "\n", encoding="utf-8")

    def forbidden(*a, **kw):
        pytest.fail("preflight accessed credentials or attempted an outer loop")

    original = pilot._git
    calls = []

    def check_git(path, *cmd, **kwargs):
        if cmd[0] == "apply":
            calls.append(cmd)
            assert "--numstat" in cmd or "--check" in cmd
        return original(path, *cmd, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(pilot, "_git", check_git)
        m.setattr(pilot, "run_outer_loop", forbidden)
        m.setattr(GitHubAPI, "request", forbidden)
        m.setattr(pilot, "role_token", forbidden)
        m.delenv("TEST_PILOT_TOKEN")
        command = [
            "pilot",
            "preflight",
            "--reference",
            "patch",
            "--task-file",
            str(task_file),
            "--import-dir",
            str(root),
            "--workspace-root",
            str(args["workspace_root"]),
            "--out",
            str(output),
            "--workers",
            "2",
            "--checkout-timeout",
            "10",
        ]
        assert cli.main(command) == 0
        m.setattr(pilot, "checkout_workspace", forbidden)
        assert cli.main(command) == 0
    (rec,) = rows(output)
    assert (
        rec["status"],
        rec["reference_file_count"],
        rec["reference_touches_workflows"],
        rec["workflow_rewritable"],
    ) == ("ok", len(names), touches, True)
    assert rec["checkout_seconds"] >= 0 and sum("--check" in c for c in calls) == 1
    printed = capsys.readouterr().out
    assert f"touches_workflows={int(touches)}" in printed and "ok=1" in printed
    assert all(s not in output.read_text() + printed for s in [*names, FIXED, "diff --git", SECRET])
    assert not list(args["workspace_root"].iterdir())
    (row,) = rows(pilot.run_pilot(**args))
    assert row["reference_file_count"] == len(names) and row["reference_touches_workflows"] is touches


def test_preflight_failure_privacy_and_resume(tmp_path, monkeypatch, capsys):
    tasks = [record("apply"), record("fidelity"), record("timeout"), record("other"), record("workflow")]
    args = setup_batch(tmp_path, tasks, monkeypatch)
    name = "private-source-name.py"
    patch = PATCH.replace("a/item", "a/" + name).replace("b/item", "b/" + name)
    for t in tasks:
        (args["import_dir"] / "oracle" / (t.id + ".json")).write_text(
            json.dumps({"diff": patch}), encoding="utf-8"
        )
    (args["import_dir"] / "workflows/workflow.yml").write_text("jobs: {}\n", encoding="utf-8")

    def checkout(t, path, *, timeout):
        assert timeout == 11
        if t.id == "fidelity":
            raise HostFidelityError([dict(kind="symlinks", paths=[name])])
        if t.id == "timeout":
            raise WorkspaceTimeoutError(name)
        if t.id == "other":
            raise OSError(FIXED)
        path.mkdir()
        git(path, "init", "--template=")
        if t.id == "workflow":
            (path / name).write_bytes(b"before\n")
            git(path, "add", name)

    monkeypatch.setattr(pilot, "checkout_workspace", checkout)
    out = tmp_path / "summary.jsonl"

    def go(ids):
        return pilot.preflight(
            ids,
            args["import_dir"],
            args["workspace_root"],
            out,
            workers=3,
            checkout_timeout=11,
            reference="patch",
        )

    go(["apply"])
    go(args["task_ids"])
    go(["timeout"])
    data = {r["task_id"]: r for r in rows(out)}
    assert len(data) == len(rows(out)) == 5
    assert data["apply"]["status"] == "apply_failed" and "git apply" in data["apply"]["message"]
    for key, reason in [("fidelity", "host_fidelity"), ("timeout", "timeout"), ("other", "other")]:
        assert (data[key]["status"], data[key]["reason"]) == ("checkout_failed", reason)
    assert data["fidelity"]["reasons"] == [dict(kind="symlinks", example_count=1)]
    assert data["workflow"]["status"] == "error" and data["workflow"]["workflow_rewritable"] is False
    assert all(
        r["reference_file_count"] == 1
        and r["reference_touches_workflows"] is False
        and r["checkout_seconds"] >= 0
        for r in data.values()
    )
    public = out.read_text() + capsys.readouterr().out
    assert name not in public and FIXED not in public and SECRET not in public
    assert not list(args["workspace_root"].iterdir())


def test_preflight_rejects_non_dev_before_reading_answers(tmp_path, monkeypatch):
    args = setup_batch(tmp_path, [replace(record("foreign"), split="test")], monkeypatch)
    monkeypatch.setattr(pilot, "_read_patch", lambda *a: pytest.fail("unexpected reference read"))
    with pytest.raises(ValueError, match="development"):
        pilot.preflight(args["task_ids"], args["import_dir"], None, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_reference_scope_counts_workflow_renamed_out(tmp_path, monkeypatch):
    task = record("a")
    args = setup_batch(tmp_path, [task], monkeypatch)
    git(tmp_path, "init", "--template=")
    patch = (
        "diff --git a/.github/workflows/old.yml b/archive/old.yml\nsimilarity index 100%\n"
        "rename from .github/workflows/old.yml\nrename to archive/old.yml\n"
    )
    (args["import_dir"] / "oracle/a.json").write_text(json.dumps({"diff": patch}), encoding="utf-8")
    work = tmp_path / "isolated" / "attempt"
    work.mkdir(parents=True)
    metadata = {}
    pilot._reference(task, args["import_dir"], work, metadata)
    assert metadata == dict(reference_file_count=1, reference_touches_workflows=True)


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], (30, 3600, 300, 0)),
        (
            ["--poll-interval", "7", "--poll-timeout", "9000", "--first-wait", "42", "--detach-after", "51"],
            (7, 9000, 42, 51),
        ),
    ],
)
def test_run_passes_polling_limits_to_both_arms(integration, tmp_path, monkeypatch, flags, expected):
    args, _, task = integration
    ids, plan = tmp_path / "ids", tmp_path / "plan.json"
    ids.write_text(task.id, encoding="utf-8")
    plan.write_text(json.dumps(args["plan"]), encoding="utf-8")
    calls = []

    def observe(*args, **kw):
        calls.append((kw["interval"], kw["timeout"], kw["first_wait"], kw["detach_after"]))
        assert kw["early_failure"] == bool(flags)
        assert kw["runner_map"] == ({"custom": "self-hosted", "other": "ubuntu-22.04"} if flags else {})
        return {"verdict": "passed"}

    monkeypatch.setattr(pilot, "run_outer_loop", observe)
    assert (
        cli.main(
            [
                "pilot",
                "run",
                "--task-file",
                str(ids),
                "--plan",
                str(plan),
                "--org",
                "eval",
                "--import-dir",
                str(args["import_dir"]),
                "--results-dir",
                str(args["results_dir"]),
                "--eval-token-env",
                "TEST_PILOT_TOKEN",
                "--with-baseline",
                *flags,
                *(
                    [
                        "--early-failure",
                        "--runner-map",
                        "custom=self-hosted",
                        "--runner-map",
                        "other=ubuntu-22.04",
                    ]
                    if flags
                    else ["--no-runner-map"]
                ),
                "--reference",
                "patch",
            ]
        )
        == 0
    )
    assert calls == [expected, expected]


def test_job_report_effective_rates_and_mapping(tmp_path):
    task_ids = list("abcd")
    old, new = "test (ubuntu-latest, 3.9)", "test (ubuntu-24.04, 3.9)"
    tasks = tmp_path / "dev.jsonl"
    write_tasks(
        tasks,
        [
            replace(record(k), failed_jobs=[dict(job_name=n, steps=["lint"]) for n in (old, "build")])
            for k in task_ids
        ],
    )

    def job(name, step=None):
        return dict(
            name=name,
            status="completed",
            conclusion="failure" if step else "success",
            failed_step=step,
            labels=["ubuntu-24.04"],
        )

    result = tmp_path / "results.jsonl"
    with result.open("w", encoding="utf-8") as stream:
        for i, k in enumerate(task_ids):
            base_jobs = (
                [job(new, "lint"), job("build", "lint")]
                if i < 2
                else ([job(new, "setup"), job("build")] if i == 2 else [job(new, "lint")])
            )
            arms = dict(
                baseline=dict(verdict="failed", jobs=base_jobs),
                patch=dict(verdict="failed", jobs=[job(new, "test"), job("build")]),
                commit=dict(verdict="passed" if i == 0 else "failed", jobs=[job(new), job("build")]),
            )
            print(
                json.dumps(
                    dict(
                        task_id=k,
                        repo="source/project",
                        verdict=arms["commit"]["verdict"],
                        runner_map=outer_loop.DEFAULT_RUNNER_MAP,
                        arms=arms,
                    )
                ),
                file=stream,
            )
    dest = tmp_path / "report"
    assert (
        cli.main(["pilot", "report", "--tasks", str(tasks), "--results", str(result), "--out", str(dest)])
        == 0
    )
    data = json.loads((dest / "summary.json").read_text(encoding="utf-8"))
    assert data["baseline_job_counts"] == {"reproduced": 5, "fails_elsewhere": 1, "passes": 1, "missing": 1}
    assert data["runner_label_tasks"] == {"ubuntu-24.04": 4}
    a, b, c, d = data["tasks"]
    assert a["baseline_reproduced"] and not c["baseline_reproduced"] and not d["baseline_reproduced"]
    assert not b["arms"]["commit"]["strict_pass"] and b["arms"]["commit"]["target_jobs_fixed"]
    assert data["effective_rates"]["primary"] == data["effective_rates"]["commit"]
    strict, loose = [data["effective_rates"]["primary"][k] for k in ("strict", "loose")]
    assert (strict["rate"], loose["rate"]) == (0.25, 0.5)
    assert strict["wilson95"] == pytest.approx([0.045587, 0.699358], abs=1e-6)
    assert loose["wilson95"] == pytest.approx([0.150039, 0.849961], abs=1e-6)
    assert data["top_failed_steps"]["baseline"] == [["lint", 5], ["setup", 1]]
    assert data["top_failed_steps"]["patch"] == [["test", 4]]
    assert data["patch_commit_pairs"] == [
        dict(patch="failed", commit="failed", count=3),
        dict(patch="failed", commit="passed", count=1),
    ]
    assert "| ubuntu-24.04 | 4 |" in (dest / "report.md").read_text(encoding="utf-8")


def test_redacted_jobs_and_steps_leave_unmatched_failures_unknown():
    originals = [dict(job_name=name, steps=["lint"]) for name in ("unit", "build", "format")]
    jobs = [
        dict(name=name, status="completed", conclusion="failure", failed_step=step)
        for name, step in (("[REDACTED]", "lint"), ("build", "[REDACTED]"), ("format", "lint"))
    ]
    assert pilot._job_comparison(originals, {"jobs": jobs}, {}) == {
        "unit": "unknown",
        "build": "unknown",
        "format": "reproduced",
    }


def test_legacy_baseline_row_without_job_metadata(tmp_path):
    task = replace(record("legacy"), failed_jobs=[dict(job_name="lint", steps=["check"])])
    manifest = tmp_path / "dev.jsonl"
    write_tasks(manifest, [task])
    results = tmp_path / "results.jsonl"
    row = dict(
        task_id=task.id, repo=task.repo, verdict="passed", with_baseline=True, baseline=dict(verdict="failed")
    )
    results.write_text(json.dumps(row) + "\n", encoding="utf-8")
    summary = pilot.summarize(results, manifest)
    assert summary["verdicts"]["passed"] == sum(summary["verdicts"].values()) == 1
    assert summary["baseline_pairs"] == [dict(baseline="failed", repair="passed", count=1)]
    assert summary["baseline_job_counts"] == {"unknown": 1}
    (detail,) = summary["tasks"]
    assert detail["baseline_reproduced"] is None
    for arm in ("patch", "baseline"):
        assert detail["arms"][arm]["jobs"] == {"lint": "unknown"}
        assert detail["arms"][arm]["target_jobs_fixed"] is None
    assert detail["arms"]["patch"]["strict_pass"] is True


def test_detached_repair_continues_to_baseline(integration, monkeypatch):
    args, _, _ = integration
    expected = iter(["pending", "passed"])

    def observe(task, work, workflow, target, run_id, **options):
        assert options["detach_after"] == 10
        return dict(
            verdict=next(expected),
            sha="a" * 40,
            eval_repo=target,
            branch=run_id,
            workflow_runs=[dict(id=4, status="in_progress")],
        )

    monkeypatch.setattr(pilot, "run_outer_loop", observe)
    (row,) = rows(pilot.run_pilot(**args, with_baseline=True, detach_after=10))
    assert row["verdict"] == "pending" and row["baseline"]["verdict"] == "passed"
    assert row["sha"] and row["eval_repo"] and row["branch"] and row["workflow_runs"]


def test_retry_pending_directs_to_reattach_before_accessing_inputs(tmp_path, capsys):
    with pytest.raises(ValueError, match="pilot reattach"):
        pilot.run_pilot([], tmp_path, {}, None, tmp_path, retry=["timeout", "pending"])
    args = [
        "pilot",
        "run",
        "--retry",
        "pending",
        "--task-file",
        "absent",
        "--plan",
        "absent",
        "--import-dir",
        str(tmp_path),
        "--results-dir",
        str(tmp_path),
    ]
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code != 0 and "pilot reattach" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    with pytest.raises(SystemExit):
        cli.main(["pilot", "run", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "reattach" in help_text and "older results" in help_text


def test_longest_job_seconds_samples_once_per_arm(tmp_path):
    def job(seconds):
        return dict(
            name="job",
            status="completed",
            conclusion="success",
            created_at="2023-12-30T00:00:00Z",
            started_at="2024-01-01T00:00:00Z",
            completed_at=f"2024-01-01T00:00:{seconds:02d}Z",
        )

    def arm(*durations):
        return dict(verdict="passed", jobs=[job(t) for t in durations])

    rows = [
        dict(
            task_id="a",
            repo="up/r",
            verdict="passed",
            arms=dict(commit=arm(1, 10), baseline=arm(20, 2)),
            baseline=arm(20, 2),
        ),
        dict(task_id="b", repo="up/r", verdict="passed", jobs=[job(40)], baseline=dict(verdict="failed")),
        dict(task_id="c", repo="up/r", verdict="timeout"),
    ]
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    summary = pilot.write_report(path, tmp_path / "report")
    assert summary["longest_job_seconds"] == dict(median=20, p90=40, maximum=40)
    assert "Longest job execution per arm" in (tmp_path / "report/report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("legacy", [False, True])
def test_reattach_observes_published_arms_only(tmp_path, monkeypatch, legacy):
    monkeypatch.setenv("FIXTURE_EVAL", SECRET)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected checkout or push")

    monkeypatch.setattr(pilot, "checkout_workspace", forbidden)
    monkeypatch.setattr(outer_loop, "_push", forbidden)
    calls = []

    def exchange(method, path, *args):
        assert method == "GET" and "/cancel" not in path
        calls.append(path)
        if "/actions/runs?" in path:
            return (
                200,
                {},
                {
                    "workflow_runs": [
                        dict(
                            id=1, status="completed", conclusion="success", updated_at="2024-01-01T00:05:00Z"
                        )
                    ]
                },
            )
        if "/jobs?" in path:
            return (
                200,
                {},
                {
                    "jobs": [
                        dict(name="check", status="completed", conclusion="success", labels=["ubuntu-24.04"])
                    ]
                },
            )
        return (
            200,
            {},
            {
                "check_runs": [
                    dict(
                        name="check",
                        status="completed",
                        conclusion="failure" if "b" * 40 in path else "success",
                    )
                ]
            },
        )

    monkeypatch.setattr(
        outer_loop, "GitHubAPI", lambda token, **kw: GitHubAPI(token, exchange=exchange, **kw)
    )
    path = tmp_path / "results.jsonl"
    primary = dict(
        verdict="timeout",
        eval_repo="eval/demo",
        sha="a" * 40,
        branch="repair",
        push_started="2024-01-01T00:00:00Z",
        checks=[dict(name="[REDACTED]")],
    )
    base = dict(primary, sha="b" * 40, branch="baseline", verdict="timeout" if legacy else "pending")
    row = dict(primary, task_id="id", repo="up/demo", attempt="original", baseline=base)
    if not legacy:
        row["arms"] = dict(commit=primary, patch=dict(verdict="apply_failed"), baseline=base)
    path.write_text(
        json.dumps(dict(row, attempt="superseded")) + "\n" + json.dumps(row) + "\n", encoding="utf-8"
    )
    cmd = [
        "pilot",
        "reattach",
        "--results-dir",
        str(tmp_path),
        "--eval-token-env",
        "FIXTURE_EVAL",
        "--workers",
        "16",
    ]
    assert cli.main(cmd) == 0
    records = rows(path)
    assert len(records) == 3
    update = records[-1]
    label = "patch" if legacy else "commit"
    assert update["attempt"] == "original" and update["verdict"] == "passed"
    assert update["ended"] == "2024-01-01T00:05:00Z" and update["elapsed_seconds"] == 300
    assert update["baseline"]["elapsed_seconds"] == 300
    assert update["reattached"] == [label, "baseline"] and update["reattached_from"] == "timeout"
    assert update["baseline"] == update["arms"]["baseline"] and update["baseline"]["verdict"] == "failed"
    assert update["runner_labels"] == ["ubuntu-24.04"] and update["arms"][label]["jobs"]
    assert update["checks"][0]["name"] == "[REDACTED]"
    if not legacy:
        assert update["arms"]["patch"] == row["arms"]["patch"]
    assert len(calls) == 6 and all(any("head_sha=" + sha * 40 in p for p in calls) for sha in "ab")
    assert cli.main(cmd) == 0 and rows(path) == records and len(calls) == 6
    with pilot._batch_lock(tmp_path / ".pilot.lock"), pytest.raises(ValueError, match="Another pilot"):
        pilot.reattach(tmp_path, verdicts=["passed"], token_env="FIXTURE_EVAL")


def test_reattach_interrupted_then_resumed(tmp_path, monkeypatch):
    path = tmp_path / "results.jsonl"
    data = [
        dict(task_id=k, repo="up/demo", attempt=k, verdict="timeout", eval_repo="eval/demo", sha=k * 40)
        for k in ("a", "b")
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
    monkeypatch.setenv("FIXTURE_EVAL", SECRET)
    calls = []

    def observe(repo, sha, **kw):
        calls.append(sha[0])
        if calls == ["a", "b"]:
            raise KeyboardInterrupt
        return dict(verdict="infra", reason="run_missing", jobs=None)

    monkeypatch.setattr(pilot, "observe_commit", observe)
    with pytest.raises(KeyboardInterrupt):
        pilot.reattach(tmp_path, workers=1, token_env="FIXTURE_EVAL")
    assert len(rows(path)) == 3
    pilot.reattach(tmp_path, workers=1, token_env="FIXTURE_EVAL")
    assert calls == ["a", "b", "b"] and len(rows(path)) == 4


def test_report_pending_and_infra_populations(tmp_path):
    path = tmp_path / "results.jsonl"
    data = [
        dict(task_id=k, repo="up/demo", verdict=v, reason=r)
        for k, v, r in [("a", "passed", None), ("b", "pending", None), ("c", "infra", "github_cancelled")]
    ]
    data[0]["baseline"] = dict(verdict="pending")
    path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
    summary = pilot.write_report(path, tmp_path / "out")
    assert summary["overall"]["total"] == 2 and summary["adjusted"]["total"] == 1
    assert summary["pending_arms"] == {"patch": 1, "baseline": 1} and summary["pending"] == 1
    assert summary["infra_reasons"] == {"github_cancelled": 1}
    assert summary["effective_rates"]["primary"]["strict"]["total"] == 1
    assert "| github_cancelled | 1 |" in (tmp_path / "out/report.md").read_text(encoding="utf-8")


def test_incomplete_job_evidence():
    original = [dict(job_name="lint", steps=["check"])]
    for jobs in (
        None,
        [dict(name="lint", status="in_progress")],
        [dict(name="lint", status="completed", conclusion="cancelled", failed_step="check")],
        [dict(name="lint", status="completed", conclusion="failure", failed_step=None)],
    ):
        assert pilot._job_comparison(original, {"jobs": jobs}, {}) == {"lint": "unknown"}
    assert pilot._all_jobs({}, "reproduced") is None


def test_report_counts_workflow_scope_and_legacy_rows(tmp_path):
    path = tmp_path / "results.jsonl"
    records = [
        dict(task_id="a", verdict="passed", reference_touches_workflows=True),
        dict(task_id="b", verdict="passed", reference_touches_workflows=False),
        dict(task_id="c", verdict="failed"),
        dict(task_id="d", verdict="apply_failed", reference_touches_workflows=True),
    ]
    path.write_text("".join(json.dumps(dict(r, repo="up/demo")) + "\n" for r in records), encoding="utf-8")
    result = pilot.write_report(path, tmp_path / "report")
    groups = result["verdicts_by_workflow"]
    assert (
        groups["yes"]["passed"]
        == groups["yes"]["apply_failed"]
        == groups["no"]["passed"]
        == groups["unknown"]["failed"]
        == 1
    )
    for verdict, count in result["verdicts"].items():
        assert sum(g[verdict] for g in groups.values()) == count
    assert "| passed | 1 | 1 | 0 |" in (tmp_path / "report/report.md").read_text(encoding="utf-8")


def test_preflight_malformed_patch_uses_available_file_metadata(tmp_path, monkeypatch):
    args = setup_batch(tmp_path, [record("a")], monkeypatch)
    filename = ".github/workflows/synthetic-private.yml"
    (args["import_dir"] / "oracle/a.json").write_text(
        json.dumps({"diff": "not a patch: " + FIXED, "changed_files": [filename]}), encoding="utf-8"
    )

    def checkout(t, work, **kw):
        work.mkdir()
        git(work, "init", "--template=")

    monkeypatch.setattr(pilot, "checkout_workspace", checkout)
    out = pilot.preflight(
        ["a"], args["import_dir"], args["workspace_root"], tmp_path / "preflight.jsonl", reference="patch"
    )
    (rec,) = rows(out)
    assert (rec["status"], rec["reference_file_count"], rec["reference_touches_workflows"]) == (
        "apply_failed",
        1,
        True,
    )
    assert filename not in out.read_text() and FIXED not in out.read_text()


def test_checkout_failure_survives_unavailable_reference(tmp_path, monkeypatch):
    args = setup_batch(tmp_path, [record("a")], monkeypatch)
    (args["import_dir"] / "oracle/a.json").unlink()

    def fail(*a, **kw):
        raise WorkspaceTimeoutError("synthetic checkout timeout")

    monkeypatch.setattr(pilot, "checkout_workspace", fail)
    out = pilot.preflight(["a"], args["import_dir"], args["workspace_root"], tmp_path / "preflight.jsonl")
    (rec,) = rows(out)
    assert (
        rec["status"],
        rec["reason"],
        rec["reference_file_count"],
        rec["reference_touches_workflows"],
    ) == ("checkout_failed", "timeout", None, None)
    assert rec["workflow_rewritable"] and rec["checkout_seconds"] >= 0
