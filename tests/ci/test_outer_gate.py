import io
import json
import subprocess
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from agents.ci import cli
from agents.ci.bench.task import Task
from agents.ci.diagnosis.dossier import build_dossier
from agents.ci.experiment import outer_gate
from agents.ci.github import github_api
from agents.ci.github.github_api import GitHubAPI, job_log

REPO = "eval-org/private-fork"
STORAGE = "https://example.blob.core.windows.net/logs/12?sig=temporary"
TOKEN = "only-for-local-tests"
LOG = (
    b"##[group]Run lint\n##[endgroup]\nsrc/app.py:7:2: F821 missing name\n##[error]Process completed with exit code 1."
)


class LogResponse(io.BytesIO):
    status = 200

    def read1(self, size):
        assert 0 < size <= 65536
        return super().read(min(size, 17))


@pytest.mark.parametrize("location", [STORAGE, "https://results-receiver.actions.githubusercontent.com/logs/12"])
def test_log_transport_sends_credentials_only_to_api(monkeypatch, location):
    requests = []

    def opener(handler):
        assert handler.redirect_request(None, None, None, None, None, None) is None

        def send(request, timeout):
            requests.append((request.full_url, request.get_method(), dict(request.header_items())))
            if len(requests) == 1:
                raise HTTPError(request.full_url, 302, "Found", {"Location": location}, io.BytesIO())
            return LogResponse(LOG)

        return Mock(open=send)

    monkeypatch.setattr(github_api, "build_opener", opener)
    assert job_log(GitHubAPI(TOKEN), REPO, 12, max_bytes=1024, timeout=5) == LOG
    first, second = requests
    assert first[:2] == (f"https://api.github.com/repos/{REPO}/actions/jobs/12/logs", "GET")
    assert first[2]["Authorization"] == f"Bearer {TOKEN}"
    assert second == (location, "GET", {})


@pytest.mark.parametrize(
    "status,location",
    [
        (302, None),
        (302, STORAGE.replace("https:", "http:")),
        (302, "https://example.blob.core.windows.net.invalid/log"),
        (302, "https://example.blob.core.windows.net@other.invalid/log"),
        (302, "https://example.blob.core.windows.net:444/log"),
        (302, STORAGE + TOKEN),
        (404, STORAGE),
        (410, STORAGE),
        (307, STORAGE),
    ],
)
def test_rejected_log_location_never_contacts_storage(status, location):
    exchange = Mock(return_value=(status, {"Location": location}, {}))
    storage = Mock()
    assert job_log(GitHubAPI(TOKEN, exchange=exchange), REPO, 12, max_bytes=10, timeout=5, open_storage=storage) is None
    storage.assert_not_called()
    assert [call.args[0] for call in exchange.call_args_list] == ["GET"]


@pytest.mark.parametrize("error", [TimeoutError(TOKEN), OSError(TOKEN)])
@pytest.mark.parametrize("at_api", [False, True])
def test_transport_errors_are_silent(error, at_api, capsys):
    exchange = Mock(return_value=(302, {"Location": STORAGE}, {}), side_effect=error if at_api else None)
    storage = Mock(side_effect=error)
    assert job_log(GitHubAPI(TOKEN, exchange=exchange), REPO, 12, max_bytes=10, timeout=5, open_storage=storage) is None
    assert capsys.readouterr() == ("", "")
    assert storage.call_count == int(not at_api)


@pytest.mark.parametrize("status", [302, 404, 410])
def test_no_second_redirect_or_expired_storage(status):
    exchange = Mock(return_value=(302, {"Location": STORAGE}, {}))
    body = io.BytesIO()
    storage = Mock(side_effect=HTTPError(STORAGE, status, TOKEN, {"Location": STORAGE + "again"}, body))
    assert job_log(GitHubAPI(TOKEN, exchange=exchange), REPO, 12, max_bytes=10, timeout=5, open_storage=storage) is None
    assert storage.call_count == exchange.call_count == 1 and body.closed


def test_streamed_tail_and_credential_straddling_cut():
    exchange = Mock(return_value=(302, {"Location": STORAGE}, {}))
    api = GitHubAPI(TOKEN, exchange=exchange)
    payload = b"discard me" * 10000 + TOKEN.encode() + b"END"
    response = LogResponse(payload)
    log = job_log(api, REPO, 12, max_bytes=13, timeout=5, open_storage=lambda *_: response)
    marker, tail = log.split(b"\n")
    assert b"truncated" in marker and tail == b"**********END"
    assert response.closed


@pytest.fixture
def task():
    return Task(
        id="synthetic",
        source="crb",
        split="dev",
        language="python",
        repo="source/project",
        failed_sha="a" * 40,
        failed_at="2025-01-01T00:00:00Z",
        workflow_path="ci.yml",
        job_name="previous",
        step_name="Old step",
        repro_command=None,
        env=None,
        log_snapshot="unused",
        reference_fix_sha="b" * 40,
        failed_jobs=[{"job_name": "previous", "steps": ["Old step"]}],
    )


def job(job_id, name="lint", step="Check"):
    return dict(id=job_id, name=name, failed_step=step, conclusion="failure")


@pytest.fixture
def gate(monkeypatch, task, tmp_path):
    monkeypatch.setenv("TEST_GATE_EVAL", TOKEN)

    def setup(run, *, workflow="jobs: {}", repo=REPO, fetch=None, **options):
        observe = Mock(return_value=run)
        monkeypatch.setattr(outer_gate, "run_outer_loop", observe)
        download = fetch or Mock(return_value=LOG)
        outer = outer_gate.make_outer_gate(
            task,
            repo,
            workflow,
            arm="no-skill",
            org=repo.split("/")[0],
            token_env="TEST_GATE_EVAL",
            api=object(),
            fetch_log=download,
            **options,
        )
        return lambda attempt=1: outer(tmp_path, task.failed_sha, object(), attempt), observe, download

    return setup


def test_pass_preserves_run_and_uses_unique_valid_branches(gate):
    record = dict(verdict="passed", elapsed_seconds=12.5)
    lock, mapping = object(), {"ubuntu-latest": "ubuntu-24.04"}
    outer, observe, fetch = gate(record, push_lock=lock, interval=2, first_wait=5, timeout=15, runner_map=mapping)
    ids = []
    for attempt in (1, 1, 2):
        result = outer(attempt)
        assert result["status"] == "pass" and result["run"] is record and result["wait_seconds"] == 12.5
        args, kwargs = observe.call_args
        run_id = args[4]
        assert args[3] == REPO and run_id.startswith(f"no-skill-{attempt}-")
        subprocess.run(["git", "check-ref-format", f"refs/heads/noema-eval/synthetic/{run_id}"], check=True)
        assert kwargs["token"] == TOKEN and kwargs["early_failure"] is False
        assert (kwargs["interval"], kwargs["first_wait"], kwargs["timeout"]) == (2, 5, 15)
        assert kwargs["push_lock"] is lock and kwargs["runner_map"] == mapping
        ids.append(run_id)
    assert len(set(ids)) == 3
    fetch.assert_not_called()


@pytest.mark.parametrize("verdict", ["infra", "api_error", "push_rejected", "no_signal", "timeout", "pending", "other"])
def test_infra_preserves_reason_without_fetching(verdict, gate):
    record = dict(verdict=verdict, reason="transport", elapsed_seconds=7)
    outer, _, fetch = gate(record)
    result = outer()
    assert result == dict(status="infra", reason=f"{verdict}: transport", wait_seconds=7, run=record)
    fetch.assert_not_called()


def test_failure_signature_matches_dossier_and_tracks_new_failures(task, gate):
    record = dict(verdict="failed", jobs=[job(23)], elapsed_seconds=8)
    outer, _, fetch = gate(record)
    result = outer()
    assert result["status"] == "fail" and result["run"] is record and result["wait_seconds"] == 8
    for detail in ("lint / Check", "missing name", "src/app.py:7", "Log tail"):
        assert detail in result["excerpt"]
    assert result["signature"] == build_dossier(task, [("lint", LOG.decode())])["signature"]
    record["jobs"][0]["id"] = 47
    assert outer(2)["signature"] == result["signature"]
    fetch.return_value = LOG.replace(b"F821 missing name", b"F401 unused import")
    assert outer(3)["signature"] != result["signature"]


def test_matrix_budget_and_deterministic_fallback(gate):
    names = ["Unit (3.10)", "Unit (3.11)", "lint", "package", "release"]
    jobs = [job(i, name) for i, name in enumerate(names, 1)]
    jobs.append(dict(id=6, name="docs", conclusion="success"))
    outer, _, fetch = gate(dict(verdict="failed", jobs=jobs), fetch=Mock(return_value=None))
    result = outer()
    assert [call.args[2] for call in fetch.call_args_list] == [1, 3, 4]
    assert all(call.args[1] == REPO for call in fetch.call_args_list)
    for name in names:
        assert f"{name} / Check" in result["excerpt"] and name in result["signature"]
    assert "Check" in result["signature"] and "docs" not in result["excerpt"]
    jobs.reverse()
    assert outer()["signature"] == result["signature"]
    jobs[1]["failed_step"] = "Build"
    assert outer()["signature"] != result["signature"]


def test_named_matrix_with_custom_fetch_bounds(gate):
    pytest.importorskip("yaml")
    workflow = """jobs:
  check:
    name: Python / ${{ matrix.py }}
    strategy:
      matrix:
        py: ['3.10', '3.11']
  wheel: {}
"""
    record = dict(verdict="failed", jobs=[job(1, "Python / 3.10"), job(2, "Python / 3.11"), job(3, "wheel")])
    outer, _, fetch = gate(record, workflow=workflow, max_jobs=2, max_log_bytes=150, log_timeout=2)
    outer()
    assert [(call.args[2], call.kwargs) for call in fetch.call_args_list] == [
        (1, dict(max_bytes=150, timeout=2)),
        (3, dict(max_bytes=150, timeout=2)),
    ]


def test_feedback_removes_private_metadata_and_new_refs(gate):
    branch = "noema-eval/synthetic/private-attempt"
    run_url = f"https://github.com/{REPO}/actions/runs/50"
    commit = "1b2c3d4e" * 5
    secrets = (
        REPO,
        "eval-org",
        branch,
        run_url,
        commit,
        commit[:8],
        TOKEN,
        "future-tag",
        "future-branch",
        "[new tag]",
        "[new branch]",
        "ghp_" + "Z" * 30,
    )
    trace = "\n".join(
        [
            f"error: failed in {REPO} on {branch}",
            f"{run_url}/job/23 {commit} {commit[:8]}",
            "GITHUB_REPOSITORY_OWNER=eval-org",
            f"Working directory: /work/private-fork {TOKEN} {secrets[-1]}",
            "2025-01-01T00:00:00Z  * [new tag] future-tag -> future-tag",
            " * [new \x1b[31mbranch\x1b[0m] future-branch -> future-branch",
            "tail sentinel",
        ]
    )
    record = dict(
        verdict="failed",
        jobs=[job(23, f"lint {REPO}", f"step {TOKEN}")],
        branch=branch,
        sha=commit,
        actions_url=run_url,
    )
    outer, _, _ = gate(record, fetch=Mock(return_value=trace.encode()))
    result = outer()
    feedback = "\n".join(result[key] for key in ("reason", "excerpt", "signature"))
    assert all(secret not in feedback for secret in secrets)
    assert "/work/private-fork" in result["excerpt"]
    assert "tail sentinel" in result["excerpt"] and result["run"] is record


def test_feedback_preserves_package_paths_and_dossier_signature(task, gate):
    log = (
        "##[group]Run lint\n##[endgroup]\n"
        "errbot/core.py:42:2: F821 missing errbot.core.dispatch\n"
        "errbot/tests/test_core.py:17:2: F821 missing errbot.core.dispatch\n"
        "##[error]Process completed with exit code 1."
    )
    outer, _, _ = gate(
        dict(verdict="failed", jobs=[job(23)]), repo="noema-ci-eval/errbot", fetch=Mock(return_value=log.encode())
    )
    result = outer()
    for detail in ("errbot/core.py:42", "errbot/tests/test_core.py:17", "errbot.core.dispatch"):
        assert detail in result["excerpt"]
    assert result["signature"] == build_dossier(task, [("lint", log)])["signature"]


def test_feedback_preserves_sha256_and_masks_full_commit(gate):
    digest = "abcd1234" * 8
    log = f"sha256:{digest}\ncommit: {'B' * 40}"
    outer, _, _ = gate(dict(verdict="failed", jobs=[job(23)]), fetch=Mock(return_value=log.encode()))
    assert f"sha256:{digest}\ncommit: [commit]" in outer()["excerpt"]


def test_feedback_only_masks_known_prefixes_of_at_least_seven_digits(gate):
    record = dict(verdict="failed", jobs=[job(23)], sha="2025123" + "b" * 33)
    log = b"year=2025 line=20251 count=202512 candidate=2025123 base=AAAAAAA other=2025124"
    outer, _, _ = gate(record, fetch=Mock(return_value=log))
    assert "year=2025 line=20251 count=202512 candidate=[commit] base=[commit] other=2025124" in outer()["excerpt"]


@pytest.mark.parametrize("limit", [128, 4000])
def test_excerpt_keeps_diagnostic_and_tail_within_limit(gate, limit):
    log = LOG.replace(b"##[error]", b"x" * 6500 + b" END\n##[error]")
    outer, _, _ = gate(dict(verdict="failed", jobs=[job(1)]), max_excerpt=limit, fetch=Mock(return_value=log))
    excerpt = outer()["excerpt"]
    assert len(excerpt) <= limit and "src/app.py:7" in excerpt
    assert excerpt.endswith("Process completed with exit code 1.")


@pytest.mark.parametrize("keep", [b"future-tag\n", b""])
def test_log_cut_through_ref_line_or_at_diagnostic_boundary(gate, keep):
    log = b"* [new tag] future-tag -> future-tag\n" + LOG
    api = GitHubAPI(TOKEN, exchange=Mock(return_value=(302, {"Location": STORAGE}, {})))

    def fetch(_, repo, job_id, **kwargs):
        return job_log(api, repo, job_id, open_storage=lambda *_: LogResponse(log), **kwargs)

    outer, _, _ = gate(dict(verdict="failed", jobs=[job(23)]), fetch=fetch, max_log_bytes=len(keep + LOG))
    result = outer()
    assert "future-tag" not in result["excerpt"] and "src/app.py:7" in result["excerpt"]


def test_pilot_report_reads_jobs_without_id_or_url(tmp_path):
    path = tmp_path / "results.jsonl"
    old_job = dict(name="lint", conclusion="failure", failed_step="Check")
    path.write_text(
        json.dumps(dict(task_id="old", repo="source/project", verdict="failed", jobs=[old_job])), encoding="utf-8"
    )
    out = tmp_path / "report"
    assert cli.main(["pilot", "report", "--results", str(path), "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["recorded"] == summary["verdicts"]["failed"] == 1
