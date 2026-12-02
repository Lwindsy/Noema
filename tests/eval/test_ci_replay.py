import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace

import pytest

from agents.ci import cli
from agents.ci.bench.crb_import import write_log_snapshot
from agents.ci.bench.task import write_tasks
from agents.ci.environment import local_env
from agents.ci.experiment import outer_loop
from agents.ci.github.github_api import credential_forms
from agents.ci.locks import directory_lock
from agents.ci.repair import task_runner
from agents.ci.repair.fix_flow import initial_result
from agents.ci.repair.task_runner import finish_result, save
from agents.ci.repro import docker
from eval import run_ci_replay as replay
from eval import run_gaia
from tests.ci.test_local_env import ARCHIVED, INNER, KEY, Backend
from tests.ci.test_task_runner import configuration, local_task
from tests.ci.test_workspace import task


@pytest.fixture
def experiment(tmp_path):
    root = tmp_path / "import"
    root.mkdir()
    (root / "tasks").mkdir()
    cfg = configuration()
    cfg_path, out, work = (tmp_path / name for name in ("config.json", "results", "work"))
    records = [
        replace(
            task("a" * 40, "b" * 40),
            id=f"sample-{n}",
            failed_at=f"2025-01-0{n}T00:00:00Z",
            log_snapshot=f"logs/sample-{n}.txt",
        )
        for n in (3, 1, 2)
    ]

    def run():
        save(cfg_path, cfg)
        write_tasks(root / "tasks" / (cfg["split"] + ".jsonl"), records)
        return replay.replay(cfg_path, root, out, work)

    return cfg, records, root, cfg_path, out, work, run


def test_real_workers_checkout_errors_isolation_resume_and_cli(experiment, tmp_path, monkeypatch, capsys):
    cfg, records, root, _, out, work, run = experiment
    upstream = tmp_path / "source"
    upstream.mkdir()
    example, url = local_task(upstream)
    (root / "logs").mkdir()
    for i, record in enumerate(records):
        records[i] = replace(record, failed_sha=example.failed_sha, reference_fix_sha=example.reference_fix_sha)
        write_log_snapshot(root / record.log_snapshot, [("build", "Unclassified log")])
    cfg.update(triage_gate="enforce", task_timeout_seconds=90)
    real_one, real_spawn = replay.run_one, replay.run_worker
    worker_roots = []
    rendezvous = threading.Barrier(2)

    def launch(cmd, **kwargs):
        worker_roots.append(kwargs["cwd"])
        if len(worker_roots) <= 2:
            rendezvous.wait(timeout=10)
        return real_spawn(cmd, **kwargs)

    def one(t, *args):
        return real_one(t, *args, url=url if t.id != "sample-1" else (tmp_path / "absent").as_uri())

    monkeypatch.setattr(replay, "run_worker", launch)
    monkeypatch.setattr(replay, "run_one", one)
    result = run()
    assert result["tasks"] == {"sample-1": "error", "sample-2": "gave_up", "sample-3": "gave_up"}
    assert len(set(worker_roots)) == 3 and not list(work.iterdir())
    assert not list(out.rglob("worker.log"))
    assert result["started_at"] and result["ended_at"] and result["platform"] and result["manifest_sha256"]
    first = out / "tasks" / "sample-1" / "result.json"
    old_error = first.stat().st_mtime_ns
    (out / "tasks" / "sample-2" / "result.json").unlink()
    assert run()["tasks"] == result["tasks"]
    assert len(worker_roots) == 4 and first.stat().st_mtime_ns == old_error
    assert cli.main(["replay", "report", "--out", str(out)]) == 0
    assert "| Triage blocked | 2 |" in capsys.readouterr().out


@pytest.mark.parametrize(
    "limit,workers,spent,expected,reason",
    [
        (2, 1, 2.1, 1, "cost_limit"),
        (2.4, 2, 0.1, 3, "complete"),
        (1.24, 2, 0, 0, "insufficient_headroom"),
        (2.5, 2, 1.25, 2, "cost_limit"),
        (3.75, 1, 1.25, 3, "complete"),
        (4.25, 2, 1.5, 3, "complete"),
    ],
)
def test_cost_admission_order_and_actual_overrun(experiment, monkeypatch, limit, workers, spent, expected, reason):
    cfg, _, _, _, _, _, run = experiment
    cfg.update(total_cost_usd=limit, workers=workers)
    submitted = []
    active, peak = 0, 0
    lock = threading.Lock()

    submit = run_gaia.ThreadPoolExecutor.submit

    def observe_submit(pool, fn, t):
        submitted.append(t.id)
        return submit(pool, fn, t)

    def one(t, config, root, out, work):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
        time.sleep(0.03)
        with lock:
            active -= 1
        return {"verdict": "fixed", "usage": {"cost_usd": spent}}

    monkeypatch.setattr(run_gaia.ThreadPoolExecutor, "submit", observe_submit)
    monkeypatch.setattr(replay, "run_one", one)
    record = run()
    assert submitted == [f"sample-{n}" for n in range(1, expected + 1)]
    assert record["stop_reason"] == reason and record["cost_over_limit"] == (spent * expected > limit)
    assert peak <= min(expected, workers, int(limit // 1.25))


def test_second_process_rejected_by_directory_lock(experiment):
    cfg, records, root, cfg_path, out, work, _ = experiment
    save(cfg_path, cfg)
    write_tasks(root / "tasks" / "dev.jsonl", records)
    out.mkdir()
    with directory_lock(out / ".replay.lock"):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "eval.run_ci_replay",
                "run",
                "--config",
                str(cfg_path),
                "--import-dir",
                str(root),
                "--out",
                str(out),
                "--workspace-root",
                str(work),
            ],
            capture_output=True,
            timeout=30,
            cwd=replay.REPO_ROOT,
        )
    assert proc.returncode and b"Another process is writing" in proc.stderr
    assert not (out / "run.json").exists()


def test_worker_environment_delivered_to_subprocess(monkeypatch, tmp_path):
    cfg = configuration()
    monkeypatch.setenv("FIXTURE_KEY", "synthetic-secret")
    monkeypatch.setenv("UNRELATED_CANARY", "private")
    env = replay.worker_env(cfg)
    assert set(env) <= {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "PYTHONPATH",
        "PYTHONUTF8",
        "NOEMA_AUTO_SKILL_EVOLUTION",
        "FIXTURE_KEY",
        "USERPROFILE",
        "APPDATA",
    }
    check = "import os; assert os.environ['FIXTURE_KEY']=='synthetic-secret' and 'UNRELATED_CANARY' not in os.environ"
    assert (
        replay.run_worker(
            [sys.executable, "-c", check], cwd=tmp_path, env=env, log_path=os.devnull, remaining=lambda: 10
        )
        == "ok"
    )


@pytest.mark.parametrize("install,expected", [(0, "reproduced"), (37, "setup_failed")])
def test_envcheck_isolated_summary_and_resume(experiment, tmp_path, monkeypatch, capsys, install, expected):
    cfg, records, root, cfg_path, out, work, _ = experiment
    upstream = tmp_path / "source"
    upstream.mkdir()
    example, url = local_task(upstream)
    cfg.update(
        inner=INNER.copy(),
        backend=dict(kind="docker", network="setup"),
        outer=dict(kind="github", token_env="FIXTURE_TOKEN", forks_plan="forks.json"),
    )
    save(cfg_path, cfg)
    for subdir in ("workflows", "logs"):
        (root / subdir).mkdir()
    for n, record in enumerate(records):
        records[n] = replace(record, failed_sha=example.failed_sha, reference_fix_sha=example.reference_fix_sha)
        write_log_snapshot(root / record.log_snapshot, [("build", ARCHIVED)])
        (root / "workflows" / f"{record.id}.yml").write_text("PRIVATE_WORKFLOW")
    write_tasks(root / "tasks/dev.jsonl", records)
    save(
        tmp_path / "forks.json",
        dict(
            org="noema-ci-eval",
            forks=[
                dict(
                    source=example.repo,
                    target="noema-ci-eval/project",
                    tasks=[dict(task_id=t.id, repo=t.repo) for t in records if t.id != "sample-1"],
                )
            ],
        ),
    )
    for name in ("FIXTURE_KEY", "FIXTURE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    forbidden = lambda *a, **kw: pytest.fail("Unexpected model, push, or credential access")
    for name in ("triage", "RepairSession", "review", "run_fix", "make_outer_gate", "credential_cleaner"):
        monkeypatch.setattr(task_runner, name, forbidden)
    monkeypatch.setattr(task_runner.replay_skills, "select", forbidden)
    monkeypatch.setattr(task_runner.replay_skills, "complete", forbidden)
    monkeypatch.setattr(outer_loop, "_push", forbidden)
    monkeypatch.setattr(replay, "docker_control", lambda *a: "")

    def backend(*args, **kwargs):
        fake = Backend(*args, **kwargs)
        fake.install = install
        return fake

    monkeypatch.setattr(local_env, "DockerBackend", backend)
    reasons = [
        "secret: PRIVATE_KEY",
        "secret: PRIVATE_SECOND",
        "unresolved expression: PRIVATE_VALUE",
        "service: PRIVATE_NAME",
        "reusable workflow job",
        "runner not Linux",
        "runner unknown",
        "unsupported shell: PRIVATE_SHELL",
        "setup action: org/setup (PRIVATE_DETAIL)",
        "failed action (annotation): org/repro@PRIVATE_TAG (extra)",
    ]

    def locate(task, text):
        if task.id == "sample-3":
            return dict(blockers=reasons)
        return dict(
            blockers=[],
            workflow={},
            matrix={},
            step_index=1,
            job=dict(steps=[dict(run="install"), dict(run="reproduce-probe")]),
        )

    monkeypatch.setattr(local_env, "locate_failure", locate)
    calls = []

    def launch(cmd, *, remaining, env, **kwargs):
        tid = cmd[cmd.index("--task") + 1]
        calls.append(tid)
        assert 0 < remaining() <= cfg["task_timeout_seconds"]
        assert not {"FIXTURE_KEY", "FIXTURE_TOKEN"} & env.keys()
        replay.main(cmd[3:] + ["--url", url if tid != "sample-1" else (tmp_path / "absent").as_uri()])
        return "ok"

    monkeypatch.setattr(replay, "run_worker", launch)
    args = [
        "replay",
        "envcheck",
        "--config",
        str(cfg_path),
        "--out",
        str(out),
        "--workspace-root",
        str(work),
        "--import-dir",
        str(root),
    ]
    for _ in range(2):
        assert cli.main(args) == 0
        assert capsys.readouterr().out.splitlines() == [str(out / "envcheck.md"), "Total: 3"]
    assert calls == ["sample-1", "sample-2", "sample-3"] and not list(work.iterdir())
    summary = json.loads((out / "envcheck.json").read_bytes())
    assert summary["total"] == 3 and summary["statuses"] == {"blocked": 1, "error": 1, expected: 1}
    assert summary["by_repo"] == {example.repo: {"error": 1}, "noema-ci-eval/project": {"blocked": 1, expected: 1}}
    assert summary["blockers"] == {
        "secret": 2,
        "unresolved expression": 1,
        "service": 1,
        "setup action: org/setup": 1,
        "failed action: org/repro": 1,
        "reusable workflow job": 1,
        "runner not Linux": 1,
        "runner unknown": 1,
        "unsupported shell": 1,
    }
    assert summary["failed_steps"] == ([dict(step=1, exit_code=37, count=1)] if install else [])
    for private in (KEY, ARCHIVED, "PRIVATE_", "reproduce-probe", "sample-"):
        assert private not in json.dumps(summary) + (out / "envcheck.md").read_text()
    assert json.loads((out / "tasks/sample-1/local_env.json").read_bytes())["reason"]


def test_envcheck_not_reproduced_counts_tasks_without_exposing_observations(experiment):
    cfg, records, root, cfg_path, out, work, _ = experiment
    save(cfg_path, cfg)
    write_tasks(root / "tasks/dev.jsonl", records)
    observations = [([124, 0], []), ([1, 2], []), ([1, 0], [local_env.NO_DOSSIER_SIGNATURE])]
    for record, (codes, notes) in zip(records, observations):
        path = out / "tasks" / record.id / "local_env.json"
        path.parent.mkdir(parents=True)
        save(
            path,
            dict(
                status="not_reproduced",
                notes=notes + ["PRIVATE_NOTE"],
                reproduction=[dict(exit_code=code, signature_matched=False, output="PRIVATE_LOG") for code in codes],
            ),
        )
    replay.envcheck(cfg_path, root, out, work)
    json_text = (out / "envcheck.json").read_text()
    md = (out / "envcheck.md").read_text()
    expected = {"timeout": 1, "zero exit": 2, "signature mismatch": 1, "no dossier signature": 1}
    assert json.loads(json_text)["not_reproduced_reasons"] == expected
    assert all(f"| {reason} | {count} |" in md for reason, count in expected.items())
    assert "PRIVATE_" not in md + json_text


def test_envcheck_timeout_reaps_workspace_and_never_reads_credentials(experiment, monkeypatch):
    cfg, records, root, cfg_path, _, work, _ = experiment
    work.mkdir()
    cfg["outer"] = dict(kind="github", token_env="FIXTURE_TOKEN", forks_plan="unused")
    secrets = {"FIXTURE_KEY", "FIXTURE_TOKEN"}

    class GuardedEnv(dict):
        def __getitem__(self, key):
            assert key not in secrets
            return super().__getitem__(key)

        def items(self):
            pytest.fail("Worker environment must read only selected variables")

    monkeypatch.setattr(replay.os, "environ", GuardedEnv.fromkeys(secrets, "unused"))
    assert docker._client_env() == {}
    now = [100]
    monkeypatch.setattr(replay, "monotonic", lambda: now[0])

    def timeout(cmd, *, remaining, env, **kwargs):
        now[0] += cfg["task_timeout_seconds"]
        assert remaining() == 0 and not secrets.intersection(env)
        return "timeout"

    monkeypatch.setattr(replay, "run_worker", timeout)
    assert replay._check_one(records[0], cfg_path, cfg, root, work)["reason"] == "Environment worker timeout."
    assert not list(work.iterdir())


@pytest.mark.parametrize("crash", [False, True])
def test_worker_crash_or_timeout_and_tree_cleanup(experiment, monkeypatch, tmp_path, crash):
    cfg, records, _, _, out, _, run = experiment
    key = "private-worker-fixture"
    monkeypatch.setenv("FIXTURE_KEY", key)
    diagnostic = "x" * 4100 + " tail " + " ".join(credential_forms(key)) + " Authorization: Bearer opaque"
    child_mark = tmp_path / "survived"
    child = f"import time, pathlib; time.sleep(2); pathlib.Path({str(child_mark)!r}).touch()"
    action = "sys.exit(4)" if crash else "time.sleep(20)"
    sleeper = (
        f"import subprocess, sys, time; print({diagnostic!r}, file=sys.stderr, flush=True); "
        f"subprocess.Popen([sys.executable, '-c', {child!r}]); {action}"
    )
    real = replay.run_worker
    monkeypatch.setattr(replay, "run_worker", lambda cmd, **kw: real([sys.executable, "-c", sleeper], **kw))
    cfg.update(task_timeout_seconds=0.5)
    result = run()
    assert list(result["tasks"].values()) == ["error"] * len(records)
    for t in records:
        log = (out / "tasks" / t.id / "worker.log").read_text(encoding="utf-8")
        assert len(log) <= 4000 and " tail " in log and "opaque" not in log
        assert not any(value in log for value in credential_forms(key))
    if not (crash and os.name == "nt"):
        time.sleep(2)
        assert not child_mark.exists()


def test_github_wait_excluded_across_completed_and_active_rounds(tmp_path, monkeypatch):
    path = tmp_path / "clock.json"
    monkeypatch.setattr(replay, "monotonic", lambda: 1020)
    assert replay._remaining(path, 1000, 30) == 10
    save(path, [5, 1010])
    assert replay._remaining(path, 1000, 30) == 25
    save(path, [15, None])
    assert replay._remaining(path, 1000, 30) == 25


def test_report_uses_all_attempts_and_hides_individual_test_results(experiment, monkeypatch):
    cfg, records, _, _, out, _, run = experiment
    cfg.update(split="test", allow_test=True)
    cfg["repair"].update(protocol="openai", reasoning_effort="none")
    records[:] = [replace(r, split="test") for r in records[:2]]

    def one(t, config, root, out, work):
        directory = out / "tasks" / t.id
        directory.mkdir(parents=True)
        r = initial_result(t.id, "no-skill", "unknown")
        r["verdict"] = "fixed" if t.id == "sample-1" else "error"
        r["usage"]["cost_usd"] = 0.1 if r["verdict"] == "fixed" else 0.3
        events = [
            dict(event="session_start", model="unknown", price_known=False),
            dict(event="flow_gate", round=1, gate="review", status="fail"),
            dict(event="flow_gate", round=1, gate="outer", status="fail"),
            dict(event="flow_gate", round=2, gate="review", status="flag"),
            dict(event="flow_gate", round=2, gate="outer", status="error"),
            dict(event="flow_gate", round=3, gate="review", status="fail"),
            dict(event="model_call"),
        ]
        (directory / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        return finish_result(r, directory, time.monotonic(), [])

    monkeypatch.setattr(replay, "run_one", one)
    run()
    md = replay.report(out)
    assert "1/2 (50.00%, 9.45–90.55%)" in md and "| outer | 2 | 2 |" in md
    assert "| cost_usd | 0.2 | 0.3 |" in md and "0.400000" in md and "default pricing: unknown" in md
    assert "| model_calls | 1.0 | 1 |" in md and "sample-" not in md
    assert "| Local environment | Tasks |" in md and "| not_started | 2 |" in md
    assert "| fail | fail | 2 |" in md and "| flag | error | 2 |" in md and "Repair reasoning effort: none" in md
