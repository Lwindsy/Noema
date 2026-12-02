import json
from hashlib import sha256
from random import Random

import pytest

from agents.ci.bench.task import Task, write_tasks
from eval import ci_stats as stats


@pytest.mark.parametrize(("left", "right", "p"), [(8, 1, 20 / 512), (1, 8, 20 / 512), (5, 5, 1), (0, 0, 1)])
def test_exact_mcnemar(left, right, p):
    a = [True] * left + [False] * right + [True]
    b = [False] * left + [True] * right + [True]

    def outcomes(fixed):
        return [stats.Outcome("fixed" if v else "rejected", False, 0, 0) for v in fixed]

    pair = stats._pair(outcomes(a), outcomes(b), range(len(a)))
    assert pair["mcnemar_p"] == p
    assert (pair["both_fixed"], pair["left_only"], pair["right_only"]) == (1, left, right)


def test_wilson_and_seeded_inference():
    rows = [stats.Outcome("fixed" if i < 5 else "gave_up", False, 0, 0) for i in range(10)]
    assert stats._rate(rows, range(10))["wilson95"] == pytest.approx([0.23659, 0.76341], abs=1e-5)
    left = [rows[7], rows[7], rows[7], rows[0]]
    right = [rows[0], rows[7], rows[7], rows[7]]

    def interval():
        return stats._cluster_interval(left, right, [[0, 1, 2], [3]], 1000, Random(42))

    limits = interval()
    assert limits == interval()
    assert limits == pytest.approx([-1, 1 / 3])
    diffs = [1, 2, 3, 0]
    p = stats._sign_flip(diffs, 10000, Random(42))
    assert p == stats._sign_flip(diffs, 10000, Random(42))
    assert p == pytest.approx(0.25, abs=0.02)
    assert stats._sign_flip([0, 0], 10, Random(42)) == 1


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def trial(tmp_path):
    import_dir = tmp_path / "import"
    manifest = import_dir / "tasks" / "dev.jsonl"
    manifest.parent.mkdir(parents=True)
    ids = [f"t{i}" for i in range(6)]
    projects = ("A", "A", "A", "B", "B", "C")
    write_tasks(
        manifest,
        (
            Task(
                i,
                "fixture",
                "dev",
                "python",
                repo,
                "a" * 40,
                "2024-01-01T00:00:00Z",
                "ci.yml",
                None,
                None,
                None,
                None,
                "unused",
                "b" * 40,
            )
            for i, repo in zip(ids, (f"upstream/{p}" for p in projects))
        ),
    )
    forks = [
        dict(
            source=f"upstream/{p}",
            target=f"noema-ci-eval/{p}",
            tasks=[dict(task_id=i, repo=f"upstream/{p}") for i, project in zip(ids, projects) if project == p],
        )
        for p in sorted(set(projects))
    ]
    write(tmp_path / "forks.json", dict(org="noema-ci-eval", forks=forks))
    arms = [
        ("no-skill", ["fixed", "error", "gave_up", "fixed", "rejected", "gave_up"], []),
        ("layered-skill", ["fixed", "fixed", "gave_up", "gave_up", "fixed", "gave_up"], [1, 3, 4]),
        ("repo-skill", ["fixed", "error", "fixed", "fixed", "error", "gave_up"], [2, 4]),
    ]
    directories = []
    for arm, verdicts, injected in arms:
        directory = tmp_path / arm
        directories.append(directory)
        config = dict(arm=arm, split="dev", repair=dict(model="fixture"), outer=dict(forks_plan="../forks.json"))
        write(
            directory / "run.json",
            dict(
                config=config,
                config_directory=str(directory),
                git_commit="abc123",
                task_ids=ids,
                manifest_sha256="fixture",
            ),
        )
        for n, (i, verdict) in enumerate(zip(ids, verdicts)):
            offset = int(n in injected)
            row = dict(
                task_id=i,
                arm=arm,
                model="fixture",
                verdict=verdict,
                usage=dict(cost_usd=n + offset),
                wall_seconds=10 - n - 2 * offset,
            )
            if offset:
                row["skills_injected"] = ["example"]
            elif arm != "no-skill":
                row.update(skills_injected=[], shared_from="no-skill")
            write(directory / "tasks" / i / "result.json", row)
    return directories, import_dir


def test_three_arm_report(trial, tmp_path):
    runs, import_dir = trial
    out = tmp_path / "report"
    assert (
        stats.main(
            [
                *map(str, runs),
                "--import-dir",
                str(import_dir),
                "--out",
                str(out),
                "--draws",
                "200",
                "--exclude-repo",
                "noema-ci-eval/B",
                "--exclude-repo",
                "noema-ci-eval/A",
            ]
        )
        == 0
    )
    report = json.loads((out / "report.json").read_bytes())
    assert (out / "report.md").read_text(encoding="utf-8") == stats.markdown(report)
    assert [row["fixed"] for row in report["success"]] == [2, 3, 3]
    assert [row["injected"] for row in report["success"]] == [0, 3, 2]
    assert report["success"][0]["verdicts"]["error"] == 1
    pair, *others = report["pairs"]
    assert pair["comparison"] == "primary" and pair["significant"] is False
    assert all(r["comparison"] == "exploratory" and r["significant"] is None for r in others)
    assert [pair[k] for k in ("both_fixed", "left_only", "right_only", "neither")] == [1, 1, 2, 2]
    subset = report["injection"][0]
    assert [subset[k] for k in ("overall_delta", "injected_delta", "injection_rate")] == [1 / 6, 1 / 3, 1 / 2]
    assert [subset[k] for k in ("both_fixed", "left_only", "right_only", "neither")] == [0, 1, 2, 0]
    assert report["injection"][2]["n"] == 4
    assert report["macro_average"][0]["rate"] == pytest.approx(5 / 18)
    assert report["repositories"][0] == dict(repo="noema-ci-eval/A", run="no-skill", fixed=1, n=3, rate=1 / 3)
    a, b, c = [r for r in report["sensitivity"] if r["comparison"] == "primary"]
    assert (a["excluded"], a["n"], a["delta"]) == ("noema-ci-eval/A", 3, 0)
    assert (b["excluded"], b["n"], b["delta"]) == ("noema-ci-eval/B", 4, 0.25)
    assert (c["excluded"], c["n"], c["delta"]) == ("noema-ci-eval/C", 5, 0.2)
    assert [r["n"] for r in report["error_free_success"]] == [4] * 3
    assert report["error_free_pairs"][0]["delta"] == -0.25
    assert report["secondary"][0]["median"] == report["secondary"][0]["mean"] == 2.5
    assert [r["mean_delta"] for r in report["secondary_pairs"][:2]] == [0.5, -1]


@pytest.mark.parametrize("mismatch", ["task_ids", "git_commit", "missing_result"])
def test_invalid_runs_produce_no_report(trial, tmp_path, mismatch):
    runs, import_dir = trial
    path = runs[1] / "run.json"
    record = json.loads(path.read_bytes())
    if mismatch == "missing_result":
        (runs[1] / "tasks/t0/result.json").unlink()
    else:
        record[mismatch] = record["task_ids"][:-1] if mismatch == "task_ids" else "different"
        write(path, record)
    out = tmp_path / "report"
    with pytest.raises(SystemExit) as exc:
        stats.main([*map(str, runs), "--import-dir", str(import_dir), "--out", str(out)])
    assert exc.value.code == 2 and not out.exists()
    if mismatch == "git_commit":
        trial_report = stats.analyze(runs, import_dir, draws=5, dev_trial=True)
        assert trial_report["method"]["dev_trial"]
        record["config"]["split"] = "test"
        write(path, record)
        with pytest.raises(ValueError, match="development"):
            stats.analyze(runs, import_dir, draws=5, dev_trial=True)
        with pytest.raises(ValueError, match="same dev or test split"):
            stats.analyze(runs, import_dir, draws=5)


@pytest.mark.parametrize("field", ["model", "manifest_sha256"])
def test_formal_report_requires_matching_model_and_manifest(trial, tmp_path, capsys, field):
    runs, import_dir = trial
    path = runs[-1] / "run.json"
    record = json.loads(path.read_bytes())
    target = record["config"]["repair"] if field == "model" else record
    target[field] = "different"
    write(path, record)
    out = tmp_path / "report"
    with pytest.raises(SystemExit) as exc:
        stats.main([*map(str, runs), "--import-dir", str(import_dir), "--out", str(out)])
    assert exc.value.code == 2 and field in capsys.readouterr().err and not out.exists()
    assert stats.analyze(runs, import_dir, draws=5, dev_trial=True)["method"]["dev_trial"]


def test_relocated_plan_clusters_upstream_forks_together(trial, tmp_path):
    runs, import_dir = trial
    plan_path = tmp_path / "forks.json"
    plan = json.loads(plan_path.read_bytes())
    first, second, third = plan["forks"]
    first["tasks"].extend(second["tasks"])
    plan["forks"] = [first, third]
    moved = tmp_path / "moved.json"
    write(moved, plan)
    plan_path.unlink()
    out = tmp_path / "report"
    stats.main([*map(str, runs), "--import-dir", str(import_dir), "--out", str(out), "--forks-plan", str(moved)])
    report = json.loads((out / "report.json").read_bytes())
    method = report["method"]
    assert method["clusters"] == 2 and method["forks_plan"] == str(moved)
    assert method["forks_plan_sha256"] == sha256(moved.read_bytes()).hexdigest()
    assert report["repositories"][0] == dict(repo="noema-ci-eval/A", run="no-skill", fixed=2, n=5, rate=0.4)
    assert report["macro_average"][0]["rate"] == 0.2
    assert report["pairs"][0]["cluster95"] == pytest.approx([0, 0.2])


def test_missing_mapping_and_development_fallback(trial, tmp_path):
    runs, import_dir = trial
    path = tmp_path / "forks.json"
    plan = json.loads(path.read_bytes())
    plan["forks"][0]["tasks"][0]["repo"] = "other/A"
    write(path, plan)
    with pytest.raises(ValueError, match="No evaluation repository mapped for t0"):
        stats.analyze(runs, import_dir)
    report = stats.analyze(runs, import_dir, draws=5, dev_trial=True, exclude_repos=["upstream/A"])
    assert report["method"]["upstream_fallback_tasks"] == ["t0"]
    assert report["method"]["clusters"] == 4
    assert [r["excluded"] for r in report["sensitivity"] if r["left"] == "no-skill" and r["right"] == "repo-skill"] == [
        "noema-ci-eval/A",
        "noema-ci-eval/B",
        "noema-ci-eval/C",
        "upstream/A",
    ]


def test_mismatched_fork_plans(trial):
    runs, import_dir = trial
    path = runs[-1] / "run.json"
    record = json.loads(path.read_bytes())
    record["config"]["outer"]["forks_plan"] = "other.json"
    write(path, record)
    with pytest.raises(ValueError, match="same forks_plan"):
        stats.analyze(runs, import_dir)
