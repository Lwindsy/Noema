"""Paired CI repair statistics. Run with python -m eval.ci_stats --help."""

import argparse
import json
import math
import ntpath
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path, PureWindowsPath
from random import Random
from statistics import mean, median, quantiles

from agents.ci.bench.task import read_tasks
from agents.ci.github.eval_forks import fork_target, validated_plan
from agents.ci.github.github_api import DEFAULT_ORG, component
from eval.run_gaia import _mcnemar_exact, _wilson


@dataclass(frozen=True)
class Outcome:
    verdict: str
    injected: bool
    cost_usd: float
    wall_seconds: float

    @property
    def fixed(self):
        return self.verdict == "fixed"


def _outcome(directory, task_id):
    row = json.loads((directory / "tasks" / component(task_id) / "result.json").read_bytes())
    if row["task_id"] != task_id:
        raise ValueError(f"Result does not match task {task_id} in {directory}")
    costs = row["usage"]["cost_usd"], row["wall_seconds"]
    if not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in costs):
        raise ValueError(f"Invalid cost or duration for {task_id}")
    return Outcome(row["verdict"], bool(row.get("skills_injected")), *costs)


def _rate(rows, ids):
    verdicts = Counter(rows[i].verdict for i in ids)
    n, fixed = len(ids), verdicts["fixed"]
    return dict(
        n=n,
        fixed=fixed,
        rate=fixed / n if n else None,
        wilson95=list(_wilson(fixed, n)) if n else None,
        verdicts=dict(sorted(verdicts.items())),
    )


def _pair(left, right, ids):
    counts = Counter((left[i].fixed, right[i].fixed) for i in ids)
    left_only, right_only = counts[True, False], counts[False, True]
    return dict(
        n=len(ids),
        both_fixed=counts[True, True],
        left_only=left_only,
        right_only=right_only,
        neither=counts[False, False],
        delta=(right_only - left_only) / len(ids) if ids else None,
        mcnemar_p=_mcnemar_exact(left_only, right_only) if ids else None,
    )


def _cluster_interval(left, right, groups, draws, rng):
    clusters = [(sum(right[i].fixed - left[i].fixed for i in ids), len(ids)) for ids in groups]
    samples = []
    for _ in range(draws):
        selected = rng.choices(clusters, k=len(clusters))
        samples.append(sum(d for d, _ in selected) / sum(n for _, n in selected))
    if draws == 1:
        return samples * 2
    cuts = quantiles(samples, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def _sign_flip(diffs, draws, rng):
    nonzero = [d for d in diffs if d]
    threshold = abs(math.fsum(nonzero))
    if not threshold:
        return 1.0
    extreme = 0
    for _ in range(draws):
        observed = abs(math.fsum(d if rng.getrandbits(1) else -d for d in nonzero))
        extreme += observed >= threshold or math.isclose(observed, threshold, rel_tol=1e-14)
    return (extreme + 1) / (draws + 1)


def _configured_plan(record, directory):
    path = record["config"]["outer"]["forks_plan"]
    base = record.get("config_directory", directory)
    if PureWindowsPath(path).is_absolute() or PureWindowsPath(base).is_absolute():
        return PureWindowsPath(ntpath.normpath(PureWindowsPath(base) / path))
    return (Path(base) / path).resolve()


def analyze(directories, import_dir, *, forks_plan=None, exclude_repos=(), draws=10000, seed=32, dev_trial=False):
    if len(directories) < 2 or draws < 1:
        raise ValueError("Provide at least two runs and a positive draw count")
    records = [json.loads((d / "run.json").read_bytes()) for d in directories]
    ids = records[0]["task_ids"]
    if not ids or len(ids) != len(set(ids)) or any(r["task_ids"] != ids for r in records):
        raise ValueError("Expected identical, nonempty task lists without duplicates")
    splits = {r["config"]["split"] for r in records}
    if dev_trial and splits != {"dev"}:
        raise ValueError("The development trial requires development runs")
    if len(splits) != 1 or not splits <= {"dev", "test"}:
        raise ValueError("Expected the same dev or test split across runs")
    if not all(r["git_commit"] for r in records) or (not dev_trial and len({r["git_commit"] for r in records}) != 1):
        raise ValueError("Missing or different Git commits")
    if not dev_trial:
        models = {r["config"]["repair"].get("model") for r in records}
        if len(models) != 1 or not all(models):
            raise ValueError("Missing or different repair models (config.repair.model)")
        manifests = {r.get("manifest_sha256") for r in records}
        if len(manifests) != 1 or not all(manifests):
            raise ValueError("Missing or different manifest_sha256 values")
    configured = {_configured_plan(r, d) for r, d in zip(records, directories)}
    if len(configured) != 1:
        raise ValueError("Expected the same forks_plan across runs")
    plan_path = Path(forks_plan or configured.pop()).resolve()
    plan_data = plan_path.read_bytes()
    forks = validated_plan(json.loads(plan_data), DEFAULT_ORG)
    tasks = {}
    split = records[0]["config"]["split"]
    for task in read_tasks(import_dir / "tasks" / f"{split}.jsonl"):
        if task.id in tasks:
            raise ValueError(f"Duplicate manifest task {task.id}")
        tasks[task.id] = task
    repos, fallback = {}, []
    groups = defaultdict(list)
    for i in ids:
        target = fork_target(tasks[i], forks)
        if target is None:
            if not dev_trial:
                raise ValueError(f"No evaluation repository mapped for {i} ({tasks[i].repo})")
            target = tasks[i].repo
            fallback.append(i)
        repos[i] = target
        groups[target].append(i)
    largest = sorted(groups, key=lambda repo: (-len(groups[repo]), repo))[:3]
    exclusions = list(dict.fromkeys([*largest, *exclude_repos]))
    if set(exclusions) - groups.keys():
        raise ValueError("Unknown excluded repository")

    runs = [{i: _outcome(d, i) for i in ids} for d in directories]
    names = [d.resolve().name for d in directories]
    if len(set(names)) != len(names):
        names = [str(d.resolve()) for d in directories]
    if len(set(names)) != len(names):
        raise ValueError("Expected distinct run directories")
    clean_ids = [i for i in ids if all(rows[i].verdict != "error" for rows in runs)]
    report = dict(
        method=dict(
            seed=seed,
            draws=draws,
            dev_trial=dev_trial,
            largest_repos=largest,
            forks_plan=str(plan_path),
            forks_plan_sha256=sha256(plan_data).hexdigest(),
            repository_identity="Forks of the same upstream project count as one evaluation repository."
            + (" Unmapped development tasks use their upstream repository." if dev_trial else ""),
            clusters=len(groups),
            upstream_fallback_tasks=fallback,
            delta="Right minus left; rates and differences are proportions.",
            injected="At least one arm of the pair injected a skill.",
            bootstrap="Sample repositories with replacement; pool their tasks; percentile 95% CI.",
            permutation="Two-sided task-level sign flip of paired means with plus-one correction.",
            primary="no-skill vs layered-skill; two-sided exact McNemar p < 0.05.",
        ),
        runs=[],
        success=[],
        pairs=[],
        injection=[],
        repositories=[],
        macro_average=[],
        sensitivity=[],
        secondary=[],
        secondary_pairs=[],
        error_free_success=[],
        error_free_pairs=[],
    )
    metrics = ("cost_usd", "wall_seconds")
    for name, run, rows in zip(names, records, runs):
        cfg = run["config"]
        report["runs"].append(
            dict(
                run=name,
                arm=cfg["arm"],
                model=cfg["repair"]["model"],
                commit=run["git_commit"],
                tasks=len(ids),
                manifest_sha256=run.get("manifest_sha256"),
                config=cfg,
            )
        )
        injected = sum(row.injected for row in rows.values())
        report["success"].append(
            dict(run=name, **_rate(rows, ids), injected=injected, injection_rate=injected / len(ids))
        )
        report["error_free_success"].append(dict(run=name, **_rate(rows, clean_ids)))
        rates = []
        for repo, subset in sorted(groups.items()):
            fixed = sum(rows[i].fixed for i in subset)
            rate = fixed / len(subset)
            rates.append(rate)
            report["repositories"].append(dict(repo=repo, run=name, fixed=fixed, n=len(subset), rate=rate))
        report["macro_average"].append(dict(run=name, rate=mean(rates)))
        for metric in metrics:
            values = [getattr(row, metric) for row in rows.values()]
            report["secondary"].append(dict(run=name, metric=metric, median=median(values), mean=mean(values)))

    for a, b in combinations(range(len(runs)), 2):
        left, right = runs[a], runs[b]
        arms = {records[k]["config"]["arm"] for k in (a, b)}
        primary = not dev_trial and arms == {"no-skill", "layered-skill"}
        label = dict(left=names[a], right=names[b], comparison="primary" if primary else "exploratory")

        def comparison(subset):
            pair = _pair(left, right, subset)
            significant = pair["mcnemar_p"] < 0.05 if primary and subset else None
            return dict(**label, **pair, significant=significant)

        overall = comparison(ids)
        interval = _cluster_interval(left, right, groups.values(), draws, Random(seed))
        report["pairs"].append(dict(**overall, cluster95=interval))
        subset = [i for i in ids if left[i].injected or right[i].injected]
        injected_pair = _pair(left, right, subset)
        report["injection"].append(
            dict(
                **label,
                overall_delta=overall["delta"],
                injected_delta=injected_pair.pop("delta"),
                injection_rate=len(subset) / len(ids),
                **injected_pair,
            )
        )
        for repo in exclusions:
            report["sensitivity"].append(dict(excluded=repo, **comparison([i for i in ids if repos[i] != repo])))
        report["error_free_pairs"].append(comparison(clean_ids))
        for metric in metrics:
            diffs = [getattr(right[i], metric) - getattr(left[i], metric) for i in ids]
            report["secondary_pairs"].append(
                dict(**label, metric=metric, mean_delta=mean(diffs), sign_flip_p=_sign_flip(diffs, draws, Random(seed)))
            )
    return report


def _cell(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list):
        return "[" + ", ".join(map(_cell, value)) + "]"
    if isinstance(value, dict):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).replace("|", r"\|").replace("\n", " ")


def markdown(report):
    lines = ["# Paired CI repair report"]
    for section, rows in report.items():
        lines += ["", "## " + section.replace("_", " ").capitalize(), ""]
        if section == "method":
            lines.extend(f"- {k.replace('_', ' ').capitalize()}: {_cell(v)}" for k, v in rows.items())
            continue
        columns = list(rows[0])
        lines.append("| " + " | ".join(k.replace("_", " ") for k in columns) + " |")
        lines.append("| " + " | ".join("---" for _ in columns) + " |")
        lines.extend("| " + " | ".join(_cell(row[k]) for k in columns) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("comparisons", nargs="+", type=Path)
    parser.add_argument(
        "--import-dir", type=Path, required=True, help="Replay import directory containing tasks/<split>.jsonl"
    )
    parser.add_argument("--out", type=Path, required=True, help="Directory for report.md and report.json")
    parser.add_argument("--forks-plan", type=Path, help="Local path to the common evaluation-forks plan")
    parser.add_argument(
        "--exclude-repo", action="append", default=[], help="Additional evaluation repository to exclude"
    )
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument(
        "--dev-trial",
        action="store_true",
        help="Allow different commits, models and manifest hashes in development trials",
    )
    args = parser.parse_args(argv)
    try:
        report = analyze(
            [args.baseline, *args.comparisons],
            args.import_dir,
            forks_plan=args.forks_plan,
            exclude_repos=args.exclude_repo,
            draws=args.draws,
            seed=args.seed,
            dev_trial=args.dev_trial,
        )
        md = markdown(report)
        data = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(md, encoding="utf-8")
    (args.out / "report.json").write_text(data + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
