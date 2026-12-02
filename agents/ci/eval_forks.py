"""Plan, provision and audit a set of evaluation forks."""

import json
from pathlib import Path
import sys
import time

from .github_api import (
    ADMIN_ENV,
    DEFAULT_ORG,
    EVAL_ENV,
    APIError,
    GitHubAPI,
    component,
    repository,
    role_token,
)
from .task import read_tasks


def _network(info):
    source = info.get("source") if info["fork"] else info
    if not isinstance(source, dict) or not isinstance(source.get("full_name"), str):
        raise ValueError("GitHub did not identify the fork network root")
    return repository(source["full_name"])


def _state(api, target, source, *, deadline=None):
    try:
        info = api.request("GET", "/repos/" + target, deadline=deadline)
    except APIError as exc:
        if exc.status == 404:
            return "missing"
        raise
    return "ready" if info["fork"] and _network(info).casefold() == source.casefold() else "wrong_source"


def plan_forks(tasks, api, org=DEFAULT_ORG):
    component(org)
    groups, cache, unavailable = {}, {}, []
    for task in tasks:
        key = task.repo.casefold()
        if key not in cache:
            try:
                info = api.request("GET", "/repos/" + repository(task.repo))
                cache[key] = _network(info), info["fork"], None
            except (APIError, KeyError, ValueError) as exc:
                cache[key] = None, None, str(exc)
        source, is_fork, reason = cache[key]
        if reason:
            unavailable.append(dict(task_id=task.id, repo=task.repo, reason=reason))
        else:
            group = groups.setdefault(source.casefold(), dict(source=source, tasks=[]))
            group["tasks"].append(dict(task_id=task.id, repo=task.repo, is_fork=is_fork))

    forks, used = [], set()
    for group in groups.values():
        owner, name = group["source"].split("/")
        target_name = name
        if name.casefold() in used:
            target_name = f"{owner}-{name}"
            suffix = 2
            while target_name.casefold() in used:
                target_name = f"{owner}-{name}-{suffix}"
                suffix += 1
        used.add(target_name.casefold())
        target = f"{org}/{target_name}"
        try:
            state = _state(api, target, group["source"])
        except (APIError, KeyError, ValueError) as exc:
            unavailable.extend(dict(t, source=group["source"], target=target, reason=str(exc)) for t in group["tasks"])
            continue
        forks.append(dict(group, target=target, state=state, renamed=target_name != name))
    return dict(org=org, forks=forks, unavailable=unavailable)


def _validated(plan, org):
    component(org)
    if plan["org"].casefold() != org.casefold():
        raise ValueError("Plan organisation does not match the requested organisation")
    for fork in plan["forks"]:
        repository(fork["source"])
        if repository(fork["target"]).split("/")[0].casefold() != org.casefold():
            raise ValueError("Plan target is outside the evaluation organisation")
    return plan["forks"]


def fork_target(task, forks):
    """Return the unique evaluation repository matching both the task ID and its upstream."""
    targets = [f["target"] for f in forks
               if any(t["task_id"] == task.id and t["repo"] == task.repo for t in f["tasks"])]
    if not targets:
        return None
    target, = targets
    return target


def apply_forks(
    plan, api, *, org=DEFAULT_ORG, execute=False, clock=time.time, sleep=time.sleep, wait=120, interval=2
):
    forks = _validated(plan, org)
    if execute and not api.authenticated:
        raise ValueError("Executing the plan requires an admin token or authenticated gh")
    if wait <= 0 or interval <= 0:
        raise ValueError("Expected positive fork readiness limits")
    results = []
    for fork in forks:
        target, source = fork["target"], fork["source"]
        state = _state(api, target, source) if execute else fork["state"]
        if state == "wrong_source":
            results.append(dict(target=target, action="blocked: wrong source"))
            continue
        needs_fork = state == "missing"
        action = "create fork and enable Actions" if needs_fork else "ensure Actions enabled"
        if execute:
            if needs_fork:
                try:
                    api.request(
                        "POST",
                        f"/repos/{source}/forks",
                        dict(organization=org, name=target.split("/")[1], default_branch_only=True),
                    )
                except APIError as exc:
                    if exc.status != 422:
                        raise
                deadline = clock() + wait
                while (state := _state(api, target, source, deadline=deadline)) == "missing":
                    if clock() >= deadline:
                        raise TimeoutError(f"Fork did not become available: {target}")
                    sleep(min(interval, deadline - clock()))
                if state != "ready":
                    raise ValueError(f"Fork source mismatch: {target}")
            path = f"/repos/{target}/actions/permissions"
            permissions = api.request("GET", path)
            if permissions.get("enabled") is not True or permissions.get("allowed_actions") != "all":
                api.request("PUT", path, dict(enabled=True, allowed_actions="all"))
            else:
                action = "fork ready; Actions already enabled" if needs_fork else "already configured"
        results.append(dict(target=target, action=action))
    return results


def check_forks(plan, api, org=DEFAULT_ORG):
    forks = _validated(plan, org)

    def lookup(path, key):
        try:
            return api.request("GET", path)[key]
        except (APIError, KeyError):
            return None

    results = []
    for fork in forks:
        target = fork["target"]
        try:
            state = _state(api, target, fork["source"])
        except (APIError, ValueError, KeyError):
            state = "unknown"
        path = f"/repos/{target}/actions/"
        enabled = lookup(path + "permissions", "enabled") if state != "missing" else None
        count = lookup(path + "secrets?per_page=1", "total_count") if state != "missing" else None
        results.append(
            dict(
                target=target,
                state=state,
                exists=state not in ("missing", "unknown"),
                source_ok=state == "ready",
                actions_enabled=enabled,
                repo_secrets=count,
                secrets_ok=count == 0,
                passed=state == "ready" and enabled is True and count == 0,
            )
        )
    return dict(forks=results, org_secrets=lookup(f"/orgs/{org}/actions/secrets?per_page=1", "total_count"))


def register_cli(commands):
    forks = commands.add_parser("forks", help="Prepare evaluation forks")
    actions = forks.add_subparsers(dest="action", required=True)
    for name in ("plan", "apply", "check"):
        cmd = actions.add_parser(name)
        cmd.add_argument("--org", default=DEFAULT_ORG)
        cmd.add_argument("--admin-token-env", default=ADMIN_ENV)
        cmd.add_argument(
            "--via-gh", action="store_true", help="Use the current gh login for management requests"
        )
        if name == "plan":
            cmd.add_argument("--tasks", type=Path, required=True)
            cmd.add_argument("--task", action="append", help="Select a task ID (repeatable)")
            cmd.add_argument("--task-file", type=Path, help="Read additional task IDs, one per line")
            cmd.add_argument("--out", type=Path, required=True)
        else:
            cmd.add_argument("--plan", type=Path, required=True)
            if name == "apply":
                cmd.add_argument("--execute", action="store_true")


def run_cli(args):
    api = (
        GitHubAPI(via_gh=True)
        if args.via_gh
        else GitHubAPI(role_token(args.admin_token_env, forbidden=EVAL_ENV))
    )
    if args.action in ("plan", "check") and not api.authenticated:
        print("Anonymous GitHub API requests are limited to 60 per hour.", file=sys.stderr)
    if args.action == "plan":
        tasks = list(read_tasks(args.tasks))
        ids = set(args.task or [])
        if args.task_file is not None:
            ids.update(
                s.strip() for s in args.task_file.read_text(encoding="utf-8-sig").splitlines() if s.strip()
            )
        if ids - {t.id for t in tasks}:
            raise ValueError("Unknown task ID in selection")
        selected = args.task is not None or args.task_file is not None
        plan = plan_forks((t for t in tasks if not selected or t.id in ids), api, args.org)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print("SOURCE\tTARGET\tSTATE\tTASK IDS")
        for fork in plan["forks"]:
            print(
                f"{fork['source']}\t{fork['target']}\t{fork['state']}\t{', '.join(t['task_id'] for t in fork['tasks'])}"
            )
        for item in plan["unavailable"]:
            print(f"{item['repo']}\t-\tunavailable\t{item['task_id']} ({item['reason']})")
        return 0
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if args.action == "apply":
        rows = apply_forks(plan, api, org=args.org, execute=args.execute)
        print(json.dumps(dict(dry_run=not args.execute, forks=rows), indent=2))
        return int(any(r["action"].startswith("blocked") for r in rows))
    result = check_forks(plan, api, args.org)
    print(json.dumps(result, indent=2))
    return int(any(not r["passed"] for r in result["forks"]))
