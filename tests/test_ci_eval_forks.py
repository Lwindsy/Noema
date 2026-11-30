import json
import io
from types import SimpleNamespace

import pytest

from agents.ci import cli
from agents.ci import github_api
from agents.ci.eval_forks import apply_forks, check_forks, plan_forks
from agents.ci.github_api import APIError, GitHubAPI
from agents.ci.task import Task, write_tasks


def task(name, repo):
    return SimpleNamespace(id=name, repo=repo)


def upstream(name):
    return {"full_name": name, "fork": False}


def fork(name, root):
    return {"full_name": name, "fork": True, "source": {"full_name": root}}


class Service:
    def __init__(self):
        self.repos = {
            "up/demo": upstream("up/demo"),
            "copy/demo": fork("copy/demo", "up/demo"),
            "other/demo": upstream("other/demo"),
        }
        self.calls = []
        self.enabled = False
        self.secret_count = 0
        self.break_put = False
        self.delay = 0

    def __call__(self, method, path, payload, token, timeout):
        self.calls.append((method, path, payload))
        name = "/".join(path.split("/")[2:4])
        if path.startswith("/orgs/"):
            return 200, {}, {"total_count": 2}
        if path.endswith("/forks"):
            target = payload["organization"] + "/" + payload["name"]
            self.repos[target] = fork(target, name)
            return 202, {}, {}
        if path.endswith("/actions/permissions"):
            if method == "PUT":
                if self.break_put:
                    self.break_put = False
                    return 503, {}, {}
                self.enabled = True
            return 200, {}, {"enabled": self.enabled, "allowed_actions": "all"}
        if "/actions/secrets" in path:
            return 200, {}, {"total_count": self.secret_count}
        if self.delay and name.startswith("eval/") and name in self.repos:
            self.delay -= 1
            return 404, {}, {}
        repo = self.repos.get(name.lower())
        return (200, {}, repo) if repo else (404, {}, {})


def test_plan_networks_case_name_collision_and_states():
    svc = Service()
    svc.repos["eval/demo"] = fork("eval/demo", "Up/DEMO")
    svc.repos["eval/other-demo"] = upstream("eval/other-demo")
    tasks = [
        task("a", "copy/demo"),
        task("b", "UP/DEMO"),
        task("c", "up/demo"),
        task("d", "other/demo"),
        task("e", "gone/demo"),
    ]
    plan = plan_forks(tasks, GitHubAPI(exchange=svc), "eval")
    first, second = plan["forks"]
    assert (first["source"], first["target"], first["state"]) == ("up/demo", "eval/demo", "ready")
    assert [t["task_id"] for t in first["tasks"]] == ["a", "b", "c"]
    assert (second["target"], second["renamed"], second["state"]) == ("eval/other-demo", True, "wrong_source")
    assert plan["unavailable"][0]["task_id"] == "e" and "404" in plan["unavailable"][0]["reason"]
    assert sum(p.lower() == "/repos/up/demo" for _, p, _ in svc.calls) == 1


def test_idempotent_apply_after_partial_failure_and_check():
    svc = Service()
    now = [0]
    api = GitHubAPI("fake-admin", exchange=svc, clock=lambda: now[0])
    plan = plan_forks([task("a", "copy/demo")], api, "eval")
    svc.calls.clear()
    assert "create" in apply_forks(plan, api, org="eval")[0]["action"] and not svc.calls
    with pytest.raises(ValueError, match="admin token"):
        apply_forks(plan, GitHubAPI(exchange=svc), org="eval", execute=True)
    assert not svc.calls
    svc.break_put, svc.delay = True, 1
    with pytest.raises(APIError, match="503"):
        apply_forks(
            plan,
            api,
            org="eval",
            execute=True,
            clock=lambda: now[0],
            sleep=lambda n: now.__setitem__(0, now[0] + n),
        )
    apply_forks(plan, api, org="eval", execute=True)
    writes = [c for c in svc.calls if c[0] != "GET"]
    assert [c[0] for c in writes] == ["POST", "PUT", "PUT"]
    assert writes[0][2] == {"organization": "eval", "name": "demo", "default_branch_only": True}
    assert writes[-1][2] == {"enabled": True, "allowed_actions": "all"}
    svc.calls.clear()
    assert apply_forks(plan, api, org="eval", execute=True)[0]["action"] == "already configured"
    assert all(method == "GET" for method, _, _ in svc.calls)
    assert check_forks(plan, api, "eval")["forks"][0]["passed"]
    svc.secret_count = 1
    report = check_forks(plan, api, "eval")
    assert (
        report["org_secrets"] == 2
        and not report["forks"][0]["secrets_ok"]
        and not report["forks"][0]["passed"]
    )
    svc.enabled = False
    assert not check_forks(plan, api, "eval")["forks"][0]["actions_enabled"]
    svc.repos["eval/demo"] = fork("eval/demo", "wrong/repo")
    assert not check_forks(plan, api, "eval")["forks"][0]["source_ok"]
    svc.calls.clear()
    assert "blocked" in apply_forks(plan, api, org="eval", execute=True)[0]["action"]
    assert all(method == "GET" for method, _, _ in svc.calls)
    del svc.repos["eval/demo"]
    assert not check_forks(plan, api, "eval")["forks"][0]["exists"]


@pytest.mark.parametrize(
    ("status", "headers"), [(403, {"X-RateLimit-Reset": "103"}), (429, {"Retry-After": "3"})]
)
def test_rate_limit_and_retry_budget(status, headers):
    calls, sleeps = [], []

    def send(*args):
        calls.append(args[0])
        return (status, headers, {}) if len(calls) == 1 else (200, {}, {"ok": True})

    api = GitHubAPI(exchange=send, clock=lambda: 100, sleep=sleeps.append)
    assert api.request("GET", "/repos/a/b") == {"ok": True}
    assert calls == ["GET", "GET"] and sleeps == [3]
    api = GitHubAPI(
        exchange=lambda *a: (status, headers, {}), clock=lambda: 100, sleep=sleeps.append, max_retries=1
    )
    with pytest.raises(APIError):
        api.request("GET", "/repos/a/b")
    with pytest.raises(APIError):
        GitHubAPI(exchange=lambda *a: (429, {"Retry-After": "9999"}, {})).request("GET", "/repos/a/b")


def test_cli_plan_selection_and_dry_run_token_boundary(tmp_path, monkeypatch, capsys):
    svc = Service()
    admin, evaluator = "dummy-admin-private", "dummy-eval-private"
    monkeypatch.setenv("CUSTOM_ADMIN", admin)
    monkeypatch.setenv("NOEMA_CI_EVAL_TOKEN", evaluator)
    observed = []

    def api(token):
        observed.append(token)
        return GitHubAPI(token, exchange=svc)

    monkeypatch.setattr(cli.eval_forks, "GitHubAPI", api)

    def record(i, repo):
        return Task(
            i,
            "crb",
            "dev",
            "python",
            repo,
            "a" * 40,
            "2024-01-01T00:00:00Z",
            ".github/workflows/t.yml",
            None,
            None,
            None,
            None,
            "logs/t.txt",
            "b" * 40,
        )

    manifest, out = tmp_path / "tasks.jsonl", tmp_path / "plan.json"
    write_tasks(manifest, [record("a", "up/demo"), record("b", "other/demo")])
    assert (
        cli.main(
            [
                "forks",
                "plan",
                "--tasks",
                str(manifest),
                "--out",
                str(out),
                "--task",
                "a",
                "--org",
                "eval",
                "--admin-token-env",
                "CUSTOM_ADMIN",
            ]
        )
        == 0
    )
    assert len(json.loads(out.read_text(encoding="utf-8"))["forks"]) == 1
    monkeypatch.delenv("NOEMA_CI_ADMIN_TOKEN", raising=False)
    assert cli.main(["forks", "apply", "--plan", str(out), "--org", "eval"]) == 0
    assert observed == [admin, None]
    public = capsys.readouterr().out + out.read_text(encoding="utf-8")
    assert admin not in public and evaluator not in public
    assert all(method == "GET" for method, _, _ in svc.calls)


def test_unavailable_queries_do_not_hide_other_tasks():
    service = Service()

    def send(method, path, *args):
        if path == "/repos/denied/project":
            return 403, {}, {"message": "private diagnostic"}
        if path == "/repos/eval/other-demo":
            return 503, {}, {}
        return service(method, path, *args)

    plan = plan_forks(
        [task("a", "up/demo"), task("b", "other/demo"), task("c", "denied/project")],
        GitHubAPI(exchange=send),
        "eval",
    )
    assert [x["target"] for x in plan["forks"]] == ["eval/demo"]
    assert {t["task_id"] for t in plan["unavailable"]} == {"b", "c"}
    assert "private diagnostic" not in json.dumps(plan)


def test_scope_and_admin_role_rejected_before_io():
    api = GitHubAPI("dummy", exchange=lambda *a: pytest.fail("network access"))
    forged = {"org": "eval", "forks": [{"source": "up/demo", "target": "elsewhere/demo"}]}
    with pytest.raises(ValueError, match="outside"):
        apply_forks(forged, api, org="eval", execute=True)
    with pytest.raises(SystemExit):
        cli.main(
            [
                "forks",
                "plan",
                "--tasks",
                "unused",
                "--out",
                "unused",
                "--admin-token-env",
                "NOEMA_CI_EVAL_TOKEN",
            ]
        )


def test_inaccessible_secrets_cannot_pass_or_leak():
    service = Service()
    service.repos["eval/demo"] = fork("eval/demo", "up/demo")
    service.enabled = True
    secret = "dummy-private-admin-value"

    def send(method, path, *args):
        if "secrets?" in path:
            raise OSError(secret)
        return service(method, path, *args)

    api = GitHubAPI(secret, exchange=send)
    plan = plan_forks([task("a", "up/demo")], api, "eval")
    report = check_forks(plan, api, "eval")
    assert report["org_secrets"] is None and report["forks"][0]["repo_secrets"] is None
    assert not report["forks"][0]["passed"] and secret not in json.dumps(report)
    with pytest.raises(APIError) as error:
        api.request("GET", "/orgs/eval/actions/secrets?per_page=1")
    assert secret not in str(error.value)


def test_http_transport_uses_header_only_and_never_redirects(monkeypatch):
    secret = "dummy-admin-private"
    captured = []

    class Opener:
        def open(self, req, timeout):
            captured.append((req, timeout))
            body = io.BytesIO(b'{"enabled":true}')
            body.status = 200
            body.headers = {}
            return body

    def opener(handler):
        assert handler.redirect_request(None, None, None, None, None, None) is None
        return Opener()

    monkeypatch.setattr(github_api, "build_opener", opener)
    response = GitHubAPI(secret).request("PUT", "/repos/eval/demo/actions/permissions", {"enabled": True})
    req, timeout = captured[0]
    assert response == {"enabled": True} and timeout == 30
    assert req.get_header("Authorization") == "Bearer " + secret
    assert req.full_url == "https://api.github.com/repos/eval/demo/actions/permissions"
    assert secret.encode() not in req.data and req.get_method() == "PUT"
