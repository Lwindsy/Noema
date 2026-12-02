import json
from textwrap import indent
from types import SimpleNamespace

import pytest

from agents.ci.adapters import get_adapter
from agents.ci.experiment.outer_loop import rewrite_trigger
from agents.ci.repro.docker import DEFAULT_IMAGE
from agents.ci.workflow.job_identity import (
    REPLAY_EVENT,
    evaluate_condition,
    job_name_candidates,
    locate_failure,
    render_value,
)

pytest.importorskip("yaml")
adapter = get_adapter("python")


def derive(workflow, job="build", step="Test", failed_jobs=(), repo=None):
    task = SimpleNamespace(job_name=job, step_name=step, failed_jobs=failed_jobs)
    return adapter.env_spec(locate_failure(task, workflow), repo)


def test_setup_order_and_scoped_environment():
    spec = derive("""
env: {PACKAGE: base, KEEP: keep}
jobs:
  build:
    runs-on: ubuntu-latest
    env: {PACKAGE: project, ALSO: "${{ env.KEEP }}"}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: '3.12.1'}
      - name: Install
        run: pip install ${{ env.PACKAGE }}
        working-directory: subdir
        env: {PACKAGE: extras}
      - run: pip check
      - name: Test
        run: pytest ${{ env.FLAGS }}
        env: {FLAGS: -q}
        working-directory: tests
      - uses: project/later@v1
""")
    assert json.loads(json.dumps(spec)) == {
        "image": "python:3.12.1",
        "env": {"PACKAGE": "project", "KEEP": "keep", "ALSO": "keep"},
        "setup": [
            {
                "name": "Install",
                "run": "pip install extras",
                "working_directory": "subdir",
                "env": {"PACKAGE": "extras"},
            },
            {"name": "Run pip check", "run": "pip check", "working_directory": None, "env": {}},
        ],
        "repro_command": "pytest -q",
        "repro_env": {"FLAGS": "-q"},
        "repro_working_directory": "tests",
        "pypi_wayback": None,
        "blockers": [],
        "notes": [],
    }


def test_first_locatable_linux_matrix_job_and_default_step_name():
    workflow = """
jobs:
  build:
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        os: [windows-latest, ubuntu-latest]
        python: [3.10, '3.11']
    steps:
      - uses: actions/setup-python@v5
        with: {python-version: '${{ matrix.python }}'}
      - run: |
          pytest -q
          echo ${{ matrix.python }}
"""

    def failure(variant, step):
        return {"job_name": f"build ({variant})", "steps": [step]}

    spec = derive(
        workflow,
        failed_jobs=[
            failure("windows-latest, 3.10", "Run pytest -q"),
            failure("ubuntu-latest, 3.11", "unknown"),
            failure("ubuntu-latest, 3.10", "Run pytest -q"),
        ],
    )
    assert (spec["image"], spec["repro_command"], spec["blockers"]) == ("python:3.10", "pytest -q\necho 3.10\n", [])
    assert spec["repro_env"] == {} and spec["repro_working_directory"] is None


@pytest.mark.parametrize(
    ("definition", "step", "blockers"),
    [
        ("name: Other", "Test", ["job not located"]),
        ("strategy: {matrix: {n: [1, 2]}}\nname: build", "Test", []),
        ("steps: [{name: Other, run: pytest}]", "Test", ["step not located"]),
        ("steps: [{name: Test, run: one}, {name: Test, run: two}]", "Test", ["step not located"]),
        ("runs-on: macos-latest", "Test", ["runner not Linux"]),
        ("runs-on: '${{ runner.os }}'", "Test", ["runner unknown"]),
        ("container: python:3.11", "Test", ["job container"]),
        ("services: {pypi_wayback: {}, postgres: {}}", "Test", ["service: pypi_wayback", "service: postgres"]),
        ("env: {TOKEN: '${{ secrets.PRIVATE }}'}", "Test", ["secret: PRIVATE"]),
        ("steps: [{uses: tool/check@v1}]", "Run tool/check@v1", ["failed action: tool/check@v1"]),
        ("steps: [{uses: ./setup}, {name: Test, run: pytest}]", "Test", ["setup action: ./setup"]),
        ("steps: [{run: 'echo ${{ env.MISSING }}'}, {name: Test, run: pytest}]", "Test", []),
        ("steps: [{name: Test, run: pytest, if: needs.result}]", "Test", []),
    ],
)
def test_blockers(definition, step, blockers):
    fields = [definition]
    if "steps:" not in definition:
        fields.append("steps: [{name: Test, run: pytest}]")
    if "runs-on:" not in definition:
        fields.append("runs-on: ubuntu-latest")
    workflow = "jobs:\n  build:\n" + indent("\n".join(fields), "    ")
    spec = derive(workflow, step=step)
    assert spec["blockers"] == blockers
    assert spec["pypi_wayback"] is None
    assert spec["repro_env"] == {} and spec["repro_working_directory"] is None
    assert isinstance(spec["repro_command"], str)


@pytest.mark.parametrize("version", [None, "3.x", "${{ inputs.python }}"])
def test_default_image_has_note(version):
    setup = f"      - uses: actions/setup-python@v5\n        with: {{python-version: '{version}'}}\n" if version else ""
    workflow = (
        "jobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n"
        + setup
        + "      - name: Test\n        run: pytest\n        env: {TOKEN: '${{ secrets.GITHUB_TOKEN }}'}"
    )
    spec = derive(workflow)
    assert spec["image"] == DEFAULT_IMAGE and spec["notes"] and not spec["blockers"]
    assert spec["repro_env"] == {"TOKEN": ""} and spec["repro_working_directory"] is None


@pytest.mark.parametrize(
    ("name", "image", "ports", "url"),
    [
        ("pypi_wayback", "ghcr.io/waleko/pypi-wayback", ["8629:8080"], "http://localhost:8629"),
        ("pypi_wayback", "ghcr.io/waleko/pypi-wayback:v2", ["9100:8080"], "http://localhost:9100"),
        ("mirror", "ghcr.io/waleko/pypi-wayback", ["8629:8080"], None),
        ("pypi_wayback", "ghcr.io/waleko/pypi-wayback-other", ["8629:8080"], None),
        ("pypi_wayback", "ghcr.io/waleko/pypi-wayback", ["8629:8081"], None),
        ("pypi_wayback", "ghcr.io/waleko/pypi-wayback", ["8629:8080", "8630:8080"], None),
        ("pypi_wayback", "ghcr.io/waleko/pypi-wayback", [8080], None),
    ],
)
def test_wayback_service(name, image, ports, url):
    workflow = (
        "jobs:\n  build:\n    runs-on: ubuntu-latest\n    services:\n"
        f"      {name}: {{image: '{image}', ports: {json.dumps(ports)}}}\n"
        "      postgres: {image: postgres}\n    steps: [{name: Test, run: pytest}]"
    )
    spec = derive(workflow)
    assert spec["pypi_wayback"] == url
    assert spec["blockers"] == (["service: postgres"] if url else [f"service: {name}", "service: postgres"])


def test_linux_runner_os_in_step_names_and_commands():
    spec = derive(
        """
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - name: Test ${{ runner.os }}
        run: echo ${{ runner.os }} ${{ runner.arch }} ${{ github.workspace }}
""",
        step="Test Linux",
    )
    assert spec["repro_command"] == "echo Linux X64 /workspace"
    assert not spec["blockers"]


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("!false && (1 == '1' || false)", True),
        ("2 >= 2 && 2 > 1 && 1 <= 2 && 1 < 2", True),
        ("'T' != 't'", False),
        ("false == null", True),
        ("'abc' >= 2", False),
        ("contains(matrix.list, 'ab') && startsWith('Abc', 'a') && endsWith('ABC', 'bc')", True),
        ("contains('abc', 'B') && !contains(matrix.list, 'missing')", True),
        ("matrix.list[0] == 'AB' && matrix.missing == '' && env['FLAGS'] == '-q'", True),
        ("always() && success() && !failure() && !cancelled()", True),
        ("false && needs.x", False),
        ("needs.x && false", False),
        ("needs.x || true", True),
        ("steps.x || false", None),
        ("!inputs.x", None),
        ("vars.flag == null", None),
        ("${{ github.event_name == 'push' }}", None),
        ("${{ -2.5e1 < 0xff }}", True),
        ("'unterminated", None),
        ("(true", None),
        ("true garbage", None),
        ("'it''s ok' == 'IT''S OK'", True),
    ],
)
def test_condition(expr, expected):
    assert evaluate_condition(expr, matrix={"list": ["ab"]}, env={"flags": "-q"}) is expected


def test_interpolation_only_substitutes_known_results():
    def render(expr):
        return render_value("${{ " + expr + " }}", {}, {}, runner_os="Linux", github={"workspace": "/workspace"})

    assert render("format('{{{0}}}/{1}', runner.arch, github.workspace)") == "{X64}//workspace"
    assert render("'a' || hashFiles('x')") == "a"
    assert render("false && fromJSON('[]')") == "false"
    assert render("true && 3 || 'fallback'") == "3"
    assert render("secrets['GITHUB_TOKEN']") == render("runner.debug") == ""
    assert render("runner.temp") == "/tmp" and render("runner.tool_cache") == "/opt/hostedtoolcache"
    for expr in (
        "secrets.OTHER",
        "toJSON(matrix)",
        "needs.x && false",
        "env.x || inputs.x",
        "hashFiles('x')",
        "fromJSON('[]')",
        "github.head_ref",
        "github.base_ref",
        "github.ref",
        "github.event.name",
        "github.actor",
        "steps.read.outputs.v",
        "format('{0.x}', 'x')",
    ):
        assert render(expr) == "${{ " + expr + " }}"
    assert evaluate_condition("success()", matrix={}, env={}, before_failure=False) is None
    assert evaluate_condition(False, matrix={}, env={}) is False


def locate(workflow, name="build", step="Test"):
    task = SimpleNamespace(
        repo="example/widgets",
        failed_sha="a" * 40,
        workflow_path="ci.yml",
        failed_jobs=[{"job_name": name, "steps": [step]}],
    )
    return locate_failure(task, workflow)


def test_static_strategy_and_github_context_are_available_to_steps():
    workflow = """
name: CI
jobs:
  build:
    strategy: {matrix: {ver: [a, b], labels: [[self-hosted, Linux]]}}
    runs-on: ${{ matrix.labels }}
    steps:
      - run: echo ${{ github.job }} ${{ matrix.ver }}
"""
    matrix = locate(
        workflow.replace("    strategy:", "    name: ${{ matrix.ver }}\n    strategy:"), "b", "Run echo build b"
    )["matrix"]
    text = "${{ github.workflow }} ${{ github.job }} ${{ github.sha }}"
    assert render_value(text, matrix, {}) == "CI build " + "a" * 40
    assert evaluate_condition("strategy.job-index == 1 && strategy.job-total == 2", matrix=matrix, env={})


def test_repository_context_requires_explicit_replay_identity():
    matrix = locate("jobs: {build: {runs-on: ubuntu-latest, steps: [{name: Test, run: pytest}]}}")["matrix"]
    text = "${{ github.repository }} ${{ github.repository_owner }}"
    replay = {"repository": "replay/widgets", "repository_owner": "replay"}
    assert render_value(text, matrix, {}) == text
    assert render_value(text, matrix, {}, github=replay) == "replay/widgets replay"
    for key, upstream in (("repository", "example/widgets"), ("repository_owner", "example")):
        condition = f"github.{key} == '{upstream}'"
        assert evaluate_condition(condition, matrix=matrix, env={}) is None
        assert evaluate_condition(condition, matrix=matrix, env={}, github=replay) is False


@pytest.mark.parametrize(
    ("display", "recorded", "expected"),
    [
        (
            "Linux ${{ matrix.os }} / ${{ matrix.py }}",
            "Linux ubuntu-latest / 3.11",
            {"os": "ubuntu-latest", "py": "3.11"},
        ),
        ("${{ matrix.a }}${{ matrix.b }}: ${{ matrix.os }}", "abc: ubuntu-latest", {"os": "ubuntu-latest"}),
        ("${{ matrix.a }}-${{ matrix.b }}: ${{ matrix.os }}", "x-y-z: ubuntu-latest", {"os": "ubuntu-latest"}),
        ("${{ matrix.config['flavor'] }}", "debug", {"config": {"flavor": "debug"}}),
        ("Build", "Build (ubuntu-latest, 3.11)", {"os": "ubuntu-latest", "py": "3.11"}),
    ],
)
def test_partial_matrix_only_recovers_unambiguous_spans(display, recorded, expected):
    workflow = """
jobs:
  build:
    name: DISPLAY
    strategy: {matrix: {os: [ubuntu-latest], py: "${{ needs.prepare.outputs.versions }}"}}
    runs-on: ubuntu-latest
    steps: [{name: Test, run: pytest}]
""".replace("DISPLAY", json.dumps(display))
    result = locate(workflow, recorded)
    assert result["blockers"] == [] and result["matrix"] == expected
    assert render_value("${{ matrix.unrecorded }}", result["matrix"], {}) == "${{ matrix.unrecorded }}"
    assert evaluate_condition("strategy.job-total > 0", matrix=result["matrix"], env={}) is None


def test_ambiguous_jobs_reusable_workflows_and_unknown_matrix_runner():
    workflow = """
jobs:
  build:
    name: ${{ needs.a.outputs.label }}
    runs-on: ${{ matrix.os }}
    strategy: {matrix: "${{ fromJSON(needs.a.outputs.matrix) }}"}
    steps: [{name: Test, run: pytest}]
"""
    assert locate(workflow)["blockers"] == ["runner unknown"]
    assert locate(workflow + "  other: {name: build, runs-on: ubuntu-latest}")["blockers"] == ["job not located"]
    assert locate("jobs: {build: {uses: './other.yml'}}", "build / lint")["blockers"] == ["reusable workflow job"]


def test_display_value_does_not_assume_text_or_boolean():
    workflow = """
jobs:
  build:
    name: flag ${{ matrix.flag }}
    strategy: {matrix: "${{ needs.prepare.outputs.matrix }}"}
    runs-on: ubuntu-latest
    steps: [{name: Test, run: pytest}]
"""
    matrix = locate(workflow, "flag false")["matrix"]
    assert render_value("${{ matrix.flag }}", matrix, {}) == "false"
    assert evaluate_condition("matrix.flag", matrix=matrix, env={}) is None


def test_unresolved_step_label_can_collide_with_a_known_one():
    result = locate("""
jobs:
  build:
    runs-on: ubuntu-latest
    steps: [{name: Test, run: one}, {name: "${{ needs.prepare.outputs.label }}", run: two}]
""")
    assert result["blockers"] == ["step not located"]


def test_step_name_uses_scoped_env_and_object_matrix_env():
    result = locate(
        """
name: CI
env: {ORIGIN: "${{ github.workflow }}"}
jobs:
  build:
    runs-on: ubuntu-latest
    env: {LABEL: "${{ env.ORIGIN }}"}
    strategy: {matrix: {include: [{settings: {SUITE: unit}}]}}
    steps: [{name: "${{ env.LABEL }} ${{ env.SUITE }}", env: "${{ matrix.settings }}", run: pytest}]
""",
        "build (unit)",
        "CI unit",
    )
    assert result["blockers"] == [] and result["job"]["steps"][0]["env"] == {"SUITE": "unit"}
    assert evaluate_condition("env.FLAG", matrix={}, env={"FLAG": False}) is True


def action_spec(use, inputs=None, *, failed=False, repo=None, before=()):
    steps = [*before, {"name": "Test" if failed else "Prepare", "uses": use, "with": inputs or {}}]
    if not failed:
        steps.append({"name": "Test", "run": "pytest"})
    return derive(json.dumps({"jobs": {"build": {"runs-on": "ubuntu-latest", "steps": steps}}}), repo=repo)


def composite(repo, path, steps, inputs=None, filename="action.yml"):
    directory = repo / path
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(
        json.dumps(dict(inputs=inputs or {}, runs=dict(using="composite", steps=steps))), encoding="utf-8"
    )


@pytest.mark.parametrize("failed", [True, False])
def test_nested_local_action_inputs_environment_and_failure(tmp_path, failed):
    composite(
        tmp_path,
        "outer",
        [{"uses": "./inner", "with": {"arg": "${{ inputs.target }}"}, "env": {"FLAG": "${{ inputs.flag }}"}}],
        {"target": {"default": "wrong"}, "flag": {"default": "default"}},
    )
    composite(
        tmp_path,
        "inner",
        [
            {"run": "prepare", "shell": "sh"},
            {
                "run": "check ${{ inputs.arg }} ${{ env.FLAG }}",
                "working-directory": "${{ inputs.arg }}",
                "shell": "bash",
            },
            {"uses": "actions/cache/save@v4", "with": {"key": "${{ hashFiles('x') }}"}},
        ],
        {"arg": {}},
        "action.yaml",
    )
    spec = action_spec("./outer", {"target": "src"}, failed=failed, repo=tmp_path)
    assert not spec["blockers"] and spec["setup"][0]["run"] == "prepare"
    command = "bash --noprofile --norc -eo pipefail -c 'check src default'"
    if failed:
        assert spec["repro_command"] == command and spec["repro_working_directory"] == "src"
        assert spec["repro_env"] == {"FLAG": "default"}
        assert any("Inferred" in n for n in spec["notes"])
    else:
        assert spec["setup"][1]["run"] == command and spec["setup"][1]["working_directory"] == "src"
        assert spec["repro_env"] == {} and spec["repro_command"] == "pytest"


def test_local_action_boundaries(tmp_path):
    repo = tmp_path / "repo"
    composite(repo, "loop", [{"uses": "./loop"}])
    assert "depth limit" in action_spec("./loop", repo=repo)["blockers"][0]
    composite(tmp_path, "outside", [{"run": "outside"}])
    assert "outside checkout" in action_spec("./../outside", repo=repo)["blockers"][0]
    (repo / "action.yml").write_text("runs: {using: node20}", encoding="utf-8")
    assert "not a composite" in action_spec("./", repo=repo)["blockers"][0]
    assert action_spec("./missing", repo=repo)["blockers"] == ["setup action: ./missing"]
    composite(repo, "shell", [{"run": "one", "shell": "pwsh", "if": "success()"}])
    assert action_spec("./shell", repo=repo)["blockers"] == ["unsupported shell: pwsh"]


@pytest.mark.parametrize(
    "action",
    ["actions/checkout", "actions/cache", "actions/cache/restore", "actions/cache/save", "actions/upload-artifact"],
)
def test_skipped_action_does_not_evaluate_its_inputs(action):
    assert not action_spec(action + "@v4", {"key": "${{ hashFiles('*.txt') }}"})["blockers"]


def test_uv_respects_order_directory_project_pin_and_version_override(tmp_path):
    sub = tmp_path / "pkg"
    sub.mkdir()
    (sub / "pyproject.toml").write_text('[tool.uv]\nrequired-version = ">=0.5.0"', encoding="utf-8")
    inputs = {
        "python-version": "3.10",
        "working-directory": "pkg",
        "activate-environment": False,
        "enable-cache": True,
        "cache-dependency-glob": "${{ hashFiles('*.lock') }}",
    }

    def derive_uv():
        return action_spec("astral-sh/setup-uv@v6", inputs, repo=tmp_path, before=[{"run": "early"}])

    spec = derive_uv()
    assert not spec["blockers"] and spec["image"] == "python:3.10"
    assert spec["setup"][0]["env"] == {} and spec["env"] == {} and spec["repro_env"] == {"UV_PYTHON": "3.10"}
    assert spec["setup"][1]["working_directory"] == "pkg"
    assert spec["setup"][1]["run"].endswith("'uv>=0.5.0'")
    (sub / "uv.toml").write_text('required-version = "==0.6.1"', encoding="utf-8")
    assert derive_uv()["setup"][1]["run"].endswith("uv==0.6.1")
    inputs["version"] = "0.5.2"
    assert derive_uv()["setup"][1]["run"].endswith("uv==0.5.2")
    assert action_spec("astral-sh/setup-uv@v6")["setup"][0]["run"].endswith("--upgrade uv")


@pytest.mark.parametrize(
    "inputs,key",
    [
        ({"activate-environment": True}, "activate-environment"),
        ({"working-directory": "../outside"}, "working-directory"),
        ({"checksum": "abc"}, "checksum"),
        ({"version-file": "uv.lock"}, "version-file"),
    ],
)
def test_unsupported_uv_input_names_the_blocker(inputs, key):
    assert key in action_spec("astral-sh/setup-uv@v6", inputs)["blockers"][0]


@pytest.mark.parametrize(
    "action,inputs,install,repro",
    [
        ("pre-commit/action@v3", {}, "pre-commit", "pre-commit run --show-diff-on-failure --color=always --all-files"),
        (
            "pre-commit/action@v3",
            {"extra_args": "ruff -c hooks.yml --all-files"},
            "pre-commit",
            "pre-commit run --show-diff-on-failure --color=always ruff -c hooks.yml --all-files",
        ),
        ("psf/black@24.4.0", {}, "black[colorama]==24.4.0", "black --check --diff ."),
        (
            "psf/black@stable",
            {"version": ">=24", "jupyter": True, "src": "'some dir'", "options": "--check"},
            "black[colorama,jupyter]>=24",
            "black --check 'some dir'",
        ),
        (
            "astral-sh/ruff-action@v3",
            {"version": "0.11.0", "args": "format --check", "src": "a b"},
            "ruff==0.11.0",
            "ruff format --check a b",
        ),
        (
            "codespell-project/actions-codespell@v2",
            {"config": "ci.ini", "ignore_words_file": "words", "check_hidden": True, "path": "src"},
            "/v2/requirements.txt",
            "targets=src; codespell --count --check-hidden --config ci.ini --ignore-words words $targets",
        ),
        (
            "crate-ci/typos@v1.30.0",
            {"config": "spell.toml", "isolated": True, "files": "src docs"},
            "typos-v1.30.0-",
            "targets='src docs'; typos $targets --isolated --config spell.toml",
        ),
    ],
)
def test_failed_checks_separate_online_installation_from_offline_run(action, inputs, install, repro):
    spec = action_spec(action, inputs, failed=True)
    assert not spec["blockers"] and spec["repro_command"] == repro
    assert install in spec["setup"][0]["run"]
    if action.startswith("pre-commit/"):
        assert spec["setup"][1]["run"] == "pre-commit install-hooks" + (" --config hooks.yml" if inputs else "")
    assert "custom" in action_spec(action, {"custom": "x"}, failed=True)["blockers"][0]


def test_ruff_default_uses_project_version(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[dependency-groups]\nlint = ["ruff==0.9.4"]', encoding="utf-8")
    spec = action_spec("astral-sh/ruff-action@v3", {"src": "src"}, failed=True, repo=tmp_path)
    assert not spec["blockers"] and spec["setup"][0]["run"].endswith("ruff==0.9.4")
    assert spec["repro_command"] == "ruff check src"


@pytest.mark.parametrize("shell", ["bash -el {0}", "bash --noprofile --norc {0}", "sh -e {0}"])
def test_shell_template_runs_the_script_with_requested_flags(shell):
    workflow = {
        "jobs": {
            "build": {
                "runs-on": "ubuntu-latest",
                "steps": [{"name": "Test", "run": "false\necho 'ok'", "shell": shell}],
            }
        }
    }
    spec = derive(json.dumps(workflow))
    assert not spec["blockers"] and spec["repro_command"].endswith(shell.replace("{0}", '"$script"'))


@pytest.mark.parametrize(
    "cond,expected",
    [
        ("false", []),
        ("true", ["unresolved expression: ${{ needs.build.outputs.env }}"]),
        ("needs.unknown", ["conditional step"]),
    ],
)
def test_step_env_mapping_is_checked_after_the_condition(cond, expected):
    step = {
        "if": cond,
        "env": "${{ needs.build.outputs.env }}",
        "uses": "./unavailable",
        "with": {"x": "${{ secrets['PRIVATE'] }}"},
    }
    spec = action_spec("actions/cache/save@v4", before=[step])
    assert spec["blockers"] == expected and not spec["setup"]
    assert spec["repro_command"] == "pytest"


def test_observed_failure_requires_its_environment_even_with_a_false_condition():
    step = {"name": "Test", "run": "pytest", "if": False, "env": "${{ needs.job.outputs.env }}"}
    result = derive(json.dumps({"jobs": {"build": {"runs-on": "ubuntu-latest", "steps": [step]}}}))
    assert result["blockers"] == ["unresolved expression: ${{ needs.job.outputs.env }}"]


def test_planner_keeps_matrix_context_and_private_secret_diagnostics():
    workflow = """
jobs:
  build:
    runs-on: ubuntu-latest
    strategy: {matrix: {kind: [lint, test]}}
    steps:
      - if: strategy.job-index == 1 && matrix.kind == 'test'
        run: echo ${{ github.job }}
      - if: github.repository_owner == 'example'
        run: ignored
      - name: Test
        if: secrets['OTHER']
        run: echo ${{ secrets['PRIVATE'] }} ${{ secrets['GITHUB_TOKEN'] }}
"""
    spec = adapter.env_spec(locate(workflow, "build (test)", "Test"), None)
    assert spec["blockers"] == ["conditional step", "secret: PRIVATE"]
    assert [s["run"] for s in spec["setup"]] == ["echo build"]
    assert spec["repro_command"] == "echo ${{ secrets['PRIVATE'] }} "


def test_composite_conditions_select_the_last_executable_leaf(tmp_path):
    value = "can't }} || true"
    composite(
        tmp_path,
        "nested",
        [
            {
                "if": "env.UV_PYTHON == '3.12' && inputs.enabled == 'true'",
                "run": "check ${{ inputs.empty || inputs['value'] }} ${{ github.action_path }}",
            },
            {"if": "inputs.enabled == 'false'", "env": "${{ needs.unknown }}", "uses": "./missing"},
        ],
        {"enabled": {}, "empty": {}, "value": {}},
    )
    composite(
        tmp_path,
        "outer",
        [
            {"uses": "astral-sh/setup-uv@v6", "with": {"python-version": "3.12", "version": "0.5.2"}},
            {"uses": "./nested", "with": {"enabled": "${{ inputs.flag }}", "value": "${{ inputs.text }}"}},
            {"if": "${{ !inputs.flag }}", "shell": "pwsh", "run": "skip"},
        ],
        {"flag": {"default": "true"}, "text": {}},
    )
    spec = action_spec("./outer", {"text": value}, failed=True, repo=tmp_path)
    assert not spec["blockers"] and len(spec["setup"]) == 1
    assert spec["repro_command"] == "check " + value + " /workspace/nested"
    assert spec["repro_env"] == {"UV_PYTHON": "3.12"}


def test_replay_push_context_guides_setup_and_preserves_composite_inputs(tmp_path):
    composite(
        tmp_path,
        "tool",
        [{"if": "inputs.x == 'bound' && github.event_name == 'push'", "run": "tool ${{ inputs.x }}"}],
        {"x": {}},
    )
    before = [
        {"if": "github.event_name == 'pull_request'", "run": "pr-only"},
        {
            "if": "github.event_name == 'push' && github.ref_type == 'branch'",
            "run": "push:${{ github.event.pull_request.head.sha }}:${{ github.event.inputs.x }}:"
            "${{ inputs.x }}:${{ github.head_ref }}:${{ github.base_ref }}",
        },
    ]
    spec = action_spec("./tool", {"x": "bound"}, before=before, repo=tmp_path)
    assert spec["blockers"] == [] and [s["run"] for s in spec["setup"]] == ["push:::::", "tool bound"]
    assert rewrite_trigger("on: pull_request\n") == f"on: {REPLAY_EVENT}\n"
    assert REPLAY_EVENT == "push"


def test_replay_push_does_not_invent_payload_or_branch_details():
    unknown = [
        "github.head_ref || github.ref_name",
        "github.ref",
        "github.repository",
        "github.repository_owner",
        "github.actor",
        "github.event.head_commit.id",
        "github.event.before",
        "github.event.after",
        "github.event.ref",
    ]
    expressions = ["${{ " + item + " }}" for item in unknown]
    command = "echo " + " ".join(expressions)
    spec = derive(
        json.dumps({"jobs": {"build": {"runs-on": "ubuntu-latest", "steps": [{"name": "Test", "run": command}]}}})
    )
    assert spec["repro_command"] == command
    assert spec["blockers"] == ["unresolved expression: " + expr for expr in expressions]


def test_archived_job_names_do_not_assume_replay_event():
    workflow = "jobs: {build: {name: 'Build ${{ github.event_name }}'}}"
    names = ["Build pull_request", "Build push"]
    assert job_name_candidates(names, workflow) == {name: [("build", "possible")] for name in names}
