import json
from textwrap import indent
from types import SimpleNamespace

import pytest

from agents.ci.adapters import get_adapter
from agents.ci.job_identity import evaluate_condition, locate_failure, render_value
from agents.ci.repro.docker import DEFAULT_IMAGE


pytest.importorskip("yaml")
adapter = get_adapter("python")


def derive(workflow, job="build", step="Test", failed_jobs=()):
    task = SimpleNamespace(job_name=job, step_name=step, failed_jobs=failed_jobs)
    return adapter.env_spec(locate_failure(task, workflow), None)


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
        "image": "python:3.12.1", "env": {"PACKAGE": "project", "KEEP": "keep", "ALSO": "keep"},
        "setup": [
            {"name": "Install", "run": "pip install extras", "working_directory": "subdir", "env": {"PACKAGE": "extras"}},
            {"name": "Run pip check", "run": "pip check", "working_directory": None, "env": {}},
        ],
        "repro_command": "pytest -q", "repro_env": {"FLAGS": "-q"}, "repro_working_directory": "tests",
        "pypi_wayback": None, "blockers": [], "notes": [],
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

    spec = derive(workflow, failed_jobs=[failure("windows-latest, 3.10", "Run pytest -q"),
                                        failure("ubuntu-latest, 3.11", "unknown"),
                                        failure("ubuntu-latest, 3.10", "Run pytest -q")])
    assert (spec["image"], spec["repro_command"], spec["blockers"]) == ("python:3.10", "pytest -q\necho 3.10\n", [])
    assert spec["repro_env"] == {} and spec["repro_working_directory"] is None


@pytest.mark.parametrize(("definition", "step", "blockers"), [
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
    ("steps: [{run: 'echo ${{ env.MISSING }}'}, {name: Test, run: pytest}]", "Test",
     []),
    ("steps: [{name: Test, run: pytest, if: success()}]", "Test", ["conditional step"]),
])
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
    workflow = ("jobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n" + setup
                + "      - name: Test\n        run: pytest\n        env: {TOKEN: '${{ secrets.GITHUB_TOKEN }}'}")
    spec = derive(workflow)
    assert spec["image"] == DEFAULT_IMAGE and spec["notes"] and not spec["blockers"]
    assert spec["repro_env"] == {"TOKEN": ""} and spec["repro_working_directory"] is None


@pytest.mark.parametrize(("name", "image", "ports", "url"), [
    ("pypi_wayback", "ghcr.io/waleko/pypi-wayback", ["8629:8080"], "http://localhost:8629"),
    ("pypi_wayback", "ghcr.io/waleko/pypi-wayback:v2", ["9100:8080"], "http://localhost:9100"),
    ("mirror", "ghcr.io/waleko/pypi-wayback", ["8629:8080"], None),
    ("pypi_wayback", "ghcr.io/waleko/pypi-wayback-other", ["8629:8080"], None),
    ("pypi_wayback", "ghcr.io/waleko/pypi-wayback", ["8629:8081"], None),
    ("pypi_wayback", "ghcr.io/waleko/pypi-wayback", ["8629:8080", "8630:8080"], None),
    ("pypi_wayback", "ghcr.io/waleko/pypi-wayback", [8080], None),
])
def test_wayback_service(name, image, ports, url):
    workflow = ("jobs:\n  build:\n    runs-on: ubuntu-latest\n    services:\n"
                f"      {name}: {{image: '{image}', ports: {json.dumps(ports)}}}\n"
                "      postgres: {image: postgres}\n    steps: [{name: Test, run: pytest}]")
    spec = derive(workflow)
    assert spec["pypi_wayback"] == url
    assert spec["blockers"] == (["service: postgres"] if url else [f"service: {name}", "service: postgres"])


def test_linux_runner_os_in_step_names_and_commands():
    spec = derive("""
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - name: Test ${{ runner.os }}
        run: echo ${{ runner.os }} ${{ runner.arch }} ${{ github.workspace }}
""", step="Test Linux")
    assert spec["repro_command"] == "echo Linux X64 ${{ github.workspace }}"
    assert spec["blockers"] == ["unresolved expression: ${{ github.workspace }}"]


@pytest.mark.parametrize(("expr", "expected"), [
    ("!false && (1 == '1' || false)", True), ("2 >= 2 && 2 > 1 && 1 <= 2 && 1 < 2", True),
    ("'T' != 't'", False), ("false == null", True), ("'abc' >= 2", False),
    ("contains(matrix.list, 'ab') && startsWith('Abc', 'a') && endsWith('ABC', 'bc')", True),
    ("contains('abc', 'B') && !contains(matrix.list, 'missing')", True),
    ("matrix.list[0] == 'AB' && matrix.missing == '' && env['FLAGS'] == '-q'", True),
    ("always() && success() && !failure() && !cancelled()", True),
    ("false && needs.x", False), ("needs.x && false", False), ("needs.x || true", True),
    ("steps.x || false", None), ("!inputs.x", None), ("vars.flag == null", None),
    ("${{ github.event_name == 'push' }}", None), ("${{ -2.5e1 < 0xff }}", True),
    ("'unterminated", None), ("(true", None), ("true garbage", None), ("'it''s ok' == 'IT''S OK'", True),
])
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
    for expr in ("secrets.OTHER", "toJSON(matrix)", "needs.x && false", "env.x || inputs.x",
                 "hashFiles('x')", "fromJSON('[]')", "github.head_ref", "github.base_ref", "github.ref",
                 "github.event.name", "github.actor", "steps.read.outputs.v", "format('{0.x}', 'x')"):
        assert render(expr) == "${{ " + expr + " }}"
    assert evaluate_condition("success()", matrix={}, env={}, before_failure=False) is None
    assert evaluate_condition(False, matrix={}, env={}) is False


def locate(workflow, name="build", step="Test"):
    task = SimpleNamespace(repo="example/widgets", failed_sha="a" * 40, workflow_path="ci.yml",
                           failed_jobs=[{"job_name": name, "steps": [step]}])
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
    matrix = locate(workflow.replace("    strategy:", "    name: ${{ matrix.ver }}\n    strategy:"),
                    "b", "Run echo build b")["matrix"]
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


@pytest.mark.parametrize(("display", "recorded", "expected"), [
    ("Linux ${{ matrix.os }} / ${{ matrix.py }}", "Linux ubuntu-latest / 3.11", {"os": "ubuntu-latest", "py": "3.11"}),
    ("${{ matrix.a }}${{ matrix.b }}: ${{ matrix.os }}", "abc: ubuntu-latest", {"os": "ubuntu-latest"}),
    ("${{ matrix.a }}-${{ matrix.b }}: ${{ matrix.os }}", "x-y-z: ubuntu-latest", {"os": "ubuntu-latest"}),
    ("${{ matrix.config['flavor'] }}", "debug", {"config": {"flavor": "debug"}}),
    ("Build", "Build (ubuntu-latest, 3.11)", {"os": "ubuntu-latest", "py": "3.11"}),
])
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
    result = locate("""
name: CI
env: {ORIGIN: "${{ github.workflow }}"}
jobs:
  build:
    runs-on: ubuntu-latest
    env: {LABEL: "${{ env.ORIGIN }}"}
    strategy: {matrix: {include: [{settings: {SUITE: unit}}]}}
    steps: [{name: "${{ env.LABEL }} ${{ env.SUITE }}", env: "${{ matrix.settings }}", run: pytest}]
""", "build (unit)", "CI unit")
    assert result["blockers"] == [] and result["job"]["steps"][0]["env"] == {"SUITE": "unit"}
    assert evaluate_condition("env.FLAG", matrix={}, env={"FLAG": False}) is True
