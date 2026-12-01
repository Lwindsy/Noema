import json
from textwrap import indent
from types import SimpleNamespace

import pytest

from agents.ci.adapters import get_adapter
from agents.ci.job_identity import locate_failure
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
    ("strategy: {matrix: {n: [1, 2]}}\nname: build", "Test", ["job not located"]),
    ("steps: [{name: Other, run: pytest}]", "Test", ["step not located"]),
    ("steps: [{name: Test, run: one}, {name: Test, run: two}]", "Test", ["step not located"]),
    ("runs-on: macos-latest", "Test", ["Linux runner not identified"]),
    ("runs-on: '${{ runner.os }}'", "Test", ["Linux runner not identified"]),
    ("container: python:3.11", "Test", ["job container"]),
    ("services: {pypi_wayback: {}, postgres: {}}", "Test", ["service: pypi_wayback", "service: postgres"]),
    ("env: {TOKEN: '${{ secrets.PRIVATE }}'}", "Test", ["secret: PRIVATE"]),
    ("steps: [{uses: tool/check@v1}]", "Run tool/check@v1", ["failed action: tool/check@v1"]),
    ("steps: [{uses: ./setup}, {name: Test, run: pytest}]", "Test", ["setup action: ./setup"]),
    ("steps: [{run: 'echo ${{ env.MISSING }}'}, {name: Test, run: pytest}]", "Test",
     ["unresolved expression: ${{ env.MISSING }}"]),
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
    assert spec["repro_command"] == "echo Linux ${{ runner.arch }} ${{ github.workspace }}"
    assert spec["blockers"] == ["unresolved expression: ${{ runner.arch }}",
                                "unresolved expression: ${{ github.workspace }}"]
