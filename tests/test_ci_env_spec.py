import json
from textwrap import indent
from types import SimpleNamespace

import pytest

from agents.ci.adapters import get_adapter
from agents.ci.job_identity import locate_failure
from agents.ci.repro.docker import DEFAULT_IMAGE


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


def action_spec(use, inputs=None, *, failed=False, repo=None, before=()):
    steps = [*before, {"name": "Test" if failed else "Prepare", "uses": use, "with": inputs or {}}]
    if not failed:
        steps.append({"name": "Test", "run": "pytest"})
    return derive(json.dumps({"jobs": {"build": {"runs-on": "ubuntu-latest", "steps": steps}}}), repo=repo)


def composite(repo, path, steps, inputs=None, filename="action.yml"):
    directory = repo / path
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(json.dumps(dict(inputs=inputs or {}, runs=dict(using="composite", steps=steps))),
                                       encoding="utf-8")


@pytest.mark.parametrize("failed", [True, False])
def test_nested_local_action_inputs_environment_and_failure(tmp_path, failed):
    composite(tmp_path, "outer", [{"uses": "./inner", "with": {"arg": "${{ inputs.target }}"},
                                   "env": {"FLAG": "${{ inputs.flag }}"}}],
              {"target": {"default": "wrong"}, "flag": {"default": "default"}})
    composite(tmp_path, "inner", [
        {"run": "prepare", "shell": "sh"},
        {"run": "check ${{ inputs.arg }} ${{ env.FLAG }}", "working-directory": "${{ inputs.arg }}", "shell": "bash"},
        {"uses": "actions/cache/save@v4", "with": {"key": "${{ hashFiles('x') }}"}},
    ], {"arg": {}}, "action.yaml")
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
    assert set(action_spec("./shell", repo=repo)["blockers"]) == {"unsupported shell: pwsh", "conditional step"}


@pytest.mark.parametrize("action", ["actions/checkout", "actions/cache", "actions/cache/restore",
                                    "actions/cache/save", "actions/upload-artifact"])
def test_skipped_action_does_not_evaluate_its_inputs(action):
    assert not action_spec(action + "@v4", {"key": "${{ hashFiles('*.txt') }}"})["blockers"]


def test_uv_respects_order_directory_project_pin_and_version_override(tmp_path):
    sub = tmp_path / "pkg"
    sub.mkdir()
    (sub / "pyproject.toml").write_text('[tool.uv]\nrequired-version = ">=0.5.0"', encoding="utf-8")
    inputs = {"python-version": "3.10", "working-directory": "pkg", "activate-environment": False,
              "enable-cache": True, "cache-dependency-glob": "${{ hashFiles('*.lock') }}"}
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


@pytest.mark.parametrize("inputs,key", [({"activate-environment": True}, "activate-environment"),
                                       ({"working-directory": "../outside"}, "working-directory"),
                                       ({"checksum": "abc"}, "checksum"), ({"version-file": "uv.lock"}, "version-file")])
def test_unsupported_uv_input_names_the_blocker(inputs, key):
    assert key in action_spec("astral-sh/setup-uv@v6", inputs)["blockers"][0]


@pytest.mark.parametrize("action,inputs,install,repro", [
    ("pre-commit/action@v3", {}, "pre-commit", "pre-commit run --show-diff-on-failure --color=always --all-files"),
    ("pre-commit/action@v3", {"extra_args": "ruff -c hooks.yml --all-files"}, "pre-commit",
     "pre-commit run --show-diff-on-failure --color=always ruff -c hooks.yml --all-files"),
    ("psf/black@24.4.0", {}, "black[colorama]==24.4.0", "black --check --diff ."),
    ("psf/black@stable", {"version": ">=24", "jupyter": True, "src": "'some dir'", "options": "--check"},
     "black[colorama,jupyter]>=24", "black --check 'some dir'"),
    ("astral-sh/ruff-action@v3", {"version": "0.11.0", "args": "format --check", "src": "a b"},
     "ruff==0.11.0", "ruff format --check a b"),
    ("codespell-project/actions-codespell@v2", {"config": "ci.ini", "ignore_words_file": "words", "check_hidden": True,
                                                "path": "src"}, "/v2/requirements.txt",
     "targets=src; codespell --count --check-hidden --config ci.ini --ignore-words words $targets"),
    ("crate-ci/typos@v1.30.0", {"config": "spell.toml", "isolated": True, "files": "src docs"},
     "typos-v1.30.0-", "targets='src docs'; typos $targets --isolated --config spell.toml"),
])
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
    workflow = {"jobs": {"build": {"runs-on": "ubuntu-latest", "steps": [
        {"name": "Test", "run": "false\necho 'ok'", "shell": shell}]}}}
    spec = derive(json.dumps(workflow))
    assert not spec["blockers"] and spec["repro_command"].endswith(shell.replace("{0}", '"$script"'))
