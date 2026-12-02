import json
from dataclasses import replace
from pathlib import Path

import pytest

from agents.ci.skills.skill_store import Skill, SkillStore
from agents.frontmatter import parse_frontmatter

ORIGIN = "example/source"
OTHER = "org/second"
THIRD = "org/third"
LEARNED = "2025-06-01T14:00:00.500000+02:00"
LATER = "2025-06-01T12:00:00.500001Z"
PROMOTED = "2025-06-02T08:00:00-04:00"
AFTER = "2025-06-02T12:00:00.000001Z"


@pytest.fixture
def skill():
    return Skill(
        name="markupsafe-soft-unicode",
        description='  Import failed: "soft_unicode"\nDetails  ',
        signature="pytest::ImportError::cannot import name <NAME>",
        variables=["soft_unicode", "x:y"],
        language="python",
        repo=ORIGIN,
        available_from=LEARNED,
        provenance=[{"task_id": "fix-α", "ci_passes": 2}],
        forbidden=["deleting the failing import test"],
        verify="pytest tests/test_x.py",
        body="\n  1. First step\r\n---\n2. Verify.  \n\n",
    )


def test_round_trip_restart_update_and_arm_isolation(tmp_path, skill):
    root = tmp_path / "layered"
    store = SkillStore(root, True)
    store.add(skill)
    raw = (root / f"{skill.name}.md").read_bytes().decode("utf-8")
    meta = parse_frontmatter(raw).meta
    assert json.loads(meta["stats"]) == {"retrieved": 0, "applied": 0, "succeeded": 0}
    assert json.loads(meta["helped_repos"]) == [ORIGIN] and raw.endswith(skill.body)
    store = SkillStore(root, True)
    assert store.get(skill.name) == skill
    with pytest.raises(FileExistsError):
        store.add(replace(skill, body="replacement"))
    updated = store.update(skill.name, status="active", stats={"retrieved": 2})
    assert updated == replace(skill, status="active", stats=skill.stats | {"retrieved": 2})
    assert store.list_all() == store.visible(ORIGIN, LATER) == [updated]
    other = SkillStore(tmp_path / "repo", False)
    assert other.list_all() == []
    other.add(replace(skill, body="independent"))
    assert other.get(skill.name).body == "independent" and store.get(skill.name) == updated


def test_plain_frontmatter_scalars_and_crlf_body(tmp_path, skill):
    store = SkillStore(tmp_path, True)
    store.add(skill)
    path = tmp_path / (skill.name + ".md")
    header, _, _ = path.read_bytes().partition(b"\n---\n\n")
    header = header.replace(b'scope: "repo"', b"scope: repo").replace(b"global_from: null", b"global_from:")
    body = "\r\nAn indented example:\r\n    check()\r\n"
    path.write_bytes(header.replace(b"\n", b"\r\n") + b"\r\n---\r\n\r\n" + body.encode())
    assert store.get(skill.name) == replace(skill, body=body)


def test_visibility_requires_strict_time_and_repository(tmp_path, skill):
    store = SkillStore(tmp_path, True)
    store.add(skill)
    assert store.visible(ORIGIN, "2025-06-01T12:00:00.499999Z") == []
    assert store.visible(ORIGIN, "2025-06-01T12:00:00.500000Z") == []
    assert store.visible(ORIGIN, LATER) == [skill] and store.visible(OTHER, LATER) == []
    with pytest.raises(ValueError, match="time zone"):
        store.visible(ORIGIN, "2025-06-02T00:00:00")


def test_repository_visibility_ignores_case(tmp_path, skill):
    store = SkillStore(tmp_path, False)
    store.add(skill)
    assert store.visible(ORIGIN.upper(), LATER) == [skill]


def test_update_revises_content_and_provenance_only(tmp_path, skill):
    store = SkillStore(tmp_path, True)
    store.add(skill)
    edits = dict(
        body="new steps",
        description="new description",
        forbidden=["skip"],
        verify="check",
        provenance=[*skill.provenance, {"task_id": "another", "ci_passes": 2}],
    )
    assert store.update(skill.name, **edits) == replace(skill, **edits)
    for key in ("name", "repo", "signature", "language", "available_from", "scope", "global_from"):
        with pytest.raises(TypeError):
            store.update(skill.name, **{key: "changed"})
    assert store.get(skill.name) == replace(skill, **edits)
    with pytest.raises(ValueError, match="changed during maintenance"):
        store.record_helped(skill.name, OTHER, PROMOTED, expected=skill, body="stale draft")
    assert store.get(skill.name) == replace(skill, **edits)


@pytest.mark.parametrize("layered", [True, False])
def test_independent_help_promotion_time_and_retirement(tmp_path, skill, layered):
    store = SkillStore(tmp_path, layered)
    store.add(skill)
    assert store.record_helped(skill.name, ORIGIN.upper(), LATER) == skill
    assert not store.visible(THIRD, AFTER)
    updated = store.record_helped(skill.name, OTHER, PROMOTED)
    assert updated.helped_repos == [ORIGIN, OTHER]
    assert updated.scope == ("global" if layered else "repo")
    assert updated.global_from == (PROMOTED if layered else None)
    assert store.record_helped(skill.name, OTHER, AFTER) == updated
    assert store.visible(THIRD, LATER) == store.visible(THIRD, "2025-06-02T12:00:00Z") == []
    assert store.visible(THIRD, AFTER) == ([updated] if layered else [])
    assert store.visible(ORIGIN, LATER) == [updated]
    store.update(skill.name, status="retired")
    assert not store.visible(THIRD, AFTER) and not store.visible(ORIGIN, AFTER)


@pytest.mark.parametrize("name", ["", "..", "../outside", "/absolute", "a/b", r"a\b", "C:outside", "NUL"])
def test_invalid_names_cannot_address_files(tmp_path, skill, name):
    store = SkillStore(tmp_path / "arm", True)
    with pytest.raises(ValueError):
        store.add(replace(skill, name=name))
    with pytest.raises(ValueError):
        store.get(name)
    assert not (tmp_path / "outside.md").exists()


def test_link_cannot_read_or_overwrite_another_arm(tmp_path, skill):
    other = SkillStore(tmp_path / "other", False)
    other.add(skill)
    store = SkillStore(tmp_path / "here", True)
    name = skill.name + ".md"
    try:
        (store.root / name).symlink_to(other.root / name)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ValueError):
        store.get(skill.name)
    with pytest.raises(ValueError):
        store.update(skill.name, status="retired")
    assert other.get(skill.name) == skill


def test_interrupted_replace_preserves_previous_record(tmp_path, skill, monkeypatch):
    store = SkillStore(tmp_path, True)
    store.add(skill)
    with monkeypatch.context() as m:

        def interrupt(source, dest):
            assert source.parent == dest.parent == tmp_path
            raise OSError("interrupted publication")

        m.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            store.record_helped(skill.name, OTHER, PROMOTED)
    assert store.list_all() == [skill] and not list(tmp_path.glob("*.tmp"))
    assert store.record_helped(skill.name, OTHER, PROMOTED).global_from == PROMOTED
