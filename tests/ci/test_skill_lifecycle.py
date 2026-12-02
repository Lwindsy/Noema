import pytest

from agents.ci.skills.skill_lifecycle import update_lifecycle
from agents.ci.skills.skill_store import Skill, SkillStore

ORIGIN, OTHER = "org/a", "org/b"
EARLY, LATE = "2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"


@pytest.fixture
def store(tmp_path):
    store = SkillStore(tmp_path, layered=True)
    for name in ("a", "b"):
        store.add(
            Skill(
                name=name,
                description=name,
                signature="sig",
                variables=[],
                language="python",
                repo=ORIGIN,
                available_from=EARLY,
                provenance=[],
                forbidden=[],
                verify="pytest",
                body="step",
            )
        )
    return store


def test_fixed_promotes_declared_skill_and_records_repo_evidence(store):
    changes = update_lifecycle(store, ["a", "a", "b"], ["other", "a", "a"], "fixed", OTHER, LATE)
    assert changes == [dict(name="a", before="candidate", after="active")]
    skill = store.get("a")
    assert skill.stats == dict(retrieved=1, applied=1, succeeded=1)
    assert skill.status == "active" and skill.helped_repos == [ORIGIN, OTHER] and skill.global_from == LATE
    assert store.get("b").stats == dict(retrieved=1, applied=0, succeeded=0)


def test_missing_finish_and_infrastructure_error(store):
    for verdict in ("gave_up", "error", "budget_exceeded", "rejected"):
        changes = update_lifecycle(store, ["a", "b"], None, verdict, ORIGIN, LATE)
        if verdict != "rejected":
            assert changes == []
        else:
            assert changes == [dict(name=n, before="candidate", after="retired") for n in ("a", "b")]
    assert all(s.stats == dict(retrieved=4, applied=3, succeeded=0) for s in store.list_all())
    assert store.visible(ORIGIN, LATE) == []


def test_override_and_adjustable_thresholds(store):
    def judge(name, declared):
        assert declared is False
        return name == "b"

    for verdict, status in [("fixed", "candidate"), ("fixed", "active"), ("rejected", "retired")]:
        update_lifecycle(
            store, ["a", "b"], [], verdict, ORIGIN, LATE, usage_judgment=judge, promote_after=2, retire_after=1
        )
        assert store.get("b").status == status
    assert store.get("a").stats == dict(retrieved=3, applied=0, succeeded=0)
    assert store.get("b").stats == dict(retrieved=3, applied=3, succeeded=2)


@pytest.mark.parametrize("verdict", ["fixed", "rejected"])
def test_stale_observation_cannot_overwrite_another_writer(store, monkeypatch, verdict):
    stale = store.get("a")
    current = store.update("a", stats={"retrieved": 2})
    reads = iter([stale, current])
    with monkeypatch.context() as patch:
        patch.setattr(store, "get", lambda name: next(reads))
        with pytest.raises(ValueError, match="changed during maintenance"):
            update_lifecycle(store, ["a"], ["a"], verdict, OTHER, LATE)
    assert store.get("a") == current
