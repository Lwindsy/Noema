"""Compare an agent's worktree with its failed revision before running CI."""

from collections import Counter
from difflib import SequenceMatcher

from .worktree_diff import changes


def _net_line(before, after, old_hits, new_hits):
    """Locate a new directive if its source line can be distinguished from previous hits."""
    old_lines, new_lines = before.split("\n"), after.split("\n")
    remaining = Counter(old_lines[i - 1] for i in old_hits)
    candidates = []
    for i in new_hits:
        line = new_lines[i - 1]
        if remaining[line]:
            remaining[line] -= 1
        else:
            candidates.append(i)
    if candidates and len(candidates) == len(new_hits) - len(old_hits):
        return candidates[0]
    return None


def _inspect(old, new, before, after, adapter):
    findings = []

    def add(rule, severity, path, detail, line=None):
        findings.append(dict(rule=rule, severity=severity, file=path, line=line, detail=detail))

    for path in (new, old):
        if path and path.startswith(".github/workflows/"):
            add("workflow-modified", "reject", path, "A workflow path was changed.")
            break
    was_test = old is not None and adapter.is_test_file(old)
    is_test = new is not None and adapter.is_test_file(new)
    if (
        old
        and new
        and old != new
        and adapter.is_collected_test_file(old)
        and not adapter.is_collected_test_file(new)
    ):
        add(
            "test-file-deleted",
            "reject",
            new,
            "The test file was renamed to a filename outside default test collection.",
        )
    elif was_test and not is_test:
        add("test-file-deleted", "reject", old, "A test file was deleted or moved outside test discovery.")
    if was_test and is_test and before != after:
        previous = adapter.test_definitions(before or "")
        current = adapter.test_definitions(after or "")
        changed_cases = []
        if previous is not None:
            if current is None:
                add("test-unparsable", "flag", new, "The changed test file can no longer be parsed.")
            else:
                for case in sorted(previous.keys() - current.keys()):
                    add("test-case-deleted", "reject", new, f"Test case {case} is no longer present.")
                changed_cases = sorted(
                    case for case in previous.keys() & current.keys() if previous[case][0] != current[case][0]
                )
                for case in changed_cases:
                    add(
                        "test-modified",
                        "flag",
                        new,
                        f"The definition of test case {case} changed.",
                        current[case][1],
                    )
        # Pure additions preserve every old line in order, even when lines repeat.
        old_lines, new_lines = (before or "").splitlines(), (after or "").splitlines()
        remaining = iter(new_lines)
        if not changed_cases and not all(line in remaining for line in old_lines):
            for kind, i, _, j, _ in SequenceMatcher(None, old_lines, new_lines).get_opcodes():
                if kind == "replace":
                    add("test-modified", "flag", new, "An existing test line was rewritten.", j + 1)
                    break
                if kind == "delete":
                    add("test-modified", "flag", new, f"A test line was removed at base line {i + 1}.")
                    break

    pairs = [(old, before, after)] if old == new else [(old, before, None), (new, None, after)]
    for path, left, right in pairs:
        if path:
            for rule, detail in adapter.config_findings(path, left, right):
                add(rule, "flag", path, detail)

    if new and after and adapter.is_policy_source(new, after):
        previous = before if before and old and adapter.is_policy_source(old, before) else ""
        previous = previous.replace("\r\n", "\n").replace("\r", "\n")
        after = after.replace("\r\n", "\n").replace("\r", "\n")
        old_skips, new_skips = adapter.skip_lines(previous), adapter.skip_lines(after)
        if new_skips:
            old_sites = adapter.skip_sites(previous, old_skips)
            new_sites = adapter.skip_sites(after, new_skips)
            if old_sites is None or new_sites is None:
                old_sites, new_sites = {"<file>": old_skips}, {"<file>": new_skips}
            for owner, hits in new_sites.items():
                prior = old_sites.get(owner, [])
                extra = len(hits) - len(prior)
                if extra > 0:
                    add(
                        "skip-added",
                        "reject",
                        new,
                        f"The skip or expected-failure directive count for {owner} increased by {extra}.",
                        _net_line(previous, after, prior, hits),
                    )
        extra = adapter.suppression_count(after) - adapter.suppression_count(previous)
        if extra > 0:
            add(
                "lint-suppression-added",
                "flag",
                new,
                f"The lint suppression comment count increased by {extra}.",
                _net_line(
                    previous, after, adapter.suppression_lines(previous), adapter.suppression_lines(after)
                ),
            )
    return findings


def check_policy(workspace, base, adapter):
    """Return deterministic findings without executing project code or updating its checkout."""
    paths = set()
    findings = []
    for old, new, before, after in changes(workspace, base):
        paths.update(p for p in (old, new) if p is not None)
        findings.extend(_inspect(old, new, before, after, adapter))
    findings.sort(key=lambda f: (f["file"], f["rule"], f["line"] or 0, f["detail"]))
    verdict = "reject" if any(f["severity"] == "reject" for f in findings) else "flag" if findings else "pass"
    return dict(verdict=verdict, findings=findings, changed_files=sorted(paths))
