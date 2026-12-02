import pytest

from agents.ci.diagnosis.logclean import clean_log


@pytest.mark.parametrize("bom", ["\ufeff", "ï»¿"])
def test_bom_timestamps_and_ansi(bom):
    raw = bom + "2025-02-03T01:02:03.1234567Z \x1b[31m  value\x1b[0m\r\n"
    raw += "2025-02-03T01:02:04Z \x1b]8;;https://example.invalid\x07link\x1b]8;;\x07\n"
    assert clean_log(raw) == "  value\nlink\n"


def test_markers_preserve_commands_and_severity():
    raw = "##[group]Run pytest -q\n##[command]python --version\n##[endgroup]\n##[error]0%|bad|\n##[warning]warn"
    assert clean_log(raw) == "Run pytest -q\npython --version\nerror: 0%|bad|\nwarning: warn"
    assert clean_log("##[end-action outcome=failure]") == "end-action: outcome=failure"


def test_progress_and_overwrites():
    raw = "start\n  50%|#####     | 3/6\n  ━━━━━╺━━ 8.0/10.0 MB\n1%\r22%\rdone\r\nend"
    assert clean_log(raw) == "start\ndone\nend"
    assert clean_log("Downloading demo.whl 30%\n   8 MB left in cache") == "   8 MB left in cache"
    assert clean_log("finished\n  20%|##  |") == "finished\n"


def test_cleaning_preserves_other_lines_and_is_stable():
    raw = "\n  assert percent == '80%'\n\nnot a 2025-02-03T01:02:03Z prefix  \n"
    assert clean_log(raw) == raw == clean_log(clean_log(raw))


def test_intermediate_escape_bytes_and_bom_on_later_lines():
    raw = "first\nï»¿2025-03-04T07:08:09Z \x1b(Bplain\x1b)0\n\ufeff2025-03-04T07:08:10Z end"
    assert clean_log(raw) == "first\nplain\nend"
