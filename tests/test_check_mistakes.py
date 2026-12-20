"""tests for the mistake-check runner."""

from __future__ import annotations

from scripts import check_mistakes


def test_commit_message_conventions_are_not_checked() -> None:
    check_ids = {rule_id for rule_id, _why, _check in check_mistakes._CHECKS}

    assert "M016" not in check_ids
    assert "M017" not in check_ids


def test_other_check_failures_still_fail(monkeypatch, capsys) -> None:
    monkeypatch.setattr(check_mistakes, "_LINE_RULES", [])
    monkeypatch.setattr(
        check_mistakes,
        "_CHECKS",
        [("M001", "private files must never be committed", lambda: ["bad file"])],
    )

    result = check_mistakes.main()

    assert result == 1
    assert "FAIL M001" in capsys.readouterr().out
