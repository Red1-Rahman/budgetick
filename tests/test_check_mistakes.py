"""tests for the mistake-check runner's warning behavior."""

from __future__ import annotations

import pytest
from scripts import check_mistakes


@pytest.mark.parametrize(
    "subject",
    [
        "not a conventional subject",
        "docs(docs): " + "long " * 20,
        "docs(docs): trailing period.",
    ],
)
def test_m016_findings_are_warnings(monkeypatch, capsys, subject: str) -> None:
    monkeypatch.setattr(check_mistakes, "_LINE_RULES", [])
    monkeypatch.setattr(check_mistakes, "_commit_subjects", lambda: [subject])
    monkeypatch.setattr(
        check_mistakes,
        "_CHECKS",
        [
            (
                "M016",
                "commit messages follow type(scope): subject",
                check_mistakes._check_commit_messages,
            )
        ],
    )

    result = check_mistakes.main()

    assert result == 0
    assert "WARN M016" in capsys.readouterr().out


def test_other_check_failures_still_fail(monkeypatch, capsys) -> None:
    monkeypatch.setattr(check_mistakes, "_LINE_RULES", [])
    monkeypatch.setattr(
        check_mistakes,
        "_CHECKS",
        [("M017", "commit scopes must match docs/conventions.md", lambda: ["bad scope"])],
    )

    result = check_mistakes.main()

    assert result == 1
    assert "FAIL M017" in capsys.readouterr().out
