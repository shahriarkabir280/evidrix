"""The PDF report's content, read back from the file with a PDF reader."""

import io
from datetime import UTC, datetime

import pytest
from pypdf import PdfReader

from app.reports.pdf import ReportSource, ReportTurn, location_label, plain_passage, render_report

NOW = datetime(2026, 10, 21, 9, 30, tzinfo=UTC)
SOURCE = ReportSource(1, "Cookie Parameters", "Declare cookies · p. 3", "Use Cookie like Query.")


def turn(**changes) -> ReportTurn:
    fields = {
        "question": "How do I declare a cookie?",
        "asked_at": NOW,
        "answer": "Use `Cookie` [1].",
        "llm_model": "qwen3",
        "sources": [SOURCE],
    }
    return ReportTurn(**{**fields, **changes})


def read(*turns: ReportTurn, **options) -> PdfReader:
    return PdfReader(io.BytesIO(render_report(turns, generated_at=NOW, **options)))


def text_of(reader: PdfReader) -> str:
    return " ".join(" ".join(page.extract_text() for page in reader.pages).split())


def test_report_shows_question_answer_and_cited_passage():
    text = text_of(read(turn()))

    assert "1. How do I declare a cookie?" in text
    assert "Use Cookie [1]." in text
    assert "[1] Cookie Parameters" in text
    assert "Declare cookies · p. 3" in text
    assert "Use Cookie like Query." in text
    assert "qwen3" in text and "2026-10-21 09:30 UTC" in text


def test_code_blocks_keep_their_text_without_the_fence():
    text = text_of(
        read(turn(answer="Like this:\n```python\nif a < b:\n    print(x[1])\n```\nDone."))
    )

    assert "print(x[1])" in text and "Done." in text
    assert "```" not in text and "python" not in text


def test_an_abstention_says_so_instead_of_showing_an_answer():
    text = text_of(read(turn(abstained=True, abstain_reason="model", answer="", sources=[])))

    assert "I couldn't find this in your documents" in text
    assert "Sources" not in text


def test_a_failed_question_is_reported_with_its_code():
    text = text_of(read(turn(answer=None, error_code="llm_unavailable", sources=[])))

    assert "This question failed (llm_unavailable)." in text


def test_omitted_questions_are_disclosed():
    assert "The 7 oldest questions" in text_of(read(turn(), omitted=7))
    assert "oldest questions" not in text_of(read(turn()))


def test_symbols_are_kept_and_undrawable_characters_are_disclosed():
    kept = text_of(read(turn(answer="α → β ≤ 2 [1].")))
    replaced = text_of(read(turn(question="কুকি কী?")))

    assert "α → β ≤ 2" in kept and "were replaced" not in kept
    assert "were replaced" in replaced


def test_markup_and_links_in_document_text_stay_text():
    hostile = '<a href="http://evil.example">log in</a> [x](http://evil.example) **b**'
    reader = read(turn(answer=hostile, sources=[ReportSource(1, hostile, "", hostile)]))

    assert text_of(reader).count('<a href="http://evil.example">') == 3
    assert all("/Annots" not in page for page in reader.pages)


def test_long_conversations_and_unbroken_text_span_pages():
    long = turn(answer="x" * 6000 + "\n```\n" + "y" * 6000 + "\n```")

    reader = read(*[long] * 5)

    assert len(reader.pages) > 5
    assert text_of(reader).count("x") >= 30_000
    assert f"page 1 of {len(reader.pages)}" in text_of(reader)


def test_passages_lose_markdown_marks_but_code_is_untouched():
    passage = "## Use `Cookie`\n\nLike this:\n\n```python\n# a comment\nx = `1`\n```\n"

    assert plain_passage(passage) == "Use Cookie\nLike this:\n# a comment\nx = `1`"


def test_an_empty_report_is_refused():
    with pytest.raises(ValueError):
        render_report([], generated_at=NOW)


@pytest.mark.parametrize(
    ("location", "label"),
    [
        (("A > B", 3, 3), "A > B · p. 3"),
        (("A", 3, 4), "A · pp. 3–4"),
        ((None, 3, None), "p. 3"),
        ((None, None, None), ""),
    ],
)
def test_location_label(location, label):
    assert location_label(*location) == label
