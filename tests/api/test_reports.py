"""GET /conversations/{id}/report.pdf: a stored conversation as a PDF."""

import io
import json
import uuid

import pytest
from pypdf import PdfReader

from app.api.deps import get_llm
from app.api.routes import reports
from app.db.repositories import users as users_repo
from tests.fakes import FakeLLM

pytestmark = pytest.mark.integration

COOKIES = b"# Cookies\n\nDeclare cookie parameters with Cookie, the same way as Query parameters.\n"
HEADERS = (
    b"# Headers\n\nDeclare header parameters with Header, the same way as Cookie parameters.\n"
)


def use_llm(client, *replies) -> None:
    llm = FakeLLM([json.dumps(reply) for reply in replies])
    client.app.dependency_overrides[get_llm] = lambda: llm


def answer(text: str) -> dict:
    return {"answer": text, "citations": [1], "abstain": False}


def text_of(response) -> str:
    reader = PdfReader(io.BytesIO(response.content))
    return " ".join(" ".join(page.extract_text() for page in reader.pages).split())


@pytest.fixture
def conversation_id(client, ingest) -> str:
    """Two turns: a question and its rewritten follow-up."""
    ingest("cookies.md", COOKIES)
    ingest("headers.md", HEADERS)
    use_llm(client, answer("Use Cookie [1]."))
    first = client.post("/chat", json={"question": "How do I declare cookie parameters?"}).json()
    use_llm(client, {"query": "How do I declare header parameters?"}, answer("Use Header [1]."))
    client.post(
        "/chat",
        json={"question": "And for headers?", "conversation_id": first["conversation_id"]},
    )
    return first["conversation_id"]


def test_report_has_every_turn_in_order_with_its_evidence(client, conversation_id):
    response = client.get(f"/conversations/{conversation_id}/report.pdf")

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "application/pdf"
    assert response.headers["Content-Disposition"].startswith('attachment; filename="evidrix-')
    text = text_of(response)
    first = text.index("1. How do I declare cookie parameters?")
    assert first < text.index("2. And for headers?")
    assert "Searched for: How do I declare header parameters?" in text
    assert "Use Cookie [1]." in text and "Use Header [1]." in text
    assert "[1] Cookies" in text and "[1] Headers" in text
    assert "the same way as Query parameters" in text  # the cited passage itself


def test_a_long_conversation_keeps_the_newest_turns_and_says_so(
    client, conversation_id, monkeypatch
):
    monkeypatch.setattr(reports, "MAX_REPORT_TURNS", 1)

    text = text_of(client.get(f"/conversations/{conversation_id}/report.pdf"))

    assert "And for headers?" in text
    assert "How do I declare cookie parameters?" not in text
    assert "not included" in text


def test_another_users_conversation_looks_like_a_missing_one(
    client, conversation_id, db_session, other_user
):
    stranger = {"Authorization": f"Bearer {users_repo.create_api_key(db_session, other_user.id)}"}

    foreign = client.get(f"/conversations/{conversation_id}/report.pdf", headers=stranger)
    absent = client.get(f"/conversations/{uuid.uuid4()}/report.pdf", headers=stranger)

    assert foreign.status_code == absent.status_code == 404
    assert foreign.json()["error"]["code"] == absent.json()["error"]["code"]


def test_a_report_needs_a_key(client, conversation_id):
    client.headers.pop("Authorization")

    assert client.get(f"/conversations/{conversation_id}/report.pdf").status_code == 401


def test_eleventh_report_in_a_minute_is_refused(client, conversation_id):
    url = f"/conversations/{conversation_id}/report.pdf"
    statuses = [client.get(url).status_code for _ in range(11)]

    assert statuses == [200] * 10 + [429]
