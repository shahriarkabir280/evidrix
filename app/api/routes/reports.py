"""GET /conversations/{id}/report.pdf: a conversation as a PDF with its evidence."""

import uuid
from datetime import UTC, datetime

import structlog
from fastapi import APIRouter, Depends, HTTPException, Response, status

from app.api.deps import CurrentUserId, DbSession
from app.api.rate_limit import rate_limit
from app.api.routes.chat import QUOTE_CHARS
from app.db.models import ChatQuery
from app.db.repositories import chats as chats_repo
from app.reports.pdf import ReportSource, ReportTurn, location_label, render_report

router = APIRouter(prefix="/conversations", tags=["reports"])
logger = structlog.get_logger(__name__)

MAX_REPORT_TURNS = 100  # bounds the size of the file and the time to draw it


@router.get(
    "/{conversation_id}/report.pdf",
    dependencies=[Depends(rate_limit("report"))],
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}, "description": "The report"}},
)
def conversation_report(
    conversation_id: uuid.UUID, session: DbSession, owner_id: CurrentUserId
) -> Response:
    """The conversation's questions, answers and cited passages, from what /chat stored."""
    newest, total = chats_repo.list_for_owner(
        session, owner_id, limit=MAX_REPORT_TURNS, offset=0, conversation_id=conversation_id
    )
    if not newest:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            {"code": "conversation_not_found", "message": "Conversation not found."},
        )
    now = datetime.now(UTC)
    pdf = render_report(
        [to_turn(chat) for chat in reversed(newest)],
        generated_at=now,
        omitted=total - len(newest),
    )
    logger.info("report_exported", turns=len(newest), size_bytes=len(pdf))
    filename = f"evidrix-report-{now:%Y-%m-%d}-{conversation_id.hex[:8]}.pdf"
    return Response(
        pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, no-store",
        },
    )


def to_turn(chat: ChatQuery) -> ReportTurn:
    return ReportTurn(
        question=chat.question,
        asked_at=chat.created_at,
        answer=chat.answer,
        abstained=bool(chat.abstained),
        abstain_reason=chat.abstain_reason,
        error_code=chat.error_code,
        search_query=chat.search_query,
        llm_model=chat.llm_model,
        sources=[to_source(citation) for citation in chat.citations],
    )


def to_source(citation: dict) -> ReportSource:
    quote = citation["quote"]
    return ReportSource(
        marker=citation["marker"],
        title=citation["document_title"],
        location=location_label(
            citation["section_path"], citation["page_start"], citation["page_end"]
        ),
        # /chat stores the start of the passage; show that it goes on.
        quote=f"{quote.rstrip()}…" if len(quote) >= QUOTE_CHARS else quote,
    )
