"""Turns a stored conversation into a PDF report: questions, answers and the cited passages.

Everything printed comes from documents or from a model that read them, so it is untrusted. It is
only ever drawn as text: no Markdown or HTML interpretation by the PDF library, and no links.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

from fontTools.ttLib import TTFont
from fpdf import FPDF
from fpdf.enums import WrapMode, XPos, YPos

from app.rag.generation import CITATION_RUN

# fontTools logs every step of embedding a font at INFO.
logging.getLogger("fontTools").setLevel(logging.WARNING)

FONT_DIR = Path(__file__).parent / "fonts"
# The PDF built-in fonts only cover Latin-1; documents contain arrows, Greek and math symbols.
BODY, MONO = "DejaVu", "DejaVuMono"
FONT_FILES = {
    (BODY, ""): "DejaVuSans.ttf",
    (BODY, "B"): "DejaVuSans-Bold.ttf",
    (MONO, ""): "DejaVuSansMono.ttf",
}
REPLACEMENT = "\ufffd"

INK, MUTED, ACCENT = (32, 33, 36), (105, 110, 118), (31, 95, 191)
CODE_BACKGROUND = (243, 244, 246)

# The same block and inline-code rules as renderAnswer in app/ui/render.js.
_CODE_BLOCK = re.compile(r"(```[^\n]*\n.*?```)", re.DOTALL)
_INLINE_CODE = re.compile(r"(`[^`\n]+`)")

ABSTAINED = "I couldn't find this in your documents, so I won't guess."
NO_SOURCES = "There were no processed documents to search."


@dataclass(frozen=True)
class ReportSource:
    marker: int
    title: str
    location: str  # "Section > Subsection · p. 3"; empty if unknown
    quote: str


@dataclass(frozen=True)
class ReportTurn:
    question: str
    asked_at: datetime
    answer: str | None
    abstain_reason: str | None = None
    abstained: bool = False
    error_code: str | None = None
    search_query: str | None = None
    llm_model: str | None = None
    sources: Sequence[ReportSource] = field(default_factory=tuple)


def location_label(section_path: str | None, page_start: int | None, page_end: int | None) -> str:
    """The same label as locationLabel in app/ui/render.js."""
    parts = [section_path] if section_path else []
    if page_start is not None:
        same = page_end is None or page_end == page_start
        parts.append(f"p. {page_start}" if same else f"pp. {page_start}–{page_end}")
    return " · ".join(parts)


def plain_passage(text: str) -> str:
    """A Markdown passage without its markup: heading marks, code fences and blank lines."""
    lines, in_code = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif in_code:
            lines.append(line)  # as is: "# comment" in code is not a heading
        elif line.strip():
            line = re.sub(r"^#{1,6}[ \t]+", "", line)
            lines.append(_INLINE_CODE.sub(lambda code: code.group()[1:-1], line))
    return "\n".join(lines)


@cache
def _supported(family: str, style: str) -> frozenset[int]:
    with TTFont(FONT_DIR / FONT_FILES[family, style], lazy=True) as font:
        return frozenset(font.getBestCmap())


class _Report(FPDF):
    def __init__(self) -> None:
        super().__init__(format="A4")
        for (family, style), filename in FONT_FILES.items():
            self.add_font(family, style, FONT_DIR / filename)
        self.set_margins(20, 18)
        self.set_auto_page_break(True, margin=20)
        self.replaced = False  # a character had no glyph in the fonts

    def footer(self) -> None:
        self.set_y(-14)
        self.use(BODY, 8, MUTED)
        self.cell(0, 5, f"Evidrix · page {self.page_no()} of {{nb}}", align="C")

    def use(self, family: str, size: float, color=INK, style: str = "") -> None:
        self.set_font(family, style, size)
        self.set_text_color(*color)

    def clean(self, text: str) -> str:
        """`text` with tabs expanded and what the current font can't draw replaced."""
        supported = _supported(BODY if self.font_family == BODY.lower() else MONO, self.font_style)
        out = []
        for char in text.replace("\r\n", "\n").expandtabs(4):
            if char == "\n" or ord(char) in supported:
                out.append(char)
            elif char.isprintable():
                out.append(REPLACEMENT)
                self.replaced = True
        return "".join(out)

    def block(self, text: str, height: float, *, fill: bool = False, wrap=WrapMode.WORD) -> None:
        self.multi_cell(
            0,
            height,
            self.clean(text),
            align="L",
            fill=fill,
            wrapmode=wrap,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    def answer(self, text: str) -> None:
        for part in _CODE_BLOCK.split(text):
            if _CODE_BLOCK.fullmatch(part):
                code = part.split("\n", 1)[1].removesuffix("```").rstrip("\n")
                self.ln(1.5)
                self.use(MONO, 8.5)
                self.set_fill_color(*CODE_BACKGROUND)
                self.block(code, 4.6, fill=True, wrap=WrapMode.CHAR)
                self.ln(1.5)
            elif part.strip():
                self._prose(part.strip("\n"))

    def _prose(self, text: str) -> None:
        for piece in _INLINE_CODE.split(text):
            if _INLINE_CODE.fullmatch(piece):
                self.use(MONO, 9.5)
                self.write(5.6, self.clean(piece[1:-1]))
                continue
            end = 0
            for run in CITATION_RUN.finditer(piece):
                self._plain(piece[end : run.start()])
                self.use(BODY, 9, ACCENT, "B")
                self.write(5.6, self.clean(run.group()))
                end = run.end()
            self._plain(piece[end:])
        self.ln(5.6)

    def _plain(self, text: str) -> None:
        if text:
            self.use(BODY, 10)
            self.write(5.6, self.clean(text))


def _timestamp(value: datetime) -> str:
    return f"{value.astimezone(UTC):%Y-%m-%d %H:%M} UTC"


def render_report(
    turns: Sequence[ReportTurn], *, generated_at: datetime, omitted: int = 0
) -> bytes:
    """The PDF's bytes. `turns` are oldest first; `omitted` older ones were left out."""
    if not turns:
        raise ValueError("A report needs at least one turn")
    pdf = _Report()
    pdf.set_creation_date(generated_at)
    pdf.set_title(" ".join(turns[0].question.split()))
    pdf.set_creator("Evidrix")
    pdf.add_page()

    pdf.use(BODY, 9, ACCENT, "B")
    pdf.block("EVIDRIX · EVIDENCE REPORT", 5)
    pdf.ln(1)
    pdf.use(BODY, 16, INK, "B")
    pdf.block(turns[0].question, 8)
    pdf.ln(1)
    pdf.use(BODY, 9, MUTED)
    models = sorted({turn.llm_model for turn in turns if turn.llm_model})
    count = f"{len(turns)} question{'' if len(turns) == 1 else 's'}"
    pdf.block(" · ".join([count, f"exported {_timestamp(generated_at)}", *models]), 5)
    if omitted:
        pdf.block(f"The {omitted} oldest questions of this conversation are not included.", 5)
    pdf.block(
        "Answers were written by a language model from the documents cited below. "
        "Check the sources before relying on them.",
        5,
    )

    for number, turn in enumerate(turns, start=1):
        _render_turn(pdf, number, turn)

    if pdf.replaced:
        pdf.ln(4)
        pdf.use(BODY, 8, MUTED)
        pdf.block(
            f"Characters this report's fonts can't show were replaced with {REPLACEMENT}.", 4.5
        )
    return bytes(pdf.output())


def _render_turn(pdf: _Report, number: int, turn: ReportTurn) -> None:
    pdf.ln(5)
    if pdf.will_page_break(30):  # don't leave a question alone at the bottom of a page
        pdf.add_page()
    pdf.set_draw_color(218, 220, 224)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(4)
    pdf.use(BODY, 11.5, INK, "B")
    pdf.block(f"{number}. {turn.question}", 6)
    pdf.use(BODY, 8, MUTED)
    pdf.block(f"Asked {_timestamp(turn.asked_at)}", 4.5)
    if turn.search_query:
        pdf.block(f"Searched for: {turn.search_query}", 4.5)
    pdf.ln(2)

    if turn.error_code:
        pdf.use(BODY, 10, MUTED)
        pdf.block(f"This question failed ({turn.error_code}).", 5.6)
        return
    if turn.abstained:
        pdf.use(BODY, 10, MUTED)
        pdf.block(NO_SOURCES if turn.abstain_reason == "no_sources" else ABSTAINED, 5.6)
        return
    pdf.answer(turn.answer or "")

    if turn.sources:
        pdf.ln(2)
        pdf.use(BODY, 9, MUTED, "B")
        pdf.block("Sources", 5)
    for source in turn.sources:
        pdf.ln(1)
        pdf.use(BODY, 9, INK, "B")
        pdf.block(f"[{source.marker}] {source.title}", 5)
        if source.location:
            pdf.use(BODY, 8, MUTED)
            pdf.block(plain_passage(source.location), 4.5)
        pdf.use(BODY, 8.5, INK)
        pdf.block(plain_passage(source.quote), 4.7)
