
from typing import TypedDict

from pydantic import BaseModel, Field

from backend.retrieval.schemas import SearchHit


class Citation(BaseModel):

    citation_id: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    section_title: str | None = None
    excerpt: str


class TraceEvent(BaseModel):

    stage: str
    elapsed_ms: float = Field(ge=0)
    details: dict = Field(default_factory=dict)


class AgentResponse(BaseModel):

    question: str
    answer: str

    status: str

    citations: list[Citation] = Field(
        default_factory=list
    )

    trace: list[TraceEvent] = Field(
        default_factory=list
    )

    retrieval_attempts: int = 0
    elapsed_ms: float = 0.0

    citation_ids_valid: bool = False


class AgentState(TypedDict, total=False):

    question: str
    search_query: str

    document_ids: list[str] | None

    hits: list[SearchHit]

    attempts: int
    sufficient: bool

    answer: str
    status: str

    citations: list[Citation]

    citation_ids_valid: bool

    trace: list[TraceEvent]
