
from pydantic import BaseModel, Field


class SearchHit(BaseModel):

    chunk_id: str
    document_id: str
    filename: str

    page_number: int = Field(ge=1)

    section_title: str | None = None

    text: str

    score: float = 0.0

    dense_score: float | None = None
    sparse_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None

    dense_rank: int | None = None
    sparse_rank: int | None = None

    @classmethod
    def from_payload(
        cls,
        point_id,
        payload,
        score=0.0,
    ):

        return cls(
            chunk_id=str(point_id),
            document_id=payload["document_id"],
            filename=payload["filename"],
            page_number=payload["page_number"],
            section_title=payload.get("section_title"),
            text=payload["text"],
            score=float(score),
        )


class SearchResult(BaseModel):

    query: str
    strategy: str

    hits: list[SearchHit]

    elapsed_ms: float = Field(ge=0)

    dense_candidates: int = 0
    sparse_candidates: int = 0
