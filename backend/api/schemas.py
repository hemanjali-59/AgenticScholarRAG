
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class QueryRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=1000,
    )

    document_ids: list[str] | None = Field(
        default=None,
        max_length=100,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, values):

        if values is None:
            return None

        import re

        for value in values:

            if not re.fullmatch(
                r"[a-f0-9]{64}", value
            ):
                raise ValueError("Invalid document ID.")

        return list(dict.fromkeys(values))


class ChatRequest(QueryRequest):

    pass


class SearchRequest(QueryRequest):

    strategy: Literal[
        "dense",
        "bm25",
        "hybrid",
        "reranked",
    ] = "reranked"

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )
