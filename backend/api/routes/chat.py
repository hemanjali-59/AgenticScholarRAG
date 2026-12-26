
import logging

from threading import Lock

from fastapi import APIRouter, HTTPException

from backend.api.schemas import ChatRequest

from backend.agent.schemas import AgentResponse

from backend.agent.workflow import (
    get_scholar_agent,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/chat",
    tags=["Agentic RAG"],
)

INFERENCE_LOCK = Lock()


@router.post("", response_model=AgentResponse)
def chat(request: ChatRequest):

    acquired = INFERENCE_LOCK.acquire(
        blocking=False
    )

    if not acquired:

        raise HTTPException(
            status_code=429,
            detail="The AI is busy. Please try again shortly.",
        )

    try:

        agent = get_scholar_agent()

        return agent.ask(
            question=request.question,
            document_ids=request.document_ids,
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:

        logger.exception("Agent execution failed")

        raise HTTPException(
            status_code=500,
            detail="AI execution failed. Check backend logs.",
        ) from error

    finally:

        INFERENCE_LOCK.release()
