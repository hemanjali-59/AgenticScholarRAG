
import logging
import re
import shutil
import tempfile

from pathlib import Path
from threading import RLock

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    UploadFile,
)

from fastapi.responses import FileResponse

from backend.core.config import settings

from backend.document_service import (
    get_document_service,
)

from backend.ingestion.exceptions import (
    DocumentValidationError,
    NoExtractableTextError,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents"],
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

UPLOAD_LOCK = RLock()

MAX_UPLOAD_BYTES = int(
    settings.max_file_size_mb * 1024 * 1024
)


def validate_document_id(document_id):

    if not re.fullmatch(
        r"[a-f0-9]{64}",
        document_id,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid document ID.",
        )


@router.post("/upload")
def upload_document(
    file: UploadFile=File(...),
):

    filename = (
        (file.filename or "")
        .replace("\\", "/")
        .split("/")[-1]
    )

    if (
        not filename
        or not filename.lower().endswith(".pdf")
        or ":" in filename
        or "\x00" in filename
        or len(filename) > 200
    ):
        raise HTTPException(
            status_code=400,
            detail="A valid PDF filename is required.",
        )

    try:

        with UPLOAD_LOCK:

            with tempfile.TemporaryDirectory(
                dir=UPLOAD_DIR
            ) as temporary_directory:

                temporary_path = (
                    Path(temporary_directory) / filename
                )

                size = 0

                with temporary_path.open("wb") as output:

                    while True:

                        block = file.file.read(
                            1024 * 1024
                        )

                        if not block:
                            break

                        size += len(block)

                        if size > MAX_UPLOAD_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail="PDF exceeds upload limit.",
                            )

                        output.write(block)

                if size == 0:
                    raise HTTPException(
                        status_code=400,
                        detail="Uploaded PDF is empty.",
                    )

                service = get_document_service()

                candidate = (
                    service.detector.build_candidate(
                        temporary_path
                    )
                )

                destination = (
                    UPLOAD_DIR
                    / f"{candidate.document_id}.pdf"
                )

                if not destination.exists():

                    shutil.copyfile(
                        temporary_path,
                        destination,
                    )

                result = service.ingest_document(
                    temporary_path
                )

                return result

    except HTTPException:
        raise

    except (
        DocumentValidationError,
        NoExtractableTextError,
    ) as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except RuntimeError as error:

        logger.exception("Document indexing conflict")

        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from error

    except Exception as error:

        logger.exception("Document upload failed")

        raise HTTPException(
            status_code=500,
            detail="Document processing failed. Check backend logs.",
        ) from error

    finally:

        file.file.close()


@router.get("")
def list_documents():

    service = get_document_service()

    documents = service.list_documents()

    for document in documents:

        document["pdf_available"] = (
            UPLOAD_DIR
            / f"{document['document_id']}.pdf"
        ).is_file()

    return {
        "total": len(documents),
        "documents": documents,
    }


@router.get("/{document_id}")
def get_document(document_id: str):

    validate_document_id(document_id)

    service = get_document_service()

    document = service.repository.get_document(
        document_id
    )

    if document is None:

        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    result = document.model_dump(mode="json")

    result["pdf_available"] = (
        UPLOAD_DIR / f"{document_id}.pdf"
    ).is_file()

    return result


@router.get("/{document_id}/pdf")
def view_document(document_id: str):

    validate_document_id(document_id)

    service = get_document_service()

    document = service.repository.get_document(
        document_id
    )

    if document is None:

        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    path = UPLOAD_DIR / f"{document_id}.pdf"

    if not path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Original PDF is unavailable. Upload it again.",
        )

    return FileResponse(
        path=path,
        media_type="application/pdf",
        filename=document.filename,
        content_disposition_type="inline",
    )
