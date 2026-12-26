
import type {
    AgentResponse,
    ResearchDocument,
    SearchResult,
    SearchStrategy,
    SystemStats,
    UploadResult,
} from "../types";

export const API_URL =
    import.meta.env.VITE_API_URL ||
    "http://127.0.0.1:8000";

async function request<T>(
    path: string,
    options: RequestInit = {},
): Promise<T> {
    let response: Response;

    try {
        response = await fetch(`${API_URL}${path}`, options);
    } catch {
        throw new Error(
            "Cannot connect to ScholarRAG. Ensure the backend is running.",
        );
    }

    if (!response.ok) {
        const body = await response.json().catch(() => null);

        const detail = body?.detail;

        let message = `Request failed (${response.status})`;

        if (typeof detail === "string") {
            message = detail;
        } else if (Array.isArray(detail)) {
            message = detail
                .map((item) => item.msg || "Invalid request")
                .join(", ");
        }

        throw new Error(message);
    }

    return response.json() as Promise<T>;
}

export async function getDocuments() {
    const result = await request<{
        total: number;
        documents: ResearchDocument[];
    }>("/api/v1/documents");

    return result.documents;
}

export function getStats() {
    return request<SystemStats>("/api/v1/stats");
}

export function uploadDocument(file: File) {
    const data = new FormData();

    data.append("file", file);

    return request<UploadResult>(
        "/api/v1/documents/upload",
        {
            method: "POST",
            body: data,
        },
    );
}

export function askQuestion(
    question: string,
    documentIds: string[] | null,
) {
    return request<AgentResponse>("/api/v1/chat", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify({
            question,
            document_ids: documentIds,
        }),
    });
}

export function searchDocuments(
    question: string,
    strategy: SearchStrategy,
    topK: number,
    documentIds: string[] | null,
) {
    return request<SearchResult>("/api/v1/search", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify({
            question,
            strategy,
            top_k: topK,
            document_ids: documentIds,
        }),
    });
}

export function getPdfUrl(
    documentId: string,
    page = 1,
) {
    return (
        `${API_URL}/api/v1/documents/` +
        `${encodeURIComponent(documentId)}/pdf#page=${page}`
    );
}
