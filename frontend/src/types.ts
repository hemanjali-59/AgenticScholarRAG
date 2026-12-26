
export interface ResearchDocument {
    document_id: string;
    filename: string;
    file_size_bytes: number;
    total_pages: number | null;
    expected_chunks: number;
    status: string;
    pdf_available: boolean;
    created_at: string;
    indexed_at: string | null;
    last_error: string | null;
}

export interface Citation {
    citation_id: number;
    chunk_id: string;
    document_id: string;
    filename: string;
    page_number: number;
    section_title: string | null;
    excerpt: string;
}

export interface TraceEvent {
    stage: string;
    elapsed_ms: number;
    details: Record<string, unknown>;
}

export interface AgentResponse {
    question: string;
    answer: string;
    status: string;
    citations: Citation[];
    trace: TraceEvent[];
    retrieval_attempts: number;
    elapsed_ms: number;
    citation_ids_valid: boolean;
}

export interface SearchHit {
    chunk_id: string;
    document_id: string;
    filename: string;
    page_number: number;
    section_title: string | null;
    text: string;
    score: number;
    dense_score: number | null;
    sparse_score: number | null;
    fusion_score: number | null;
    rerank_score: number | null;
    dense_rank: number | null;
    sparse_rank: number | null;
}

export interface SearchResult {
    query: string;
    strategy: string;
    hits: SearchHit[];
    elapsed_ms: number;
    dense_candidates: number;
    sparse_candidates: number;
}

export interface SystemStats {
    application: string;
    total_documents: number;
    indexed_documents: number;
    pending_documents: number;
    indexing_documents: number;
    failed_documents: number;
    total_chunks: number;
    embedding_dimensions: number;
    embedding_model: string;
    generation_model: string;
    reranking_model: string;
    qdrant_ready: boolean;
    ollama_ready: boolean;
    local_inference: boolean;
}

export interface UploadResult {
    status: string;
    document_id: string;
    filename: string;
    total_chunks: number;
    verified: boolean;
    elapsed_seconds: number;
}

export interface ChatMessage {
    id: string;
    role: "user" | "assistant";
    content: string;
    response?: AgentResponse;
}

export type SearchStrategy =
    | "dense"
    | "bm25"
    | "hybrid"
    | "reranked";

export type WorkspaceTab =
    | "chat"
    | "retrieval"
    | "analytics";
