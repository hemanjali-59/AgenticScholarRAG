
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import {
  Activity,
  AlertCircle,
  ArrowUpRight,
  BookOpen,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  Clock3,
  Cpu,
  Database,
  FileText,
  Layers3,
  LoaderCircle,
  MessageSquare,
  Plus,
  RefreshCw,
  Search,
  Send,
  ShieldCheck,
  Sparkles,
  UploadCloud,
  X,
} from "lucide-react";

import ReactMarkdown from "react-markdown";

import {
  askQuestion,
  getDocuments,
  getPdfUrl,
  getStats,
  searchDocuments,
  uploadDocument,
} from "./services/api";

import type {
  AgentResponse,
  ChatMessage,
  Citation,
  ResearchDocument,
  SearchResult,
  SearchStrategy,
  SystemStats,
  WorkspaceTab,
} from "./types";

import "./App.css";

const suggestions = [
  "Summarize the main contributions of this paper.",
  "What methodology does the proposed system use?",
  "What are the limitations of this research?",
  "What future work is proposed?",
];

const strategyNames: Record<SearchStrategy, string> = {
  dense: "Dense semantic search",
  bm25: "BM25 keyword search",
  hybrid: "Hybrid RRF",
  reranked: "Hybrid + Cross-encoder",
};

function errorMessage(error: unknown) {
  return error instanceof Error
    ? error.message
    : "An unexpected error occurred.";
}

function formatTime(ms: number) {
  return ms >= 1000
    ? `${(ms / 1000).toFixed(2)} s`
    : `${ms.toFixed(1)} ms`;
}

function CitationCard({
  citation,
  pdfAvailable,
}: {
  citation: Citation;
  pdfAvailable: boolean;
}) {
  return (
    <details className="citation-card">
      <summary>
        <span className="citation-number">
          [{citation.citation_id}]
        </span>

        <div className="citation-heading">
          <strong>{citation.filename}</strong>
          <small>
            Page {citation.page_number}
            {" · "}
            {citation.section_title || "Research excerpt"}
          </small>
        </div>

        <ChevronDown size={16} />
      </summary>

      <div className="citation-body">
        <p>{citation.excerpt}</p>

        {pdfAvailable ? (
          <a
            className="source-link"
            href={getPdfUrl(
              citation.document_id,
              citation.page_number,
            )}
            target="_blank"
            rel="noreferrer"
          >
            View original PDF
            <ArrowUpRight size={15} />
          </a>
        ) : (
          <small>
            Upload the original PDF to enable page viewing.
          </small>
        )}
      </div>
    </details>
  );
}

function AgentTrace({
  response,
}: {
  response: AgentResponse;
}) {
  return (
    <details className="trace-panel">
      <summary>
        <Activity size={16} />
        Agent execution trace
        <span className="muted">
          {response.trace.length} stages
        </span>
        <ChevronDown size={15} />
      </summary>

      <div className="trace-list">
        {response.trace.map((event, index) => (
          <div className="trace-event" key={index}>
            <div className="trace-dot" />

            <div className="trace-content">
              <div className="trace-title">
                <strong>
                  {event.stage.replaceAll("_", " ")}
                </strong>

                <span>
                  {formatTime(event.elapsed_ms)}
                </span>
              </div>

              <pre>
                {JSON.stringify(event.details, null, 2)}
              </pre>
            </div>
          </div>
        ))}
      </div>
    </details>
  );
}

function App() {
  const [tab, setTab] =
    useState<WorkspaceTab>("chat");

  const [documents, setDocuments] =
    useState<ResearchDocument[]>([]);

  const [stats, setStats] =
    useState<SystemStats | null>(null);

  const [selected, setSelected] =
    useState<string[]>([]);

  const [messages, setMessages] =
    useState<ChatMessage[]>([]);

  const [question, setQuestion] = useState("");
  const [searchQuery, setSearchQuery] = useState("");

  const [strategy, setStrategy] =
    useState<SearchStrategy>("reranked");

  const [topK, setTopK] = useState(5);

  const [searchResult, setSearchResult] =
    useState<SearchResult | null>(null);

  const [busy, setBusy] = useState(false);
  const [searching, setSearching] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [dragging, setDragging] = useState(false);

  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const inputRef = useRef<HTMLInputElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const online = Boolean(
    stats?.qdrant_ready && stats?.ollama_ready,
  );

  const scope = selected.length ? selected : null;

  async function refresh() {
    setRefreshing(true);

    try {
      const [docs, system] = await Promise.all([
        getDocuments(),
        getStats(),
      ]);

      setDocuments(docs);
      setStats(system);

      setSelected((current) =>
        current.filter((id) =>
          docs.some(
            (doc) =>
              doc.document_id === id &&
              doc.status === "indexed",
          ),
        ),
      );
    } catch (err) {
      setError(errorMessage(err));
      setStats(null);
    } finally {
      setRefreshing(false);
    }
  }

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void refresh();
    }, 0);

    return () => window.clearTimeout(timer);
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, busy]);

  function toggleDocument(id: string) {
    setSelected((current) =>
      current.includes(id)
        ? current.filter((value) => value !== id)
        : [...current, id],
    );
  }

  async function handleUpload(files: FileList | File[]) {
    if (uploading || busy || searching) return;

    setUploading(true);
    setError("");
    setNotice("");

    let completed = 0;

    try {
      for (const file of Array.from(files)) {
        if (!file.name.toLowerCase().endsWith(".pdf")) {
          throw new Error("Only PDF files are supported.");
        }

        if (file.size > 50 * 1024 * 1024) {
          throw new Error(
            "Each PDF must be smaller than 50 MB.",
          );
        }

        const result = await uploadDocument(file);

        completed += 1;

        setNotice(
          result.status === "duplicate"
            ? `${file.name} is already indexed and verified.`
            : `${file.name} indexed successfully: ${result.total_chunks} chunks.`,
        );
      }
    } catch (err) {
      setError(
        `${completed ? `${completed} file(s) processed. ` : ""}${errorMessage(err)}`,
      );
    } finally {
      await refresh();
      setUploading(false);

      if (inputRef.current) {
        inputRef.current.value = "";
      }
    }
  }

  async function sendQuestion(value: string) {
    const text = value.trim();

    if (!text || busy || uploading || searching) return;

    setError("");
    setQuestion("");
    setBusy(true);

    setMessages((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        role: "user",
        content: text,
      },
    ]);

    try {
      const response = await askQuestion(text, scope);

      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: response.answer,
          response,
        },
      ]);
    } catch (err) {
      setError(errorMessage(err));
      setQuestion(text);
    } finally {
      setBusy(false);
    }
  }

  async function runSearch(event: FormEvent) {
    event.preventDefault();

    if (
      !searchQuery.trim() ||
      searching ||
      uploading ||
      busy
    ) return;

    setSearching(true);
    setError("");
    setSearchResult(null);

    try {
      const result = await searchDocuments(
        searchQuery.trim(),
        strategy,
        topK,
        scope,
      );

      setSearchResult(result);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSearching(false);
    }
  }

  function pdfAvailable(documentId: string) {
    return documents.some(
      (doc) =>
        doc.document_id === documentId &&
        doc.pdf_available,
    );
  }

  const navigation = [
    {
      id: "chat" as const,
      label: "Research Chat",
      icon: MessageSquare,
    },
    {
      id: "retrieval" as const,
      label: "Retrieval Lab",
      icon: Search,
    },
    {
      id: "analytics" as const,
      label: "System Analytics",
      icon: Activity,
    },
  ];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <BookOpen size={24} />
          </div>

          <div>
            <h1>ScholarRAG</h1>
            <span>RESEARCH INTELLIGENCE</span>
          </div>
        </div>

        <div className="sidebar-section">
          <div className="section-label">Workspace</div>

          {navigation.map((item) => (
            <button
              key={item.id}
              className={`nav-button ${tab === item.id ? "active" : ""
                }`}
              onClick={() => setTab(item.id)}
            >
              <item.icon size={19} />
              {item.label}
            </button>
          ))}
        </div>

        <div className="sidebar-section library">
          <div className="section-label library-title">
            Document library
            <span>{documents.length}</span>
          </div>

          <input
            ref={inputRef}
            type="file"
            accept=".pdf,application/pdf"
            multiple
            hidden
            onChange={(event) => {
              if (event.target.files) {
                void handleUpload(event.target.files);
              }
            }}
          />

          <button
            className={`upload-zone ${dragging ? "dragging" : ""
              }`}
            disabled={uploading || busy || searching}
            onClick={() => inputRef.current?.click()}
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              void handleUpload(event.dataTransfer.files);
            }}
          >
            {uploading ? (
              <LoaderCircle className="spin" size={26} />
            ) : (
              <UploadCloud size={26} />
            )}

            <strong>
              {uploading ? "Indexing PDFs..." : "Upload PDFs"}
            </strong>

            <small>Click or drag and drop</small>
            <small>Up to 50 MB per file</small>
          </button>

          <div className="scope-label">
            {selected.length
              ? `${selected.length} selected`
              : "Searching all indexed documents"}

            {selected.length > 0 && (
              <button
                className="text-button"
                onClick={() => setSelected([])}
              >
                Clear
              </button>
            )}
          </div>

          <div className="document-list">
            {documents.map((doc) => (
              <div
                className={`document-card ${selected.includes(doc.document_id)
                    ? "selected"
                    : ""
                  }`}
                key={doc.document_id}
              >
                <label className="document-select">
                  <input
                    type="checkbox"
                    disabled={doc.status !== "indexed"}
                    checked={selected.includes(
                      doc.document_id,
                    )}
                    onChange={() =>
                      toggleDocument(doc.document_id)
                    }
                  />

                  <FileText size={19} />

                  <div className="document-info">
                    <strong title={doc.filename}>
                      {doc.filename}
                    </strong>

                    <small>
                      {doc.total_pages || 0} pages
                      {" · "}
                      {doc.expected_chunks} chunks
                    </small>
                  </div>
                </label>

                <div className="document-footer">
                  <span className={`status ${doc.status}`}>
                    {doc.status}
                  </span>

                  {doc.pdf_available && (
                    <a
                      href={getPdfUrl(doc.document_id)}
                      target="_blank"
                      rel="noreferrer"
                      title="Open PDF"
                    >
                      <ArrowUpRight size={16} />
                    </a>
                  )}
                </div>
              </div>
            ))}

            {!documents.length && (
              <p className="empty-library">
                Upload a research paper to get started.
              </p>
            )}
          </div>
        </div>

        <div className="sidebar-bottom">
          <ShieldCheck size={18} />

          <div>
            <strong>Local-first AI</strong>
            <small>Local document processing</small>
          </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div>
            <div className="eyebrow">ScholarRAG 2.0</div>

            <h2>
              {tab === "chat"
                ? "Research workspace"
                : tab === "retrieval"
                  ? "Retrieval laboratory"
                  : "System analytics"}
            </h2>
          </div>

          <div className="topbar-actions">
            <div className="health-indicator">
              <span
                className={`health-dot ${online ? "online" : "offline"
                  }`}
              />
              {online ? "Local AI online" : "Not ready"}
            </div>

            <button
              className="icon-button"
              title="Refresh system"
              disabled={refreshing}
              onClick={() => void refresh()}
            >
              <RefreshCw
                size={18}
                className={refreshing ? "spin" : ""}
              />
            </button>
          </div>
        </header>

        <div className="workspace">
          <div className="metric-grid">
            <Metric
              icon={<BookOpen size={20} />}
              label="Indexed documents"
              value={stats?.indexed_documents ?? "—"}
            />

            <Metric
              icon={<Database size={20} />}
              label="Knowledge chunks"
              value={stats?.total_chunks ?? "—"}
            />

            <Metric
              icon={<Cpu size={20} />}
              label="Embedding dimensions"
              value={stats?.embedding_dimensions ?? "—"}
            />

            <Metric
              icon={<BrainCircuit size={20} />}
              label="Inference engine"
              value={stats?.generation_model ?? "—"}
            />
          </div>

          {error && (
            <div className="alert error-alert" role="alert">
              <AlertCircle size={19} />
              <span>{error}</span>

              <button onClick={() => setError("")}>
                <X size={18} />
              </button>
            </div>
          )}

          {notice && (
            <div className="alert success-alert">
              <CheckCircle2 size={19} />
              <span>{notice}</span>

              <button onClick={() => setNotice("")}>
                <X size={18} />
              </button>
            </div>
          )}

          {tab === "chat" && (
            <section className="chat-panel panel">
              <div className="panel-header">
                <div className="panel-heading">
                  <Sparkles size={21} />

                  <div>
                    <h3>Research assistant</h3>
                    <small>
                      Hybrid retrieval · Agentic reasoning
                    </small>
                  </div>
                </div>

                <button
                  className="secondary-button"
                  disabled={busy}
                  onClick={() => {
                    setMessages([]);
                    setQuestion("");
                  }}
                >
                  <Plus size={16} />
                  New chat
                </button>
              </div>

              <div className="chat-messages">
                {!messages.length && (
                  <div className="welcome">
                    <div className="welcome-icon">
                      <BrainCircuit size={38} />
                    </div>

                    <div className="eyebrow">
                      YOUR LOCAL RESEARCH COPILOT
                    </div>

                    <h2>Explore knowledge, deeply.</h2>

                    <p>
                      Ask questions across your research papers
                      and receive evidence-based answers with
                      traceable academic citations.
                    </p>

                    <div className="suggestion-grid">
                      {suggestions.map((item) => (
                        <button
                          key={item}
                          disabled={
                            busy ||
                            uploading ||
                            searching ||
                            !stats?.indexed_documents
                          }
                          onClick={() =>
                            void sendQuestion(item)
                          }
                        >
                          {item}
                          <ArrowUpRight size={16} />
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {messages.map((message) => (
                  <article
                    className={`message ${message.role}`}
                    key={message.id}
                  >
                    {message.role === "assistant" && (
                      <div className="assistant-label">
                        <div className="assistant-avatar">
                          <Sparkles size={17} />
                        </div>

                        <strong>ScholarRAG</strong>
                      </div>
                    )}

                    <div className="message-content">
                      {message.role === "assistant" ? (
                        <ReactMarkdown>
                          {message.content}
                        </ReactMarkdown>
                      ) : (
                        message.content
                      )}
                    </div>

                    {message.response && (
                      <>
                        <div className="response-meta">
                          <span>
                            <Clock3 size={14} />
                            {formatTime(
                              message.response.elapsed_ms,
                            )}
                          </span>

                          <span>
                            <Layers3 size={14} />
                            {message.response.retrieval_attempts}
                            {" retrieval attempt(s)"}
                          </span>

                          <span
                            className={
                              message.response
                                .citation_ids_valid
                                ? "green"
                                : "muted"
                            }
                          >
                            <ShieldCheck size={14} />

                            {message.response.citation_ids_valid
                              ? "Citation IDs validated"
                              : message.response.status.replaceAll(
                                "_",
                                " ",
                              )}
                          </span>
                        </div>

                        {message.response.citations.length >
                          0 && (
                            <div className="sources">
                              <h4>
                                Sources (
                                {message.response.citations.length}
                                )
                              </h4>

                              {message.response.citations.map(
                                (citation) => (
                                  <CitationCard
                                    key={citation.citation_id}
                                    citation={citation}
                                    pdfAvailable={pdfAvailable(
                                      citation.document_id,
                                    )}
                                  />
                                ),
                              )}
                            </div>
                          )}

                        <AgentTrace
                          response={message.response}
                        />
                      </>
                    )}
                  </article>
                ))}

                {busy && (
                  <div className="thinking">
                    <LoaderCircle
                      size={22}
                      className="spin"
                    />

                    <div>
                      <strong>Analyzing your research...</strong>
                      <small>
                        Retrieving evidence, reranking and
                        generating a grounded response.
                      </small>
                    </div>
                  </div>
                )}

                <div ref={bottomRef} />
              </div>

              <form
                className="composer"
                onSubmit={(event) => {
                  event.preventDefault();
                  void sendQuestion(question);
                }}
              >
                <textarea
                  value={question}
                  maxLength={1000}
                  rows={2}
                  placeholder="Ask a question about your research..."
                  onChange={(event) =>
                    setQuestion(event.target.value)
                  }
                  onKeyDown={(event) => {
                    if (
                      event.key === "Enter" &&
                      !event.shiftKey
                    ) {
                      event.preventDefault();
                      void sendQuestion(question);
                    }
                  }}
                />

                <div className="composer-footer">
                  <small>
                    {selected.length
                      ? `${selected.length} document(s) selected`
                      : "All indexed documents"}
                    {" · "}
                    {question.length}/1000
                  </small>

                  <button
                    className="primary-button"
                    disabled={
                      !question.trim() ||
                      busy ||
                      uploading ||
                      searching ||
                      !stats?.indexed_documents
                    }
                    type="submit"
                  >
                    {busy ? (
                      <LoaderCircle
                        className="spin"
                        size={17}
                      />
                    ) : (
                      <Send size={17} />
                    )}
                    Ask AI
                  </button>
                </div>
              </form>

              <p className="disclaimer">
                AI-generated research assistance. Verify
                important claims against the original sources.
              </p>
            </section>
          )}

          {tab === "retrieval" && (
            <section className="panel retrieval-panel">
              <div className="panel-heading">
                <Search size={23} />

                <div>
                  <h3>Retrieval playground</h3>
                  <small>
                    Inspect ranked evidence without LLM generation.
                  </small>
                </div>
              </div>

              <form
                className="retrieval-form"
                onSubmit={runSearch}
              >
                <input
                  className="field"
                  value={searchQuery}
                  maxLength={1000}
                  placeholder="Enter a research query..."
                  onChange={(event) =>
                    setSearchQuery(event.target.value)
                  }
                />

                <div className="search-controls">
                  <label>
                    Retrieval strategy
                    <select
                      className="field"
                      value={strategy}
                      onChange={(event) =>
                        setStrategy(
                          event.target.value as SearchStrategy,
                        )
                      }
                    >
                      {Object.entries(strategyNames).map(
                        ([value, label]) => (
                          <option key={value} value={value}>
                            {label}
                          </option>
                        ),
                      )}
                    </select>
                  </label>

                  <label>
                    Top K
                    <select
                      className="field"
                      value={topK}
                      onChange={(event) =>
                        setTopK(Number(event.target.value))
                      }
                    >
                      {[3, 5, 10, 15, 20].map((value) => (
                        <option key={value}>{value}</option>
                      ))}
                    </select>
                  </label>

                  <button
                    className="primary-button"
                    disabled={
                      searching ||
                      busy ||
                      uploading ||
                      !searchQuery.trim()
                    }
                  >
                    {searching ? (
                      <LoaderCircle
                        className="spin"
                        size={17}
                      />
                    ) : (
                      <Search size={17} />
                    )}

                    Search
                  </button>
                </div>
              </form>

              {searchResult && (
                <div className="retrieval-results">
                  <div className="result-summary">
                    <strong>
                      {searchResult.hits.length} results
                    </strong>

                    <span>
                      {searchResult.strategy.replaceAll("_", " ")}
                    </span>

                    <span>
                      {formatTime(searchResult.elapsed_ms)}
                    </span>
                  </div>

                  {searchResult.hits.map((hit, index) => (
                    <article
                      className="result-card"
                      key={hit.chunk_id}
                    >
                      <div className="result-heading">
                        <span className="rank">
                          #{index + 1}
                        </span>

                        <div>
                          <h4>
                            {hit.section_title ||
                              "Document excerpt"}
                          </h4>

                          <small>
                            {hit.filename}
                            {" · Page "}
                            {hit.page_number}
                          </small>
                        </div>

                        {pdfAvailable(hit.document_id) && (
                          <a
                            href={getPdfUrl(
                              hit.document_id,
                              hit.page_number,
                            )}
                            target="_blank"
                            rel="noreferrer"
                            className="source-link"
                          >
                            <ArrowUpRight size={18} />
                          </a>
                        )}
                      </div>

                      <p>{hit.text}</p>

                      <div className="score-grid">
                        {[
                          ["Final", hit.score],
                          ["Dense", hit.dense_score],
                          ["BM25", hit.sparse_score],
                          ["RRF", hit.fusion_score],
                          ["Reranker", hit.rerank_score],
                        ].map(([label, value]) =>
                          typeof value === "number" ? (
                            <div
                              className="score"
                              key={String(label)}
                            >
                              <small>{label}</small>
                              <strong>
                                {value.toFixed(4)}
                              </strong>
                            </div>
                          ) : null,
                        )}
                      </div>
                    </article>
                  ))}
                </div>
              )}
            </section>
          )}

          {tab === "analytics" && (
            <Analytics stats={stats} />
          )}
        </div>
      </main>
    </div>
  );
}

function Metric({
  icon,
  label,
  value,
}: {
  icon: React.ReactNode;
  label: string;
  value: string | number;
}) {
  return (
    <div className="metric-card">
      <div className="metric-icon">{icon}</div>

      <div>
        <small>{label}</small>
        <strong>{value}</strong>
      </div>
    </div>
  );
}

function Analytics({
  stats,
}: {
  stats: SystemStats | null;
}) {
  const benchmark = [
    {
      name: "Dense",
      recall: 0.6667,
      mrr: 0.5833,
      ndcg: 0.6052,
      latency: 121.45,
    },
    {
      name: "BM25",
      recall: 0.8333,
      mrr: 0.7083,
      ndcg: 0.7384,
      latency: 61.58,
    },
    {
      name: "Hybrid RRF",
      recall: 1,
      mrr: 0.5694,
      ndcg: 0.6769,
      latency: 152.36,
    },
    {
      name: "Cross-encoder",
      recall: 1,
      mrr: 0.9167,
      ndcg: 0.9385,
      latency: 1083.86,
    },
  ];

  return (
    <div className="analytics-grid">
      <section className="panel analytics-panel">
        <h3>Service health</h3>

        {[
          ["Qdrant vector database", stats?.qdrant_ready],
          ["Ollama inference engine", stats?.ollama_ready],
        ].map(([name, ready]) => (
          <div className="service-row" key={String(name)}>
            <span>{name}</span>

            <span className={ready ? "green" : "red"}>
              {ready ? "Operational" : "Unavailable"}
            </span>
          </div>
        ))}

        <h3>Model configuration</h3>

        {[
          ["Embedding", stats?.embedding_model],
          ["Reranking", stats?.reranking_model],
          ["Generation", stats?.generation_model],
          ["Inference", "Local CPU"],
        ].map(([label, value]) => (
          <div className="model-row" key={label}>
            <small>{label}</small>
            <strong>{value || "—"}</strong>
          </div>
        ))}
      </section>

      <section className="panel analytics-panel">
        <h3>Document registry</h3>

        {[
          ["Total documents", stats?.total_documents],
          ["Indexed", stats?.indexed_documents],
          ["Pending", stats?.pending_documents],
          ["Indexing", stats?.indexing_documents],
          ["Failed", stats?.failed_documents],
          ["Vector points", stats?.total_chunks],
        ].map(([label, value]) => (
          <div className="service-row" key={label}>
            <span>{label}</span>
            <strong>{value ?? "—"}</strong>
          </div>
        ))}
      </section>

      <section className="panel analytics-panel benchmark">
        <div className="eyebrow">OFFLINE EVALUATION</div>
        <h3>Retrieval quality benchmark</h3>

        <p className="muted">
          Recorded results from six provisional page-level
          relevance queries on one research paper.
          These are historical measurements, not live metrics.
        </p>

        <div className="chart-legend">
          <span><i className="recall-color" /> Recall@5</span>
          <span><i className="mrr-color" /> MRR@5</span>
          <span><i className="ndcg-color" /> nDCG@5</span>
        </div>

        {benchmark.map((item) => (
          <div className="benchmark-group" key={item.name}>
            <div className="benchmark-title">
              <strong>{item.name}</strong>
              <small>{item.latency.toFixed(1)} ms</small>
            </div>

            {[
              ["recall", item.recall],
              ["mrr", item.mrr],
              ["ndcg", item.ndcg],
            ].map(([name, value]) => (
              <div className="bar-row" key={name}>
                <div className="bar-track">
                  <div
                    className={`bar-fill ${name}-color`}
                    style={{
                      width: `${Number(value) * 100}%`,
                    }}
                  />
                </div>

                <span>
                  {(Number(value) * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
        ))}

        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Recall@5</th>
                <th>MRR@5</th>
                <th>nDCG@5</th>
                <th>Latency</th>
              </tr>
            </thead>

            <tbody>
              {benchmark.map((item) => (
                <tr key={item.name}>
                  <td>{item.name}</td>
                  <td>{item.recall.toFixed(4)}</td>
                  <td>{item.mrr.toFixed(4)}</td>
                  <td>{item.ndcg.toFixed(4)}</td>
                  <td>{item.latency.toFixed(1)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

export default App;
