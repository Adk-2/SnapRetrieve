import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

from langchain_groq import ChatGroq

try:
    from .config import (
        ANSWER_TOP_K,
        GROQ_MAX_TOKENS,
        GROQ_MODEL,
        GROQ_REQUEST_TIMEOUT_SECONDS,
        GROQ_TEMPERATURE,
        RETRIEVAL_TIMEOUT_SECONDS,
    )
    from .document_index import DOCUMENT_INDEX
    from .pipeline import _build_context, _build_prompt, _invoke_llm, build_default_retriever
    from .utils import (
        add_grounded_reinforcements,
        deduplicate_sources,
        filter_relevant_docs,
        get_relevance_filter_diagnostics,
        get_document_metadata,
        get_document_text,
        safe_console_text,
    )
    from .workspace_manager import WorkspaceManager
except ImportError:
    from config import (
        ANSWER_TOP_K,
        GROQ_MAX_TOKENS,
        GROQ_MODEL,
        GROQ_REQUEST_TIMEOUT_SECONDS,
        GROQ_TEMPERATURE,
        RETRIEVAL_TIMEOUT_SECONDS,
    )
    from document_index import DOCUMENT_INDEX
    from pipeline import _build_context, _build_prompt, _invoke_llm, build_default_retriever
    from utils import (
        add_grounded_reinforcements,
        deduplicate_sources,
        filter_relevant_docs,
        get_relevance_filter_diagnostics,
        get_document_metadata,
        get_document_text,
        safe_console_text,
    )
    from workspace_manager import WorkspaceManager


_llm = None
_retrievers = {}
_retrieval_executor = ThreadPoolExecutor(max_workers=4)
logger = logging.getLogger(__name__)

UNSUPPORTED_ANSWER = "I could not find this information in the indexed sources."
MIN_RETRIEVAL_CONFIDENCE = 0.2

_ANSWER_ESCAPE_PATTERNS = (
    "however",
    "general knowledge",
    "outside the context",
    "outside of the context",
    "not mentioned in the context, but",
    "not in the context, but",
    "the context does not mention",
    "the provided context does not mention",
)

_QUERY_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "whether",
    "who",
    "why",
    "with",
}

_GROUNDING_ALIASES = {
    "osho": {"osho", "rajneesh", "bhagwan", "acharya"},
    "rajneesh": {"osho", "rajneesh", "bhagwan", "acharya"},
    "bhagwan": {"osho", "rajneesh", "bhagwan", "acharya"},
    "acharya": {"osho", "rajneesh", "bhagwan", "acharya"},
    "llm": {"llm", "large language model", "large language models"},
    "large": {"llm", "large language model", "large language models"},
    "language": {"llm", "large language model", "large language models"},
    "model": {"llm", "large language model", "large language models"},
    "ai": {"ai", "artificial intelligence"},
    "artificial": {"ai", "artificial intelligence"},
    "intelligence": {"ai", "artificial intelligence"},
}

_SHORT_QUERY_TERMS = {"ai"}

_ANSWER_ALLOWED_UNSUPPORTED_TERMS = {
    "according",
    "answer",
    "based",
    "could",
    "find",
    "found",
    "indexed",
    "information",
    "mention",
    "mentioned",
    "no",
    "provided",
    "source",
    "sources",
    "state",
    "stated",
    "states",
    "yes",
}


def _get_llm() -> ChatGroq:
    global _llm
    if _llm is None:
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")
        _llm = ChatGroq(
            api_key=groq_api_key,
            model_name=GROQ_MODEL,
            temperature=GROQ_TEMPERATURE,
            max_tokens=GROQ_MAX_TOKENS,
            timeout=GROQ_REQUEST_TIMEOUT_SECONDS,
        )
    return _llm


def _get_retriever(workspace_name: str | None = None):
    workspace_name = workspace_name or WorkspaceManager.get_workspace()
    if workspace_name not in _retrievers:
        _retrievers[workspace_name] = build_default_retriever(workspace_name=workspace_name)
    else:
        print(f"Using collection: {workspace_name}")
    return _retrievers[workspace_name]


def refresh_retriever(workspace_name: str | None = None):
    workspace_name = workspace_name or WorkspaceManager.get_workspace()
    _retrievers[workspace_name] = build_default_retriever(workspace_name=workspace_name)
    return _retrievers[workspace_name]


def _invoke_with_retry(
    llm,
    prompt,
    retries=2
):

    for attempt in range(retries + 1):

        try:

            return _invoke_llm(
                llm,
                prompt
            )

        except Exception as e:

            text = str(e).lower()

            if (
                "rate_limit" in text
                and attempt < retries
            ):

                print(
                    "Groq rate limit hit. Retrying..."
                )

                time.sleep(3)

                continue

            if attempt == retries:

                return (
                    "⚠️ LLM service temporarily unavailable."
                )

            raise


def _normalize_terms(text: str) -> list[str]:
    terms = re.findall(r"[a-z0-9]+", (text or "").lower())
    normalized = []
    for term in terms:
        if term in _QUERY_STOPWORDS or (len(term) < 3 and term not in _SHORT_QUERY_TERMS):
            continue
        if term.endswith("s") and len(term) > 4:
            term = term[:-1]
        normalized.append(term)
    return normalized


def _normalized_phrase_in_text(phrase: str, text: str) -> bool:
    phrase_terms = _normalize_terms(phrase)
    text_terms = _normalize_terms(text)
    if not phrase_terms:
        return False
    if len(phrase_terms) == 1:
        return phrase_terms[0] in set(text_terms)
    phrase_text = " ".join(phrase_terms)
    normalized_text = " ".join(text_terms)
    return phrase_text in normalized_text


def _term_evidence(term: str, context: str) -> dict:
    aliases = sorted(_GROUNDING_ALIASES.get(term, {term}))
    matched_aliases = [
        alias
        for alias in aliases
        if _normalized_phrase_in_text(alias, context)
    ]
    return {
        "term": term,
        "aliases": aliases,
        "matched_aliases": matched_aliases,
        "matched": bool(matched_aliases),
    }


def _chunk_has_query_evidence(query: str, doc) -> bool:
    text = get_document_text(doc)
    return any(
        _term_evidence(term, text)["matched"]
        for term in dict.fromkeys(_normalize_terms(query))
    )


def _missing_query_terms(query: str, context: str) -> list[str]:
    query_terms = list(dict.fromkeys(_normalize_terms(query)))
    return [
        evidence["term"]
        for evidence in (_term_evidence(term, context) for term in query_terms)
        if not evidence["matched"]
    ]


def _context_grounding_evaluation(query: str, context: str, docs) -> dict:
    query_terms = list(dict.fromkeys(_normalize_terms(query)))
    term_evidence = [_term_evidence(term, context) for term in query_terms]
    matched_terms = [item["term"] for item in term_evidence if item["matched"]]
    missing_terms = [item["term"] for item in term_evidence if not item["matched"]]
    confidence = _retrieval_confidence(docs)
    has_docs = bool(docs)
    has_context = bool((context or "").strip())
    has_scored_docs = any(
        isinstance(doc, dict) and doc.get("similarity_score") is not None
        for doc in docs
    )
    retrieval_supported = (
        confidence >= MIN_RETRIEVAL_CONFIDENCE
        if has_scored_docs
        else has_docs
    )
    evidence_ratio = len(matched_terms) / len(query_terms) if query_terms else 1.0
    passed = has_context and retrieval_supported and (not query_terms or evidence_ratio >= 0.5)
    if passed:
        reason = "context_contains_alias_or_term_evidence"
    elif not has_context:
        reason = "no_context"
    elif not retrieval_supported:
        reason = "retrieval_confidence_too_low"
    else:
        reason = "insufficient_context_evidence"
    return {
        "passed": passed,
        "reason": reason,
        "query_terms": query_terms,
        "matched_terms": matched_terms,
        "missing_terms": missing_terms,
        "term_evidence": term_evidence,
        "retrieval_confidence": confidence,
        "retrieval_supported": retrieval_supported,
        "grounding_confidence": evidence_ratio,
    }


def _is_fallback_answer(answer: str) -> bool:
    return (answer or "").strip().lower() == UNSUPPORTED_ANSWER.lower()


def _extract_grounded_answer_from_context(query: str, context: str) -> str | None:
    query_terms = list(dict.fromkeys(_normalize_terms(query)))
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", context or "")
        if sentence.strip()
    ]
    if not sentences:
        return None

    def sentence_score(sentence: str) -> tuple[int, int]:
        matched_terms = sum(
            1
            for term in query_terms
            if _term_evidence(term, sentence)["matched"]
        )
        alias_hits = sum(
            len(_term_evidence(term, sentence)["matched_aliases"])
            for term in query_terms
        )
        return matched_terms, alias_hits

    best_sentence = max(sentences, key=sentence_score)
    if sentence_score(best_sentence) == (0, 0):
        return None
    return best_sentence


def _retrieval_confidence(docs) -> float:
    scores = [
        doc.get("similarity_score")
        for doc in docs
        if isinstance(doc, dict) and doc.get("similarity_score") is not None
    ]
    return max(scores) if scores else 0.0


def _has_sufficient_confidence(docs) -> bool:
    scored_docs = [
        doc
        for doc in docs
        if isinstance(doc, dict) and doc.get("similarity_score") is not None
    ]
    if not scored_docs:
        return bool(docs)
    return _retrieval_confidence(scored_docs) >= MIN_RETRIEVAL_CONFIDENCE


def _log_retrieval_state(
    query: str,
    workspace: str,
    docs,
    context: str = "",
    request_id: str | None = None,
) -> None:
    chunk_logs = []
    for index, doc in enumerate(docs, start=1):
        metadata = get_document_metadata(doc)
        chunk_logs.append(
            {
                "rank": index,
                "score": doc.get("similarity_score") if isinstance(doc, dict) else None,
                "distance": doc.get("distance") if isinstance(doc, dict) else None,
                "source": metadata.get("source_file", metadata.get("source", "Unknown")),
                "page": metadata.get("page", "?"),
                "preview": get_document_text(doc)[:300],
            }
        )

    logger.info(
        "Retrieved RAG chunks",
        extra={
            "event": "rag_retrieval",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": query,
                "chunk_count": len(docs),
                "top_sources": chunk_logs[:3],
                "chunks": chunk_logs,
            },
        },
    )

    if context:
        logger.info(
            "Final RAG context passed to LLM",
            extra={
                "event": "rag_context",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": query,
                    "context_length": len(context),
                    "context": context,
                },
            },
        )


def _is_answer_grounded(answer: str, context: str) -> bool:
    answer_text = (answer or "").strip()
    if not answer_text:
        return False

    answer_lower = answer_text.lower()
    if any(pattern in answer_lower for pattern in _ANSWER_ESCAPE_PATTERNS):
        return False

    context_terms = set(_normalize_terms(context))
    answer_terms = set(_normalize_terms(answer_text))
    if not answer_terms:
        return False

    unsupported_terms = set()
    for term in answer_terms:
        if term in context_terms or term in _ANSWER_ALLOWED_UNSUPPORTED_TERMS:
            continue
        if _term_evidence(term, context)["matched"]:
            continue
        unsupported_terms.add(term)
    return not unsupported_terms


def _answer_grounding_evaluation(answer: str, context: str) -> dict:
    answer_text = (answer or "").strip()
    if not answer_text:
        return {
            "passed": False,
            "reason": "empty_answer",
            "grounding_confidence": 0.0,
            "unsupported_terms": [],
        }

    answer_lower = answer_text.lower()
    escape_patterns = [
        pattern
        for pattern in _ANSWER_ESCAPE_PATTERNS
        if pattern in answer_lower
    ]
    if escape_patterns:
        return {
            "passed": False,
            "reason": "escape_pattern",
            "grounding_confidence": 0.0,
            "unsupported_terms": [],
            "escape_patterns": escape_patterns,
        }

    answer_terms = set(_normalize_terms(answer_text))
    if not answer_terms:
        return {
            "passed": False,
            "reason": "no_answer_terms",
            "grounding_confidence": 0.0,
            "unsupported_terms": [],
        }

    context_terms = set(_normalize_terms(context))
    supported_terms = set()
    unsupported_terms = set()
    for term in answer_terms:
        if term in context_terms or term in _ANSWER_ALLOWED_UNSUPPORTED_TERMS:
            supported_terms.add(term)
            continue
        if _term_evidence(term, context)["matched"]:
            supported_terms.add(term)
            continue
        unsupported_terms.add(term)

    grounding_confidence = len(supported_terms) / len(answer_terms)
    passed = not unsupported_terms
    return {
        "passed": passed,
        "reason": "answer_terms_supported" if passed else "unsupported_answer_terms",
        "grounding_confidence": grounding_confidence,
        "supported_terms": sorted(supported_terms),
        "unsupported_terms": sorted(unsupported_terms),
        "answer_term_count": len(answer_terms),
    }


def _unsupported_result(sources, return_context: bool, context: str = "", docs=None) -> dict:
    result = {
        "answer": UNSUPPORTED_ANSWER,
        "sources": sources,
    }
    if return_context:
        result["context"] = context
        result["documents"] = docs or []
    return result


def _retrieve_with_timeout(retriever, query: str, top_k: int, request_id: str | None):
    future = _retrieval_executor.submit(retriever.retrieve, query, top_k=top_k)
    try:
        return future.result(timeout=RETRIEVAL_TIMEOUT_SECONDS)
    except FutureTimeoutError as exc:
        future.cancel()
        logger.error(
            "RAG retrieval timed out",
            extra={
                "event": "rag_retrieval_timeout",
                "context": {
                    "request_id": request_id,
                    "top_k": top_k,
                    "timeout_seconds": RETRIEVAL_TIMEOUT_SECONDS,
                },
            },
        )
        raise TimeoutError(
            f"Retrieval timed out after {RETRIEVAL_TIMEOUT_SECONDS} seconds"
        ) from exc


def _is_global_metadata_query(query: str) -> bool:
    query_text = (query or "").lower()
    metadata_terms = (
        "how many literature",
        "all titles",
        "list papers",
        "reviewed papers",
        "literature survey",
    )
    return any(term in query_text for term in metadata_terms)


def _format_global_metadata_answer(workspace: str) -> str:
    workspace_index = DOCUMENT_INDEX.get(workspace, {})

    if not workspace_index:
        return "No document metadata available."

    def clean_entry_text(entry_text: str) -> str:
        return re.sub(
            r"^\s*(\[\d+\]|\d+[\.\)])\s+",
            "",
            entry_text,
        ).strip()

    blocks = []
    for document, metadata in workspace_index.items():
        literature_entries = metadata.get("literature_entries", [])
        entry_texts = [
            clean_entry_text(entry.get("raw", ""))
            for entry in literature_entries
            if clean_entry_text(entry.get("raw", ""))
        ]
        total_papers = len(entry_texts)

        lines = [
            f"Document: {document}",
            f"Total Literature Papers: {total_papers}",
            "",
        ]

        if entry_texts:
            lines.extend(
                f"{index}. {entry_text}"
                for index, entry_text in enumerate(entry_texts, start=1)
            )
        else:
            lines.append("1. No literature entries found.")

        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def expand_query(query):
    expansions = {
        "osho": "Rajneesh Bhagwan Shree Rajneesh",
        "real name": "birth name original name",
    }

    q = query.lower()

    for key, value in expansions.items():
        if key in q:
            query += " " + value

    return query


def _debug_retrieved_docs(docs):
    print("\n===== RETRIEVED DOCS =====")

    for i, doc in enumerate(docs):
        print(f"\nDOC {i + 1}")
        print(safe_console_text(get_document_metadata(doc)))
        print(safe_console_text(get_document_text(doc)[:1000]))

    print("\n==========================")


def _build_chunk_diagnostics(docs):
    diagnostics = []
    for index, doc in enumerate(docs, start=1):
        metadata = get_document_metadata(doc)
        diagnostics.append(
            {
                "rank": index,
                "source": metadata.get("source_file", metadata.get("source", "Unknown")),
                "page": metadata.get("page", "?"),
                "score": doc.get("similarity_score") if isinstance(doc, dict) else None,
                "distance": doc.get("distance") if isinstance(doc, dict) else None,
                "metadata": metadata,
                "preview": get_document_text(doc)[:300],
            }
        )
    return diagnostics


def _print_retrieval_diagnostics(
    workspace: str,
    query: str,
    request_id: str | None,
    docs,
    collection_count: int | None,
    stage: str,
) -> None:
    chunk_diagnostics = _build_chunk_diagnostics(docs)
    print("===== RAG RETRIEVAL DIAGNOSTICS =====")
    print(f"Request ID: {request_id}")
    print(f"Workspace: {workspace}")
    print(f"Stage: {stage}")
    print(f"Query: {query}")
    print(f"Vector collection count: {collection_count}")
    print(f"Retrieved chunk count: {len(docs)}")
    for chunk in chunk_diagnostics[:10]:
        print(f"Chunk {chunk['rank']}")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk['page']}")
        print(f"Score: {chunk['score']}")
        print(f"Distance: {chunk['distance']}")
        print(f"Metadata: {safe_console_text(chunk['metadata'])}")
        print(f"Preview: {safe_console_text(chunk['preview'])}")
    print("=====================================")

    logger.info(
        "RAG retrieval diagnostics",
        extra={
            "event": "rag_retrieval_diagnostics",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": query,
                "stage": stage,
                "collection_count": collection_count,
                "chunk_count": len(docs),
                "chunks": chunk_diagnostics,
            },
        },
    )


def answer_question(
    query,
    return_context=False,
    workspace_name: str | None = None,
    request_id: str | None = None,
):
    request_started_at = time.perf_counter()
    original_query = query

    if workspace_name is not None:
        WorkspaceManager.set_workspace(workspace_name)

    workspace = WorkspaceManager.get_workspace()
    print(f"Retrieving from workspace: {workspace}")

    if _is_global_metadata_query(query):
        answer = _format_global_metadata_answer(workspace)
        result = {
            "answer": answer,
            "sources": [],
        }
        if return_context:
            result["context"] = ""
            result["documents"] = []
        logger.info(
            "RAG answer completed",
            extra={
                "event": "rag_answer_complete",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                    "duration_ms": round((time.perf_counter() - request_started_at) * 1000),
                    "source_count": 0,
                    "used_global_metadata": True,
                },
            },
        )
        return result

    retriever = _get_retriever(workspace_name=workspace)
    collection_count = retriever.vector_store.collection.count()
    if collection_count == 0:
        logger.warning(
            "RAG retrieval workspace has empty vector collection",
            extra={
                "event": "rag_empty_collection",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                },
            },
        )
        print("===== RAG EMPTY COLLECTION =====")
        print(f"Request ID: {request_id}")
        print(f"Workspace: {workspace}")
        print(f"Query: {original_query}")
        print("Vector collection is empty.")
        print("================================")
    query = expand_query(original_query)
    top_k = 6
    retrieval_started_at = time.perf_counter()
    logger.info(
        "RAG retrieval started",
        extra={
            "event": "rag_retrieval_start",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": original_query,
                "top_k": top_k,
                "timeout_seconds": RETRIEVAL_TIMEOUT_SECONDS,
            },
        },
    )
    docs = _retrieve_with_timeout(retriever, query, top_k=top_k, request_id=request_id)
    _debug_retrieved_docs(docs)
    if len(docs) == 0:
        print("Warning: No docs found. Retrying with broader retrieval...")
        docs = _retrieve_with_timeout(retriever, query, top_k=top_k * 2, request_id=request_id)
        _debug_retrieved_docs(docs)
    raw_docs = docs
    retrieval_chunks = _build_chunk_diagnostics(docs)
    _print_retrieval_diagnostics(
        workspace,
        original_query,
        request_id,
        docs,
        collection_count,
        "raw_retrieval",
    )
    logger.info(
        "RAG retrieval completed",
        extra={
            "event": "rag_retrieval_end",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": original_query,
                "chunk_count": len(docs),
                "top_sources": retrieval_chunks[:3],
                "chunks": retrieval_chunks,
                "duration_ms": round((time.perf_counter() - retrieval_started_at) * 1000),
            },
        },
    )

    filter_diagnostics = get_relevance_filter_diagnostics(docs, original_query)
    logger.info(
        "RAG relevance filter diagnostics",
        extra={
            "event": "rag_filter_diagnostics",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": original_query,
                **filter_diagnostics,
            },
        },
    )
    print("===== RAG FILTER DIAGNOSTICS =====")
    print(f"Request ID: {request_id}")
    print(f"Workspace: {workspace}")
    print(f"Query keywords: {safe_console_text(filter_diagnostics['query_keywords'])}")
    print(f"Threshold: {filter_diagnostics['threshold']}")
    print(f"Input chunks: {filter_diagnostics['input_count']}")
    print(f"Passed chunks: {filter_diagnostics['passed_count']}")
    print(f"Failed chunks: {filter_diagnostics['failed_count']}")
    for chunk in filter_diagnostics["chunks"][:10]:
        print(f"Chunk {chunk['rank']} passed={chunk['passed']} overlap={chunk['overlap_ratio']}")
        print(f"Matched keywords: {safe_console_text(chunk['matched_keywords'])}")
        print(f"Source: {chunk['source']}")
        print(f"Preview: {safe_console_text(chunk['preview'])}")
    print("==================================")

    docs = filter_relevant_docs(docs, original_query)
    restored_docs = []
    filtered_ids = {
        doc.get("id")
        for doc in docs
        if isinstance(doc, dict) and doc.get("id")
    }
    filtered_texts = {get_document_text(doc) for doc in docs}
    for doc in raw_docs:
        doc_id = doc.get("id") if isinstance(doc, dict) else None
        already_present = (
            doc_id in filtered_ids
            if doc_id
            else get_document_text(doc) in filtered_texts
        )
        if already_present or not _chunk_has_query_evidence(original_query, doc):
            continue
        restored_docs.append(doc)

    if restored_docs:
        docs = restored_docs + docs
        logger.info(
            "RAG restored semantically grounded chunks after keyword filtering",
            extra={
                "event": "rag_filter_restored_evidence",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                    "restored_count": len(restored_docs),
                    "restored_chunks": _build_chunk_diagnostics(restored_docs),
                },
            },
        )
    _print_retrieval_diagnostics(
        workspace,
        original_query,
        request_id,
        docs,
        collection_count,
        "after_keyword_filter",
    )
    if len(docs) == 0:
        logger.warning(
            "RAG keyword filtering removed all retrieved chunks",
            extra={
                "event": "rag_filter_empty",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                    "collection_count": collection_count,
                },
            },
        )
    _log_retrieval_state(original_query, workspace, docs, request_id=request_id)

    sources = []
    for doc in docs:
        metadata = get_document_metadata(doc)
        source = metadata.get("source_file", metadata.get("source", "Unknown"))
        source_type = metadata.get("type", "pdf")
        page = metadata.get("page", "?")
        preview = get_document_text(doc)[:250]

        sources.append({
            "source": source,
            "page": page,
            "preview": preview,
            "metadata": metadata,
            "type": source_type,
        })
    sources = deduplicate_sources(sources)

    context, _ = _build_context(docs)
    if not context:
        logger.info(
            "RAG answer completed",
            extra={
                "event": "rag_answer_complete",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                    "duration_ms": round((time.perf_counter() - request_started_at) * 1000),
                    "source_count": len(sources),
                    "answer_type": "unsupported_no_context",
                },
            },
        )
        result = _unsupported_result(sources, return_context, docs=docs)
        return result

    _log_retrieval_state(original_query, workspace, docs, context, request_id=request_id)
    print(f"Context length: {len(context)} characters")

    context_grounding = _context_grounding_evaluation(original_query, context, docs)
    logger.info(
        "RAG semantic grounding diagnostics",
        extra={
            "event": "rag_semantic_grounding",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": original_query,
                **context_grounding,
            },
        },
    )
    print("===== RAG SEMANTIC GROUNDING =====")
    print(f"Request ID: {request_id}")
    print(f"Workspace: {workspace}")
    print(f"Passed: {context_grounding['passed']}")
    print(f"Reason: {context_grounding['reason']}")
    print(f"Retrieval confidence: {context_grounding['retrieval_confidence']}")
    print(f"Grounding confidence: {context_grounding['grounding_confidence']}")
    print(f"Matched terms: {safe_console_text(context_grounding['matched_terms'])}")
    print(f"Missing terms: {safe_console_text(context_grounding['missing_terms'])}")
    print(f"Term evidence: {safe_console_text(context_grounding['term_evidence'])}")
    print("==================================")
    if not context_grounding["passed"]:
        logger.info(
            "RAG answer blocked by semantic grounding validation",
            extra={
                "event": "rag_grounding_block",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                    "reason": context_grounding["reason"],
                    "missing_terms": context_grounding["missing_terms"],
                    "matched_terms": context_grounding["matched_terms"],
                    "retrieval_confidence": context_grounding["retrieval_confidence"],
                    "grounding_confidence": context_grounding["grounding_confidence"],
                    "retrieved_chunk_count": len(docs),
                    "collection_count": collection_count,
                },
            },
        )
        logger.info(
            "RAG answer completed",
            extra={
                "event": "rag_answer_complete",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                    "duration_ms": round((time.perf_counter() - request_started_at) * 1000),
                    "source_count": len(sources),
                    "answer_type": f"unsupported_{context_grounding['reason']}",
                },
            },
        )
        return _unsupported_result(sources, return_context, context, docs)

    confidence = _retrieval_confidence(docs)
    if not _has_sufficient_confidence(docs):
        logger.info(
            "RAG answer blocked because retrieval confidence was too low",
            extra={
                "event": "rag_grounding_block",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                    "confidence": confidence,
                    "min_confidence": MIN_RETRIEVAL_CONFIDENCE,
                    "retrieved_chunk_count": len(docs),
                    "collection_count": collection_count,
                },
            },
        )
        logger.info(
            "RAG answer completed",
            extra={
                "event": "rag_answer_complete",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                    "duration_ms": round((time.perf_counter() - request_started_at) * 1000),
                    "source_count": len(sources),
                    "answer_type": "unsupported_low_confidence",
                },
            },
        )
        return _unsupported_result(sources, return_context, context, docs)

    llm_started_at = time.perf_counter()
    logger.info(
        "RAG LLM generation started",
        extra={
            "event": "rag_llm_start",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": original_query,
                "context_length": len(context),
                "timeout_seconds": GROQ_REQUEST_TIMEOUT_SECONDS,
            },
        },
    )
    llm = _get_llm()
    answer = _invoke_with_retry(llm, _build_prompt(original_query, context))
    original_llm_answer = answer
    logger.info(
        "RAG LLM generation completed",
        extra={
            "event": "rag_llm_end",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": original_query,
                "answer_length": len(answer or ""),
                "original_answer": original_llm_answer,
                "duration_ms": round((time.perf_counter() - llm_started_at) * 1000),
            },
        },
    )
    fallback_override = {
        "triggered": False,
        "reason": None,
    }
    if _is_fallback_answer(answer) and context_grounding["passed"]:
        extractive_answer = _extract_grounded_answer_from_context(original_query, context)
        if extractive_answer:
            answer = extractive_answer
            fallback_override = {
                "triggered": True,
                "reason": "llm_returned_fallback_despite_grounded_context",
            }
        else:
            fallback_override = {
                "triggered": False,
                "reason": "no_extractive_context_sentence_found",
            }
    logger.info(
        "RAG fallback override diagnostics",
        extra={
            "event": "rag_fallback_override",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": original_query,
                "original_llm_answer": original_llm_answer,
                "final_candidate_answer": answer,
                "semantic_grounding_passed": context_grounding["passed"],
                "retrieval_confidence": confidence,
                "grounding_confidence": context_grounding["grounding_confidence"],
                **fallback_override,
            },
        },
    )
    answer = add_grounded_reinforcements(answer, context, original_query)
    answer_grounding = _answer_grounding_evaluation(answer, context)
    logger.info(
        "RAG answer grounding diagnostics",
        extra={
            "event": "rag_answer_grounding",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": original_query,
                "retrieval_confidence": confidence,
                **answer_grounding,
            },
        },
    )
    if not answer_grounding["passed"]:
        logger.info(
            "RAG answer blocked because final answer was not grounded in context",
            extra={
                "event": "rag_grounding_block",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                    "answer": answer,
                    "reason": answer_grounding["reason"],
                    "unsupported_terms": answer_grounding.get("unsupported_terms", []),
                    "retrieval_confidence": confidence,
                    "grounding_confidence": answer_grounding["grounding_confidence"],
                },
            },
        )
        logger.info(
            "RAG answer completed",
            extra={
                "event": "rag_answer_complete",
                "context": {
                    "request_id": request_id,
                    "workspace_name": workspace,
                    "query": original_query,
                    "duration_ms": round((time.perf_counter() - request_started_at) * 1000),
                    "source_count": len(sources),
                    "answer_type": "unsupported_ungrounded_answer",
                },
            },
        )
        return _unsupported_result(sources, return_context, context, docs)

    logger.info(
        "RAG answer completed",
        extra={
            "event": "rag_answer_complete",
            "context": {
                "request_id": request_id,
                "workspace_name": workspace,
                "query": original_query,
                "duration_ms": round((time.perf_counter() - request_started_at) * 1000),
                "source_count": len(sources),
                "answer_type": "grounded_answer",
                "fallback_override_triggered": fallback_override["triggered"],
                "fallback_override_reason": fallback_override["reason"],
            },
        },
    )

    if return_context:
        return {
            "answer": answer,
            "sources": sources,
            "context": context,
            "documents": docs,
        }
    return {
        "answer": answer,
        "sources": sources,
    }
