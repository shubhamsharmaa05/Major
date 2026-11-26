"""FastAPI routes for health, RAG query execution, live metrics, graph exploration, and evaluation."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from app import __version__
from app.api.schemas import HealthResponse, MetricsResponse, QueryRequest, QueryResponse
from app.core.evaluation import load_research_artifacts
from app.core.extraction import load_items, log
from app.core.graph import get_shortest_path, get_subgraph, search_nodes
from app.core.retrieval import RetrievalTimeoutError

router = APIRouter()


def _get_state(request: Request):
    return request.app.state.platform


@router.get("/")
def root(request: Request):
    state = _get_state(request)
    return {
        "name": "GraphRAG vs Vector RAG Platform API",
        "version": __version__,
        "status": "ok" if state.service is not None else "degraded",
        "llm_mode": state.llm_mode,
        "endpoints": {
            "health": "/health",
            "query": "/query",
            "metrics": "/metrics",
            "docs": "/docs",
            "graph_stats": "/graph/stats",
            "graph_subgraph": "/graph/subgraph",
            "graph_path": "/graph/path",
            "evaluation_summary": "/evaluation/summary",
        },
    }


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    state = _get_state(request)
    idx_ok = state.index is not None and state.service is not None
    emb = state.index.get("emb") if isinstance(state.index, dict) else None
    emb_kind = getattr(emb, "kind", None) if emb is not None else None
    model_ok = bool(
        idx_ok
        and emb is not None
        and (
            (emb_kind == "tfidf" and getattr(emb, "vec", None) is not None)
            or (emb_kind == "minilm")
        )
        and state.model_error is None
    )
    graph_stats = None
    if idx_ok and "kg" in state.index:
        try:
            graph_stats = state.index["kg"].stats() | {"embedder": emb_kind}
        except Exception:
            graph_stats = None
    status = "ok" if (idx_ok and model_ok) else "degraded"
    return HealthResponse(
        status=status,
        graph_index_available=idx_ok,
        model_available=model_ok,
        embedder_kind=emb_kind,
        llm_mode=state.llm_mode,
        version=__version__,
        index_error=state.index_error or state.model_error,
        graph_stats=graph_stats,
    )


@router.post("/query", response_model=QueryResponse)
def query_rag(body: QueryRequest, request: Request):
    state = _get_state(request)

    # Validate inputs before index check so bad client requests always return 400
    if body.mode not in ("baseline", "graph_experimental", "graph_production"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode '{body.mode}'. Must be one of: baseline, graph_experimental, graph_production.",
        )
    if not isinstance(body.question, str) or not body.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty or whitespace-only.")
    if len(body.question) > 2000:
        raise HTTPException(status_code=400, detail="Question exceeds maximum allowed length of 2000 characters.")
    if body.hops is not None and not (1 <= body.hops <= 3):
        raise HTTPException(status_code=400, detail="hops must be between 1 and 3.")

    if state.service is None:
        raise HTTPException(
            status_code=503,
            detail=state.index_error or "Graph index is missing or not loaded. Run `python graphrag_full.py build` first.",
        )

    try:
        result = state.service.query(body.question, body.mode, body.hops)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RetrievalTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc))
    except (OSError, ImportError, RuntimeError) as exc:
        # Surface model loading or runtime dependency failures as 503
        msg = str(exc)
        if "model" in msg.lower() or "sentence" in msg.lower() or isinstance(exc, ImportError):
            state.model_error = msg
            raise HTTPException(status_code=503, detail=f"Model loading failure: {msg}")
        log.exception("Internal runtime error during /query")
        raise HTTPException(status_code=500, detail=f"Internal server error: {type(exc).__name__}")
    except Exception as exc:
        log.exception("Unhandled error during /query")
        raise HTTPException(status_code=500, detail=f"Internal server error: {type(exc).__name__}")

    state.record_history(
        {
            "question": result["question"],
            "mode": result["mode"],
            "total_latency_ms": result["total_latency_ms"],
            "retrieval_latency_ms": result["retrieval_latency_ms"],
            "fallback_used": result["fallback_used"],
            "linked": result["linked"],
            "evidence_source": result["evidence_source"],
        }
    )
    return result


@router.get("/metrics", response_model=MetricsResponse)
def metrics(request: Request):
    state = _get_state(request)
    if state.service is None:
        return MetricsResponse(
            total_queries=0,
            requests=0,
            baseline_queries=0,
            graph_queries=0,
            graph_experimental_queries=0,
            graph_production_queries=0,
            fallback_count=0,
            fallback_used=0,
            fallback_rate=0.0,
            linking_failed_count=0,
            linking_failed=0,
            entity_linking_failure_rate=None,
            linking_failure_rate=0.0,
            retrieval_errors=0,
            llm_errors=0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            avg_latency_ms=0.0,
            p50_ms=0.0,
            p95_ms=0.0,
        )
    return state.service.metrics()


@router.get("/metrics/history")
def metrics_history(request: Request, limit: int = Query(default=100, ge=1, le=500)):
    state = _get_state(request)
    return {"items": state.history[-limit:]}


@router.get("/dataset/questions")
def dataset_questions(limit: int = Query(default=200, ge=1, le=500)):
    try:
        items = load_items()
    except FileNotFoundError:
        return {"available": False, "questions": []}
    out = [
        {
            "id": it.get("_id", f"q{i}"),
            "question": it["question"],
            "type": it.get("type"),
            "answer": it.get("answer"),
        }
        for i, it in enumerate(items[:limit])
    ]
    return {"available": True, "total": len(items), "questions": out}


@router.get("/graph/stats")
def graph_stats(request: Request):
    state = _get_state(request)
    if state.index is None or "kg" not in state.index:
        raise HTTPException(status_code=503, detail=state.index_error or "Graph index is not loaded.")
    kg = state.index["kg"]
    emb = state.index.get("emb")
    stats = kg.stats() | {"embedder": getattr(emb, "kind", None)}
    top_nodes = search_nodes(kg, "", limit=15)
    return {"stats": stats, "top_nodes": top_nodes}


@router.get("/graph/search")
def graph_search(request: Request, q: str = "", limit: int = Query(default=20, ge=1, le=100)):
    state = _get_state(request)
    if state.index is None or "kg" not in state.index:
        raise HTTPException(status_code=503, detail=state.index_error or "Graph index is not loaded.")
    return {"results": search_nodes(state.index["kg"], q, limit=limit)}


@router.get("/graph/subgraph")
def graph_subgraph(
    request: Request,
    center: str | None = None,
    hops: int = Query(default=1, ge=1, le=3),
    max_nodes: int = Query(default=60, ge=5, le=200),
    seeds: str | None = None,
):
    state = _get_state(request)
    if state.index is None or "kg" not in state.index:
        raise HTTPException(status_code=503, detail=state.index_error or "Graph index is not loaded.")
    seed_list = [s.strip() for s in seeds.split(",") if s.strip()] if seeds else None
    return get_subgraph(state.index["kg"], center=center, hops=hops, max_nodes=max_nodes, seed_labels=seed_list)


@router.get("/graph/path")
def graph_shortest_path(request: Request, source: str, target: str):
    state = _get_state(request)
    if state.index is None or "kg" not in state.index:
        raise HTTPException(status_code=503, detail=state.index_error or "Graph index is not loaded.")
    if not source.strip() or not target.strip():
        raise HTTPException(status_code=400, detail="Both source and target entity names are required.")
    return get_shortest_path(state.index["kg"], source, target)


@router.get("/evaluation/summary")
def evaluation_summary():
    return load_research_artifacts()
