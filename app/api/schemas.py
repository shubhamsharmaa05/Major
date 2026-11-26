"""Pydantic schemas for FastAPI request validation and structured responses."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str
    mode: str = "graph_production"
    hops: int | None = None


class EvidenceItem(BaseModel):
    title: str
    sentence_id: int
    text: str
    hop: int
    source: str
    score: float | None = None
    entities: list[str] = Field(default_factory=list)


class GraphPathEdge(BaseModel):
    source: str
    target: str
    hop: int
    title: str
    sentence_id: int


class QueryResponse(BaseModel):
    question: str
    mode: str
    answer: str | None = None
    llm_mode: str = "mock"
    evidence: list[EvidenceItem]
    evidence_source: str
    hop_numbers: list[int]
    seed_entities: list[str]
    seeds: list[str]
    graph_paths: list[GraphPathEdge] = Field(default_factory=list)
    linked: bool
    n_graph_units: int
    fallback_used: bool
    fallback_reason: str | None = None
    retrieval_latency_ms: float
    total_latency_ms: float
    latency_ms: float
    error: str | None = None


class HealthResponse(BaseModel):
    status: str
    graph_index_available: bool
    model_available: bool
    embedder_kind: str | None = None
    llm_mode: str
    version: str
    index_error: str | None = None
    graph_stats: dict[str, Any] | None = None


class MetricsResponse(BaseModel):
    total_queries: int
    requests: int
    baseline_queries: int
    graph_queries: int
    graph_experimental_queries: int
    graph_production_queries: int
    fallback_count: int
    fallback_used: int
    fallback_rate: float
    linking_failed_count: int
    linking_failed: int
    entity_linking_failure_rate: float | None = None
    linking_failure_rate: float
    retrieval_errors: int
    llm_errors: int
    p50_latency_ms: float
    p95_latency_ms: float
    avg_latency_ms: float
    p50_ms: float
    p95_ms: float
