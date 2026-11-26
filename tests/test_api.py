"""FastAPI integration tests covering health, query modes, validation, fallbacks, errors, and metrics."""
from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.core.retrieval import QueryService, Retriever
from app.main import create_app


def _make_client(synthetic_index, **kwargs):
    app = create_app(index=synthetic_index, llm_mode="mock", **kwargs)
    return TestClient(app)


def test_health_endpoint(synthetic_index):
    with _make_client(synthetic_index) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["graph_index_available"] is True
        assert data["model_available"] is True
        assert data["llm_mode"] == "mock"
        assert data["version"] == "1.0.0"
        assert data["graph_stats"]["nodes"] > 0


def test_valid_baseline_query(synthetic_index):
    with _make_client(synthetic_index) as client:
        resp = client.post(
            "/query",
            json={"question": "In which country was the director of Film Alpha born?", "mode": "baseline"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "baseline"
        assert body["evidence_source"] == "vector"
        assert body["fallback_used"] is False
        assert body["seed_entities"] == []
        assert body["answer"] is None
        assert len(body["evidence"]) > 0
        assert body["retrieval_latency_ms"] >= 0
        assert body["total_latency_ms"] >= body["retrieval_latency_ms"]


def test_valid_graph_experimental_query(synthetic_index):
    with _make_client(synthetic_index) as client:
        resp = client.post(
            "/query",
            json={"question": "In which country was the director of Film Alpha born?", "mode": "graph_experimental"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "graph_experimental"
        assert body["evidence_source"] == "graph"
        assert body["fallback_used"] is False
        assert len(body["seed_entities"]) >= 1
        assert any(e["hop"] >= 1 for e in body["evidence"])


def test_valid_graph_production_query(synthetic_index):
    with _make_client(synthetic_index) as client:
        resp = client.post(
            "/query",
            json={"question": "Where was the competition held in which Brett McClure won a medal?", "mode": "graph_production"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "graph_production"
        assert body["linked"] is True
        assert body["fallback_used"] is False
        assert len(body["evidence"]) > 0


def test_invalid_retrieval_mode(synthetic_index):
    with _make_client(synthetic_index) as client:
        resp = client.post("/query", json={"question": "Who directed Film Alpha?", "mode": "invalid_mode"})
        assert resp.status_code == 400
        assert "Invalid mode" in resp.json()["detail"]


def test_empty_question(synthetic_index):
    with _make_client(synthetic_index) as client:
        resp = client.post("/query", json={"question": "", "mode": "graph_production"})
        assert resp.status_code == 400
        assert "empty" in resp.json()["detail"].lower()


def test_whitespace_only_question(synthetic_index):
    with _make_client(synthetic_index) as client:
        resp = client.post("/query", json={"question": "   \t\n  ", "mode": "baseline"})
        assert resp.status_code == 400
        assert "whitespace" in resp.json()["detail"].lower()


def test_excessively_long_question(synthetic_index):
    with _make_client(synthetic_index) as client:
        resp = client.post("/query", json={"question": "x" * 2001, "mode": "graph_production"})
        assert resp.status_code == 400
        assert "maximum" in resp.json()["detail"].lower()


def test_fallback_behavior_and_metrics_endpoint(synthetic_index):
    with _make_client(synthetic_index) as client:
        # Unlinked entity triggers fallback in graph_production
        r_prod = client.post(
            "/query",
            json={"question": "What is the airspeed velocity of Xyzzy?", "mode": "graph_production"},
        )
        assert r_prod.status_code == 200
        b_prod = r_prod.json()
        assert b_prod["fallback_used"] is True
        assert b_prod["evidence_source"] == "vector"
        assert len(b_prod["evidence"]) > 0

        # Also run baseline and graph_experimental to verify metrics aggregation
        client.post("/query", json={"question": "Who directed Film Alpha?", "mode": "baseline"})
        r_exp = client.post(
            "/query",
            json={"question": "What is the airspeed velocity of Xyzzy?", "mode": "graph_experimental"},
        )
        assert r_exp.status_code == 200
        assert r_exp.json()["fallback_used"] is False
        assert r_exp.json()["evidence"] == []

        m_resp = client.get("/metrics")
        assert m_resp.status_code == 200
        m = m_resp.json()
        assert m["total_queries"] == 3
        assert m["baseline_queries"] == 1
        assert m["graph_queries"] == 2
        assert m["fallback_count"] == 1
        assert m["fallback_rate"] == 0.5
        assert m["entity_linking_failure_rate"] == 1.0
        assert m["p50_latency_ms"] >= 0
        assert m["p95_latency_ms"] >= m["p50_latency_ms"]


def test_missing_graph_index_returns_503():
    def _missing():
        raise FileNotFoundError("index.pkl not found")

    app = create_app(index_loader=_missing, llm_mode="mock")
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["graph_index_available"] is False

        q = client.post("/query", json={"question": "Who directed Film Alpha?", "mode": "graph_production"})
        assert q.status_code == 503
        assert "index" in q.json()["detail"].lower()


def test_model_loading_failure_returns_503(synthetic_index):
    class FailingEmbedder:
        kind = "minilm"
        model = None

        def encode(self, texts):
            raise OSError("Simulated model loading failure")

    broken_idx = dict(synthetic_index)
    broken_idx["emb"] = FailingEmbedder()
    svc = QueryService(Retriever(broken_idx), llm=None, llm_mode="mock")
    app = create_app(service=svc, index=broken_idx)
    with TestClient(app) as client:
        resp = client.post("/query", json={"question": "Who directed Film Alpha?", "mode": "baseline"})
        assert resp.status_code == 503
        assert "model" in resp.json()["detail"].lower()


def test_retrieval_timeout_returns_504(synthetic_index):
    class SlowRetriever(Retriever):
        def baseline(self, q):
            time.sleep(0.25)
            return super().baseline(q)

    svc = QueryService(SlowRetriever(synthetic_index), llm=None, llm_mode="mock", retrieval_timeout_s=0.05)
    app = create_app(service=svc, index=synthetic_index)
    with TestClient(app) as client:
        resp = client.post("/query", json={"question": "Who directed Film Alpha?", "mode": "baseline"})
        assert resp.status_code == 504
        assert "timed out" in resp.json()["detail"].lower()


def test_internal_server_error_returns_500(synthetic_index):
    class ExplodingService(QueryService):
        def query(self, question, mode="graph_production", hops=None):
            raise KeyError("unexpected internal key failure")

    svc = ExplodingService(Retriever(synthetic_index), llm=None, llm_mode="mock")
    app = create_app(service=svc, index=synthetic_index)
    with TestClient(app) as client:
        resp = client.post("/query", json={"question": "Who directed Film Alpha?", "mode": "baseline"})
        assert resp.status_code == 500
        assert "Internal server error" in resp.json()["detail"]


def test_graph_exploration_endpoints(synthetic_index):
    with _make_client(synthetic_index) as client:
        gs = client.get("/graph/stats")
        assert gs.status_code == 200
        assert gs.json()["stats"]["nodes"] > 0

        sub = client.get("/graph/subgraph", params={"center": "Film Alpha", "hops": 1, "max_nodes": 20})
        assert sub.status_code == 200
        assert len(sub.json()["nodes"]) > 0

        path = client.get("/graph/path", params={"source": "Film Alpha", "target": "Mark Tulin"})
        assert path.status_code == 200
        assert path.json()["found"] is True
        assert path.json()["length"] == 1


def test_evaluation_summary_handles_empty_csvs(tmp_path, monkeypatch, synthetic_index):
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True)
    (res_dir / "stats_test.csv").write_text(
        "comparison,metric,n,mean_a,mean_b,test,note,p_raw\n"
        "baseline vs graph_fallback,faithfulness,5,0.8,0.9,Wilcoxon,,0.25\n",
        encoding="utf-8",
    )
    (res_dir / "main_test.csv").write_text("system,n,correctness\n", encoding="utf-8")
    (res_dir / "main_all.csv").write_text("system,n,correctness\nbaseline,3,0.667\n", encoding="utf-8")
    monkeypatch.setenv("GRAPHRAG_DIR", str(tmp_path))

    with _make_client(synthetic_index) as client:
        resp = client.get("/evaluation/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["evaluation_available"] is True
        assert len(data["stats_test"]) == 1
        assert data["stats_test"][0]["note"] is None
        assert data["main_test"] is None
        assert len(data["main_all"]) == 1
