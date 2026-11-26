"""Edge-case tests for entity linking, missing entities, pronoun resolution, and empty retrieval."""
from __future__ import annotations

from app.core.extraction import build_corpus
from app.core.graph import KG, get_shortest_path
from app.core.retrieval import QueryService, Retriever
from tests.conftest import OfflineTfidfEmbedder


def test_missing_entities_experimental_vs_production(synthetic_retriever):
    q = "What is the airspeed velocity of Xyzzy?"
    exp = synthetic_retriever.graph(q, hops=2, fallback=False)
    assert exp["units"] == []
    assert exp["meta"]["linked"] is False
    assert exp["meta"]["fallback_used"] is False

    prod = synthetic_retriever.graph(q, hops=2, fallback=True)
    assert prod["meta"]["fallback_used"] is True
    assert len(prod["units"]) > 0
    assert all(u["src"] == "vector" for u in prod["units"])


def test_empty_retrieval_results_when_entity_has_no_sentences():
    corpus = build_corpus([
        {
            "_id": "e1",
            "question": "q",
            "answer": "a",
            "type": "bridge",
            "context": [["Empty Page", []], ["Other Page", ["Other Page is unrelated."]]],
            "supporting_facts": [["Other Page", 0]],
        }
    ])
    kg = KG(corpus, nlp=None)
    emb = OfflineTfidfEmbedder()
    par_titles = list(corpus)
    par_texts = [t + ". " + " ".join(corpus[t]) for t in par_titles]
    sent_keys = list(kg.sents)
    sent_texts = [f"{t}: {kg.sents[(t, i)]}" for t, i in sent_keys]
    emb.fit(par_texts + sent_texts)
    idx = dict(
        corpus=corpus,
        kg=kg,
        emb=emb,
        par_titles=par_titles,
        par_mat=emb.encode(par_texts),
        sent_keys=sent_keys,
        sent_mat=emb.encode(sent_texts),
    )
    retr = Retriever(idx)
    res = retr.graph("Tell me about Empty Page", hops=2, fallback=False)
    assert res["units"] == []
    assert res["meta"]["linked"] is False


def test_pronoun_implicit_subject_variations():
    corpus = {
        "Ada Lovelace": ["She wrote the first algorithm.", "Her work inspired computing."],
        "Analytical Engine": ["The machine was designed by Charles Babbage."],
    }
    kg = KG(corpus, nlp=None)
    assert "ada lovelace" in kg.sent_ents[("Ada Lovelace", 0)]
    assert "ada lovelace" in kg.sent_ents[("Ada Lovelace", 1)]
    assert "analytical engine" in kg.sent_ents[("Analytical Engine", 0)]


def test_shortest_path_missing_and_disconnected():
    corpus = {
        "Island One": ["Island One is isolated."],
        "Island Two": ["Island Two is separate."],
    }
    kg = KG(corpus, nlp=None)
    missing = get_shortest_path(kg, "Island One", "Nonexistent Entity")
    assert missing["found"] is False

    disconnected = get_shortest_path(kg, "Island One", "Island Two")
    assert disconnected["found"] is False
    assert "No path" in disconnected["reason"]


def test_query_service_rejects_invalid_hops(query_service):
    for bad_hops in (0, 4):
        try:
            query_service.query("Who directed Film Alpha?", mode="graph_production", hops=bad_hops)
            assert False, "Expected ValueError for out-of-range hops"
        except ValueError as exc:
            assert "hops" in str(exc)


def test_query_service_mock_mode_never_fabricates_answer(query_service):
    out = query_service.query("In which country was the director of Film Alpha born?", mode="graph_production")
    assert out["answer"] is None
    assert out["llm_mode"] == "mock"
    assert out["error"] is None
    assert len(out["evidence"]) > 0
