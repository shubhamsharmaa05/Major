"""Knowledge graph construction, unpickling compatibility, and exploration tests."""
from __future__ import annotations

import pickle

from app.core.extraction import norm
from app.core.graph import KG, get_shortest_path, get_subgraph, load_index, search_nodes


def test_title_alias_and_canon(synthetic_index):
    kg: KG = synthetic_index["kg"]
    assert kg.canon("Brett McClure") == norm("Brett Dallas McClure")


def test_pronoun_resolution_to_paragraph_title(synthetic_index):
    kg: KG = synthetic_index["kg"]
    assert "mark tulin" in kg.sent_ents[("Mark Tulin", 1)]
    assert "goodwill games" in kg.sent_ents[("Goodwill Games", 1)]


def test_entity_linking_strategies(synthetic_index):
    kg: KG = synthetic_index["kg"]
    seeds = [s for s, _ in kg.link("Where was the competition held in which Brett McClure won a medal?")]
    assert norm("Brett Dallas McClure") in seeds


def test_subgraph_and_shortest_path(synthetic_index):
    kg: KG = synthetic_index["kg"]
    matches = search_nodes(kg, "film", limit=5)
    assert any(m["id"] == "film alpha" for m in matches)

    sub = get_subgraph(kg, center="Film Alpha", hops=1, max_nodes=10)
    node_ids = {n["id"] for n in sub["nodes"]}
    assert "film alpha" in node_ids
    assert "mark tulin" in node_ids

    path = get_shortest_path(kg, "Film Alpha", "Mark Tulin")
    assert path["found"] is True
    assert path["length"] == 1
    assert len(path["edges"][0]["evidence"]) >= 1


def test_compatible_unpickler_loads_legacy_main_module(tmp_path, synthetic_index):
    # Simulate index.pkl created when KG/Embedder lived in __main__
    pkl_path = tmp_path / "index.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(synthetic_index, f)
    loaded = load_index(pkl_path)
    assert loaded["kg"].stats() == synthetic_index["kg"].stats()
