"""Retrieval behavior, budget consistency, and evaluation metrics tests."""
from __future__ import annotations

import numpy as np

from app.core.evaluation import categorize, faithfulness, is_correct, mcnemar_exact, sfr, wilcoxon_p
from app.core.extraction import CFG, SYSTEMS
from app.core.retrieval import fit_budget


def test_hop_limits(synthetic_retriever, synthetic_items):
    u1 = {(u["title"], u["i"]) for u in synthetic_retriever.graph(synthetic_items[0]["question"], 1)["units"]}
    u2 = {(u["title"], u["i"]) for u in synthetic_retriever.graph(synthetic_items[0]["question"], 2)["units"]}
    assert ("Mark Tulin", 1) not in u1
    assert ("Mark Tulin", 1) in u2

    u9 = synthetic_retriever.graph(synthetic_items[0]["question"], 9)["units"]
    assert max(u["depth"] for u in u9) <= 3


def test_budget_consistency(synthetic_retriever, synthetic_items):
    for sys_name in SYSTEMS:
        units = synthetic_retriever.retrieve(sys_name, synthetic_items[0]["question"])["units"]
        total_words = sum(len(u["text"].split()) for u in units)
        assert total_words <= CFG["budget_words"] + 40


def test_fit_budget_keeps_at_least_first_unit():
    units = [{"text": "word " * 50}, {"text": "word " * 20}]
    fitted = fit_budget(units, budget=10)
    assert len(fitted) == 1


def test_evaluation_metrics_preserved():
    assert is_correct("The Anna Reed.", "Anna Reed")
    assert is_correct("No, they are not", "no")
    assert not is_correct("insufficient", "no")
    assert not is_correct("Bob Stone", "Anna Reed")
    assert mcnemar_exact(np.array([1, 1, 0]), np.array([1, 1, 0]))[2] == 1.0
    assert wilcoxon_p([1, 1], [1, 1]) == 1.0

    rec_abs = {"answer": "insufficient", "evidence": "none", "context": ""}
    assert faithfulness(rec_abs) == 1.0

    rec_ev = {"answer": "Mark Tulin", "evidence": "directed by Mark Tulin", "context": "It was directed by Mark Tulin."}
    assert faithfulness(rec_ev) == 1.0

    sent_rec, par_rec = sfr({"units": [["Film Alpha", 1, 1, "graph"]]}, {"supporting_facts": [["Film Alpha", 1], ["Mark Tulin", 1]]})
    assert sent_rec == 0.5
    assert par_rec == 0.5

    cat = categorize(
        {"correct": 0, "abstain": 0, "system": "graph_standalone", "linked": 0, "n_graph_units": 0, "sfr_sent": 0.0, "f1": 0.0},
        {},
    )
    assert cat == "entity_linking_failed"
