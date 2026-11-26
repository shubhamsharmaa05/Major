"""Shared pytest fixtures using synthetic HotpotQA items and offline TF-IDF embeddings (no API key needed)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("GRAPHRAG_SKIP_AUTOLOAD", "1")

from app.core.extraction import CFG, build_corpus, cos  # noqa: E402
from app.core.graph import KG  # noqa: E402
from app.core.retrieval import QueryService, Retriever  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402


class OfflineTfidfEmbedder:
    """Deterministic offline embedder matching Embedder(kind='tfidf') interface without network calls."""

    def __init__(self):
        self.kind = "tfidf"
        self.model = None
        self.vec = None

    def fit(self, texts):
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit(texts)

    def encode(self, texts):
        return self.vec.transform(texts)


def make_synthetic_items():
    def P(t, s):
        return [t, s]

    ctx = [
        P("Film Alpha", ["Film Alpha is a 1999 drama film.", "It was directed by Mark Tulin."]),
        P("Mark Tulin", ["Mark Tulin (born 1950) is a director.", "He was born in Norvale, Freedonia."]),
        P(
            "Brett Dallas McClure",
            ["Brett Dallas McClure (born 1970) is a gymnast.", "He won a medal at the 2001 Goodwill Games."],
        ),
        P(
            "Goodwill Games",
            ["The Goodwill Games were an international event.", "The competition was held in Queensland."],
        ),
        P("Anna Reed", ["Anna Reed (born 1960) is an author."]),
        P("Bob Stone", ["Bob Stone (born 1975) is a poet."]),
        P("Zed Corp", ["Zed Corp is a company based in Utopia.", "It makes widgets."]),
    ]
    mk = lambda i, q, a, ty, sf: dict(
        _id=i, question=q, answer=a, type=ty, level="hard", context=ctx, supporting_facts=sf
    )
    return [
        mk(
            "q1",
            "In which country was the director of Film Alpha born?",
            "Freedonia",
            "bridge",
            [["Film Alpha", 1], ["Mark Tulin", 1]],
        ),
        mk(
            "q2",
            "Who was born first, Anna Reed or Bob Stone?",
            "Anna Reed",
            "comparison",
            [["Anna Reed", 0], ["Bob Stone", 0]],
        ),
        mk(
            "q3",
            "Where was the competition held in which Brett McClure won a medal?",
            "Queensland",
            "bridge",
            [["Brett Dallas McClure", 1], ["Goodwill Games", 1]],
        ),
        mk(
            "q4",
            "Are Anna Reed and Bob Stone both authors?",
            "no",
            "comparison",
            [["Anna Reed", 0], ["Bob Stone", 0]],
        ),
    ]


def build_synthetic_index(items=None):
    items = items or make_synthetic_items()
    corpus = build_corpus(items)
    kg = KG(corpus, nlp=None)
    emb = OfflineTfidfEmbedder()
    par_titles = list(corpus)
    par_texts = [t + ". " + " ".join(corpus[t]) for t in par_titles]
    sent_keys = list(kg.sents)
    sent_texts = [f"{t}: {kg.sents[(t, i)]}" for t, i in sent_keys]
    emb.fit(par_texts + sent_texts)
    return dict(
        corpus=corpus,
        kg=kg,
        emb=emb,
        par_titles=par_titles,
        par_mat=emb.encode(par_texts),
        sent_keys=sent_keys,
        sent_mat=emb.encode(sent_texts),
    )


@pytest.fixture(scope="session")
def synthetic_items():
    return make_synthetic_items()


@pytest.fixture(scope="session")
def synthetic_index(synthetic_items):
    return build_synthetic_index(synthetic_items)


@pytest.fixture()
def synthetic_retriever(synthetic_index):
    return Retriever(synthetic_index)


@pytest.fixture()
def query_service(synthetic_retriever):
    return QueryService(synthetic_retriever, llm=None, llm_mode="mock")
