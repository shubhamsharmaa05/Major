"""Text normalization, entity extraction, dataset loading, and embeddings.

Preserves original CFG, text utilities, data loaders, and Embedder from graphrag_full.py.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import unicodedata
from collections import OrderedDict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

log = logging.getLogger("graphrag")

WORK = Path(os.environ.get("GRAPHRAG_DIR", "graphrag_work"))
DATA = os.environ.get("HOTPOT_JSON", "hotpot_dev_distractor_v1.json")
SEED = 42
CFG = dict(
    n_bridge=100,
    n_comp=100,
    dev_n=20,            # first 20 questions = dev/pilot (tune here). Final numbers are on the other 180.
    topk_par=5,          # baseline: top-k paragraphs
    budget_words=450,    # SAME context budget for every system
    hops=2,
    per_hop=4,
    neigh_cap=15,
    min_units=2,         # graph_fallback: fewer graph sentences than this -> add vector paragraphs
    fuzzy=0.88,
    emb_model="sentence-transformers/all-MiniLM-L6-v2",
)
SYSTEMS = ["baseline", "graph_standalone", "graph_fallback"]

# ----------------------------------------------------------------------------- text utils
STOP = set(
    "a an the of and or in on at to for with by from is was were are be been his her its their he she it they "
    "this that these those which who whom whose what when where why how as than then also both either neither "
    "did does do has have had many much".split()
)
FIRST_STOP = STOP | set("after before during while since however although there one born".split())
CAP = re.compile(r"\b[A-Z][\w'’.-]*(?:\s+(?:(?:of|the|de|la|von|van|der|del|for)\s+)?[A-Z][\w'’.-]*)*")
IMPLICIT = re.compile(r"^(?:He|She|It|They|His|Her|Their|Its|This|That|These|Those|The\s+[a-z][\w-]*)\b")
SPACY_LABELS = {"PERSON", "ORG", "GPE", "LOC", "FAC", "EVENT", "WORK_OF_ART", "NORP", "PRODUCT", "LAW"}


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def norm_ans(s):
    return " ".join(t for t in norm(s).split() if t not in ("a", "an", "the"))


def clean_title(t):
    return re.sub(r"\s*\(.*?\)", "", t).strip()


def cap_entities(text):
    out = []
    for m in CAP.finditer(text):
        s = m.group(0).rstrip(".'’-")
        toks = s.split()
        n_orig = len(toks)
        while toks and toks[0].lower() in FIRST_STOP:
            toks.pop(0)
        if not toks or (n_orig == 1 and m.start() == 0):
            continue
        s = re.sub(r"(?:'s|’s)$", "", " ".join(toks))
        if len(toks) == 1 and (len(s) < 3 or s.lower() in STOP):
            continue
        out.append(s)
    return out


def get_nlp():
    if os.environ.get("GRAPHRAG_NO_SPACY"):
        return None
    try:
        import spacy
        return spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "attribute_ruler"])
    except Exception:
        return None


# ----------------------------------------------------------------------------- data
def get_work_dir() -> Path:
    """Resolve current work directory dynamically from GRAPHRAG_DIR or default WORK."""
    return Path(os.environ.get("GRAPHRAG_DIR", str(WORK)))


def load_items():
    work = get_work_dir()
    ws = work / "working_set.json"
    if ws.exists():
        log.info("using %s", ws)
        with open(ws, encoding="utf-8") as f:
            return json.load(f)
    log.warning(
        "working_set.json not found in %s -> sampling fresh with seed %d. "
        "If you already have your original 200, copy it there first.",
        work,
        SEED,
    )
    data_path = os.environ.get("HOTPOT_JSON", DATA)
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    rng = random.Random(SEED)
    br = rng.sample([d for d in data if d["type"] == "bridge"], CFG["n_bridge"])
    co = rng.sample([d for d in data if d["type"] == "comparison"], CFG["n_comp"])
    items = [x for pair in zip(br, co) for x in pair]       # interleaved -> dev split is balanced
    work.mkdir(parents=True, exist_ok=True)
    with open(ws, "w", encoding="utf-8") as f:
        json.dump(items, f)
    return items


def build_corpus(items):
    corpus = OrderedDict()
    for it in items:
        for title, sents in it["context"]:
            corpus.setdefault(title, list(sents))
    return corpus


# ----------------------------------------------------------------------------- embeddings
class Embedder:
    def __init__(self):
        self.kind, self.model, self.vec = None, None, None
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(CFG["emb_model"])
            self.kind = "minilm"
        except Exception as e:
            log.warning("sentence-transformers unavailable (%s) -> TF-IDF fallback", type(e).__name__)
            self.kind = "tfidf"

    def __getstate__(self):
        d = dict(self.__dict__)
        d["model"] = None
        return d

    def fit(self, texts):
        if self.kind == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit(texts)

    def encode(self, texts):
        if self.kind == "tfidf":
            return self.vec.transform(texts)
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(CFG["emb_model"])
        return self.model.encode(list(texts), normalize_embeddings=True, batch_size=64, show_progress_bar=False)


def cos(q, M):
    r = M @ q.T
    return np.asarray(r.todense()).ravel() if sp.issparse(r) else np.asarray(r).ravel()
