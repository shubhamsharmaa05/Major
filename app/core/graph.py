"""Knowledge graph construction, compatible pickle loading, and read-only exploration helpers.

Preserves the original KG class verbatim from graphrag_full.py.
"""
from __future__ import annotations

import difflib
import json
import pickle
import re
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

from app.core.extraction import (
    CFG,
    IMPLICIT,
    SPACY_LABELS,
    STOP,
    Embedder,
    build_corpus,
    cap_entities,
    clean_title,
    get_nlp,
    get_work_dir,
    log,
    norm,
)


# ----------------------------------------------------------------------------- knowledge graph
class KG:
    """Entity nodes; edges = co-mention in a sentence. Every edge/evidence keeps (title, sentence_id)."""

    def __init__(self, corpus, nlp=None):
        import networkx as nx
        self.sents, self.sent_ents = OrderedDict(), {}
        self.node_sents = defaultdict(list)
        self.display, self.alias = {}, {}
        for title in corpus:                                  # pass 1: canonical title nodes
            nb = norm(clean_title(title))
            self.alias[nb] = nb
            self.alias[norm(title)] = nb
            self.display[nb] = clean_title(title)
        for title in corpus:                                  # pass 2: aliases
            base = clean_title(title); nb = norm(base); toks = base.split()
            if len(toks) >= 3:
                self.alias.setdefault(norm(toks[0] + " " + toks[-1]), nb)   # "Brett McClure" -> "Brett Dallas McClure"
            if nb.startswith("the "):
                self.alias.setdefault(nb[4:], nb)
        keys, texts = [], []
        for title, sents in corpus.items():
            for i, s in enumerate(sents):
                keys.append((title, i)); texts.append(s.strip()); self.sents[(title, i)] = s.strip()
        spacy_ents = [[] for _ in texts]
        if nlp is not None:
            for j, doc in enumerate(nlp.pipe(texts, batch_size=256)):
                spacy_ents[j] = [e.text for e in doc.ents if e.label_ in SPACY_LABELS]
        self.G = nx.Graph()
        for j, (title, i) in enumerate(keys):
            text = texts[j]
            surf = cap_entities(text) + spacy_ents[j]
            nodes = []
            for sname in surf:
                c = self.canon(sname)
                if c and c not in STOP and c not in nodes:
                    nodes.append(c)
            tn = norm(clean_title(title))
            if (i == 0 or IMPLICIT.match(text)) and tn not in nodes:   # implicit subject -> paragraph title
                nodes.append(tn)
            nodes = nodes[:10]
            self.sent_ents[(title, i)] = nodes
            for n in nodes:
                self.node_sents[n].append((title, i))
                self.display.setdefault(n, n)
                self.G.add_node(n)
            for a in range(len(nodes)):
                for b in range(a + 1, len(nodes)):
                    if self.G.has_edge(nodes[a], nodes[b]):
                        self.G[nodes[a]][nodes[b]]["ev"].append((title, i))
                    else:
                        self.G.add_edge(nodes[a], nodes[b], ev=[(title, i)])
        self.tok_index = defaultdict(list)
        for n in self.node_sents:
            for t in n.split():
                if t not in STOP:
                    self.tok_index[t].append(n)

    def canon(self, name):
        n = norm(name)
        return self.alias.get(n, n)

    def resolve(self, span):
        n = self.alias.get(span, span)
        return n if n in self.node_sents else None

    def stats(self):
        G = self.G
        iso = sum(1 for n in G if G.degree(n) == 0)
        return dict(nodes=G.number_of_nodes(), edges=G.number_of_edges(), sentences=len(self.sents),
                    isolated_nodes=iso, isolated_frac=round(iso / max(1, G.number_of_nodes()), 3))

    def _fuzzy(self, m):
        mn = norm(m); mt = [t for t in mn.split() if t not in STOP]
        if not mt:
            return None
        cands = Counter()
        for t in mt:
            post = self.tok_index.get(t, [])
            if len(post) <= 300:
                for nd in post:
                    cands[nd] += 1
        best, bs = None, 0.0
        for nd, _ in cands.most_common(200):
            r = difflib.SequenceMatcher(None, mn, nd).ratio()
            sub = len(mt) >= 2 and set(mt) <= set(nd.split())
            s = max(r, 0.9 if sub else 0.0)
            if s > bs:
                best, bs = nd, s
        return best if bs >= CFG["fuzzy"] else None

    def link(self, q, max_seeds=4):
        """exact n-gram (n>=2) -> exact capitalised mention -> fuzzy. Returns list of (node, how)."""
        toks = norm(q).split(); covered = [False] * len(toks); seeds = []
        for n in range(min(8, len(toks)), 1, -1):
            for i in range(len(toks) - n + 1):
                span = toks[i:i + n]
                if any(covered[i:i + n]) or all(t in STOP for t in span):
                    continue
                node = self.resolve(" ".join(span))
                if node and node not in [s for s, _ in seeds]:
                    seeds.append((node, "exact")); covered[i:i + n] = [True] * n
        mentions = cap_entities(q) + re.findall(r'"([^"]+)"', q)
        for m in mentions:
            node = self.resolve(norm(m))
            how = "exact"
            if not node:
                node, how = self._fuzzy(m), "fuzzy"
            if node and node not in [s for s, _ in seeds]:
                seeds.append((node, how))
        return seeds[:max_seeds]


def build_index(items, use_spacy=True):
    corpus = build_corpus(items)
    nlp = get_nlp() if use_spacy else None
    log.info("building KG over %d paragraphs (spaCy=%s)", len(corpus), nlp is not None)
    kg = KG(corpus, nlp)
    emb = Embedder()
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
    return idx


def save_index(idx, path=None):
    work = get_work_dir()
    path = Path(path) if path else work / "index.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(idx, f)
    with open(work / "graph_stats.json", "w", encoding="utf-8") as f:
        json.dump(idx["kg"].stats() | dict(embedder=idx["emb"].kind), f, indent=1)


class _CompatibleIndexUnpickler(pickle.Unpickler):
    """Allow loading index.pkl pickled from __main__ (graphrag_full.py build) or module paths."""

    _CLASS_MAP = {
        "KG": KG,
        "Embedder": Embedder,
    }

    def find_class(self, module, name):
        if name in self._CLASS_MAP and module in (
            "__main__",
            "graphrag_full",
            "app.core.graph",
            "app.core.extraction",
        ):
            return self._CLASS_MAP[name]
        return super().find_class(module, name)


def load_index(path=None):
    work = get_work_dir()
    target = Path(path) if path else work / "index.pkl"
    with open(target, "rb") as f:
        return _CompatibleIndexUnpickler(f).load()


# ----------------------------------------------------------------------------- read-only exploration helpers
def resolve_node_id(kg: KG, query: str) -> str | None:
    """Resolve a user-supplied node label or canonical key to an existing node in kg.G."""
    if not query:
        return None
    if query in kg.G:
        return query
    cand = kg.canon(query)
    if cand in kg.G:
        return cand
    resolved = kg.resolve(norm(query))
    if resolved and resolved in kg.G:
        return resolved
    return None


def search_nodes(kg: KG, query: str, limit: int = 20) -> list[dict]:
    """Search real nodes in kg.G matching query substring, ranked by degree."""
    q = norm(query)
    matches = []
    for node in kg.G.nodes:
        disp = kg.display.get(node, node)
        if not q or q in node or q in disp.lower():
            matches.append((kg.G.degree(node), node, disp))
    matches.sort(key=lambda x: (-x[0], x[1]))
    return [
        {
            "id": node,
            "label": disp,
            "degree": deg,
            "sentence_count": len(kg.node_sents.get(node, [])),
        }
        for deg, node, disp in matches[:limit]
    ]


def get_subgraph(
    kg: KG,
    center: str | None = None,
    hops: int = 1,
    max_nodes: int = 60,
    seed_labels: list[str] | None = None,
) -> dict:
    """Extract a bounded, real subgraph around a center node, seed entities, or highest-degree hub."""
    import networkx as nx

    hops = max(1, min(3, hops))
    max_nodes = max(5, min(200, max_nodes))
    G = kg.G
    if G.number_of_nodes() == 0:
        return {"center": None, "nodes": [], "edges": [], "seed_ids": [], "truncated": False}

    seed_ids: list[str] = []
    for s in seed_labels or []:
        nid = resolve_node_id(kg, s)
        if nid and nid not in seed_ids:
            seed_ids.append(nid)

    center_id = resolve_node_id(kg, center) if center else None
    if center_id is None:
        if seed_ids:
            center_id = seed_ids[0]
        else:
            center_id = max(G.nodes, key=lambda n: G.degree(n))

    selected = []
    seen = set()
    frontier = [center_id] + [s for s in seed_ids if s != center_id]
    for n in frontier:
        if n in G and n not in seen and len(selected) < max_nodes:
            selected.append(n)
            seen.add(n)

    layer = list(selected)
    for _ in range(hops):
        next_layer = []
        # Sort neighbors by degree descending for deterministic, informative subgraphs
        candidates = []
        for u in layer:
            for v in G.neighbors(u):
                if v not in seen:
                    candidates.append((G.degree(v), v))
        candidates.sort(key=lambda x: (-x[0], x[1]))
        for _, v in candidates:
            if v not in seen:
                if len(selected) >= max_nodes:
                    break
                selected.append(v)
                seen.add(v)
                next_layer.append(v)
        layer = next_layer
        if len(selected) >= max_nodes:
            break

    sub = G.subgraph(selected)
    nodes = [
        {
            "id": n,
            "label": kg.display.get(n, n),
            "degree": G.degree(n),
            "subgraph_degree": sub.degree(n),
            "is_center": n == center_id,
            "is_seed": n in seed_ids,
            "sample_sentences": [
                {"title": t, "sentence_id": sid, "text": kg.sents.get((t, sid), "")}
                for t, sid in kg.node_sents.get(n, [])[:5]
            ],
        }
        for n in sub.nodes
    ]
    edges = []
    for u, v, data in sub.edges(data=True):
        ev = data.get("ev", [])
        edges.append(
            {
                "source": u,
                "target": v,
                "source_label": kg.display.get(u, u),
                "target_label": kg.display.get(v, v),
                "weight": len(ev),
                "evidence": [
                    {"title": t, "sentence_id": sid, "text": kg.sents.get((t, sid), "")}
                    for t, sid in ev[:3]
                ],
            }
        )
    return {
        "center": center_id,
        "center_label": kg.display.get(center_id, center_id),
        "nodes": nodes,
        "edges": edges,
        "seed_ids": seed_ids,
        "truncated": len(selected) >= max_nodes,
    }


def get_shortest_path(kg: KG, source: str, target: str) -> dict:
    """Compute shortest path between two real nodes in kg.G with connecting sentence evidence."""
    import networkx as nx

    src = resolve_node_id(kg, source)
    dst = resolve_node_id(kg, target)
    if not src or not dst:
        return {"found": False, "reason": "One or both entities were not found in the knowledge graph.", "nodes": [], "edges": []}
    try:
        path = nx.shortest_path(kg.G, src, dst)
    except nx.NetworkXNoPath:
        return {
            "found": False,
            "reason": f"No path connects '{kg.display.get(src, src)}' and '{kg.display.get(dst, dst)}' in the graph.",
            "nodes": [],
            "edges": [],
        }
    path_edges = []
    for a, b in zip(path, path[1:]):
        ev = kg.G[a][b].get("ev", [])
        path_edges.append(
            {
                "source": a,
                "target": b,
                "source_label": kg.display.get(a, a),
                "target_label": kg.display.get(b, b),
                "evidence": [
                    {"title": t, "sentence_id": sid, "text": kg.sents.get((t, sid), "")}
                    for t, sid in ev[:3]
                ],
            }
        )
    return {
        "found": True,
        "length": len(path) - 1,
        "nodes": [{"id": n, "label": kg.display.get(n, n)} for n in path],
        "edges": path_edges,
    }
