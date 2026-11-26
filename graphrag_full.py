#!/usr/bin/env python3
"""
GraphRAG vs Vector RAG on HotpotQA -- single-file pipeline.

Install (Colab):  pip install -q sentence-transformers networkx scikit-learn scipy pandas requests
                  pip install -q spacy && python -m spacy download en_core_web_sm      (optional, better NER)
                  pip install -q fastapi uvicorn streamlit                             (only for API / dashboard)

Typical use:
    export GEMINI_API_KEY=...            # Colab: from google.colab import userdata; os.environ[...] = userdata.get(...)
    export GRAPHRAG_DIR=/content/drive/MyDrive/graphrag_work   # persists across Colab resets
    python graphrag_full.py selftest     # no data / no API needed
    python graphrag_full.py all --llm gemini
Commands: build run metrics stats ablation errors human-sheet human-kappa report serve dashboard selftest all
"""
import os, sys, re, json, time, math, random, pickle, argparse, csv, difflib, logging, unicodedata, tempfile, unittest
from collections import defaultdict, Counter, OrderedDict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

log = logging.getLogger("graphrag")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

WORK = Path(os.environ.get("GRAPHRAG_DIR", "graphrag_work"))
DATA = os.environ.get("HOTPOT_JSON", "hotpot_dev_distractor_v1.json")
SEED = 42
CFG = dict(
    n_bridge=100, n_comp=100,
    dev_n=20,            # first 20 questions = dev/pilot (tune here). Final numbers are on the other 180.
    topk_par=5,          # baseline: top-k paragraphs
    budget_words=450,    # SAME context budget for every system
    hops=2, per_hop=4, neigh_cap=15,
    min_units=2,         # graph_fallback: fewer graph sentences than this -> add vector paragraphs
    fuzzy=0.88,
    emb_model="sentence-transformers/all-MiniLM-L6-v2",
)
SYSTEMS = ["baseline", "graph_standalone", "graph_fallback"]

# ----------------------------------------------------------------------------- text utils
STOP = set("a an the of and or in on at to for with by from is was were are be been his her its their he she it they "
           "this that these those which who whom whose what when where why how as than then also both either neither "
           "did does do has have had many much".split())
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
def load_items():
    ws = WORK / "working_set.json"
    if ws.exists():
        log.info("using %s", ws)
        return json.load(open(ws))
    log.warning("working_set.json not found in %s -> sampling fresh with seed %d. "
                "If you already have your original 200, copy it there first.", WORK, SEED)
    data = json.load(open(DATA))
    rng = random.Random(SEED)
    br = rng.sample([d for d in data if d["type"] == "bridge"], CFG["n_bridge"])
    co = rng.sample([d for d in data if d["type"] == "comparison"], CFG["n_comp"])
    items = [x for pair in zip(br, co) for x in pair]       # interleaved -> dev split is balanced
    WORK.mkdir(parents=True, exist_ok=True)
    json.dump(items, open(ws, "w"))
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


# ----------------------------------------------------------------------------- retrieval
def fit_budget(units, budget):
    out, used = [], 0
    for u in units:
        w = len(u["text"].split())
        if out and used + w > budget:
            break
        out.append(u); used += w
    return out


class Retriever:
    def __init__(self, idx):
        self.corpus, self.kg, self.emb = idx["corpus"], idx["kg"], idx["emb"]
        self.par_titles, self.par_mat = idx["par_titles"], idx["par_mat"]
        self.sent_keys, self.sent_mat = idx["sent_keys"], idx["sent_mat"]
        self.row = {k: i for i, k in enumerate(self.sent_keys)}

    def baseline(self, q):
        qv = self.emb.encode([q]); sims = cos(qv, self.par_mat)
        top = np.argsort(-sims)[:CFG["topk_par"]]
        units = []
        for r in top:
            t = self.par_titles[r]
            for i, s in enumerate(self.corpus[t]):
                units.append(dict(title=t, i=i, text=s.strip(), depth=0, src="vector"))
        units = fit_budget(units, CFG["budget_words"])
        return dict(units=units, meta=dict(seeds=[], linked=False, n_graph_units=0, fallback_used=False))

    def graph_units(self, q, hops):
        kg = self.kg
        seeds = kg.link(q)
        if not seeds:
            return [], []
        qv = self.emb.encode([q])
        seed_nodes = [s for s, _ in seeds]
        frontier, seen_nodes, seen_s, out = list(seed_nodes), set(seed_nodes), set(), []
        for depth in range(1, hops + 1):
            cand = {k for n in frontier for k in kg.node_sents[n]} - seen_s
            if not cand:
                break
            cand = list(cand); rows = [self.row[k] for k in cand]
            sims = cos(qv, self.sent_mat[rows])
            score = {k: float(sims[j]) + 0.1 * sum(1 for e in kg.sent_ents[k] if e in seed_nodes)
                     for j, k in enumerate(cand)}
            keep = set()
            if depth == 1:                                   # coverage: every seed contributes (comparison Qs)
                for sn in seed_nodes:
                    mine = sorted([k for k in cand if sn in kg.sent_ents[k]], key=lambda k: -score[k])[:2]
                    keep.update(mine)
            keep.update(sorted(cand, key=lambda k: -score[k])[:CFG["per_hop"]])
            kept = sorted(keep, key=lambda k: -score[k])
            for k in kept:
                out.append(dict(title=k[0], i=k[1], text=kg.sents[k], depth=depth, src="graph", score=score[k]))
            seen_s.update(cand)
            ent_score = {}
            for k in kept:
                for e in kg.sent_ents[k]:
                    if e not in seen_nodes:
                        ent_score[e] = max(ent_score.get(e, -9), score[k])
            frontier = [e for e, _ in sorted(ent_score.items(), key=lambda x: -x[1])[:CFG["neigh_cap"]]]
            seen_nodes.update(frontier)
        out.sort(key=lambda u: (u["depth"], -u["score"]))
        return out, [kg.display.get(s, s) for s in seed_nodes]

    def graph(self, q, hops=None, fallback=False):
        hops = max(1, min(3, hops or CFG["hops"]))
        gu, seeds = self.graph_units(q, hops)
        fb = False
        units = list(gu)
        if fallback and len(gu) < CFG["min_units"]:
            fb = True
            have = {(u["title"], u["i"]) for u in units}
            units += [u for u in self.baseline(q)["units"] if (u["title"], u["i"]) not in have]
        units = fit_budget(units, CFG["budget_words"])
        return dict(units=units, meta=dict(seeds=seeds, linked=bool(seeds), n_graph_units=len(gu), fallback_used=fb))

    def retrieve(self, system, q, hops=None):
        if system == "baseline":
            return self.baseline(q)
        return self.graph(q, hops, fallback=(system == "graph_fallback"))


def build_index(items, use_spacy=True):
    corpus = build_corpus(items)
    nlp = get_nlp() if use_spacy else None
    log.info("building KG over %d paragraphs (spaCy=%s)", len(corpus), nlp is not None)
    kg = KG(corpus, nlp)
    emb = Embedder()
    par_titles = list(corpus)
    par_texts = [t + ". " + " ".join(corpus[t]) for t in par_titles]
    sent_keys = list(kg.sents)
    sent_texts = [f"{t}: {kg.sents[(t, i)]}" for t, i in sent_keys]       # title prefix resolves "The competition ..."
    emb.fit(par_texts + sent_texts)
    idx = dict(corpus=corpus, kg=kg, emb=emb, par_titles=par_titles, par_mat=emb.encode(par_texts),
               sent_keys=sent_keys, sent_mat=emb.encode(sent_texts))
    return idx


def save_index(idx, path=None):
    path = path or WORK / "index.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(idx, open(path, "wb"))
    json.dump(idx["kg"].stats() | dict(embedder=idx["emb"].kind), open(WORK / "graph_stats.json", "w"), indent=1)


def load_index(path=None):
    return pickle.load(open(path or WORK / "index.pkl", "rb"))


# ----------------------------------------------------------------------------- prompt / LLMs
def build_prompt(q, units):
    ctx = "\n".join(f"[{u['title']} #{u['i']}] {u['text']}" for u in units) or "(empty)"
    return ("You are a QA system. Answer the question using ONLY the context.\n"
            f"Context:\n{ctx}\n\nQuestion: {q}\n\n"
            "Reply in exactly this format:\n"
            "ANSWER: <shortest possible answer: entity, number, date, or yes/no>\n"
            "EVIDENCE: <copy the exact phrase(s) from the context that support the answer>\n"
            "If the context does not contain enough information, reply:\nANSWER: insufficient\nEVIDENCE: none\n")


def parse_output(text):
    a = re.search(r"ANSWER:\s*(.*)", text or "", re.I)
    e = re.search(r"EVIDENCE:\s*(.*)", text or "", re.I | re.S)
    return (a.group(1).strip() if a else (text or "").strip().split("\n")[0]), (e.group(1).strip() if e else "")


class QuotaExhausted(Exception):
    pass


class LLM:
    name = "base"

    def generate(self, prompt, meta=None):
        raise NotImplementedError


class Gemini(LLM):
    def __init__(self, model=None, rpm=10, max_retries=8):
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.key = os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise RuntimeError("Set GEMINI_API_KEY (Colab: userdata.get). Never hard-code it.")
        self.min_gap, self.max_retries, self._last = 60.0 / rpm, max_retries, 0.0
        self.name = "gemini_" + self.model

    def generate(self, prompt, meta=None):
        import requests
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": 512}}
        for attempt in range(self.max_retries):
            wait = self.min_gap - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = requests.post(url, json=body, headers={"x-goog-api-key": self.key}, timeout=60)
            except requests.RequestException as e:
                log.warning("network error %s (attempt %d)", type(e).__name__, attempt + 1)
                time.sleep(min(60, 2 ** attempt + random.random())); continue
            if r.status_code == 200:
                try:
                    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
                except (KeyError, IndexError):
                    return "ANSWER: insufficient\nEVIDENCE: none"       # blocked/empty candidate
            if r.status_code in (429, 500, 502, 503, 504):
                if r.status_code == 429 and "per day" in r.text.lower():
                    raise QuotaExhausted(r.text[:200])
                d = min(60, 2 ** attempt + random.random() * 2)
                log.warning("HTTP %d, backoff %.1fs (attempt %d/%d)", r.status_code, d, attempt + 1, self.max_retries)
                time.sleep(d); continue
            raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:200]}")
        raise RuntimeError("Gemini: retries exhausted")


class HFLocal(LLM):
    def __init__(self, model=None):
        from transformers import pipeline
        self.model = model or "Qwen/Qwen2.5-3B-Instruct"
        self.pipe = pipeline("text-generation", model=self.model, device_map="auto", torch_dtype="auto")
        self.name = "hf_" + self.model.split("/")[-1]

    def generate(self, prompt, meta=None):
        out = self.pipe([{"role": "user", "content": prompt}], max_new_tokens=128, do_sample=False)
        return out[0]["generated_text"][-1]["content"]


class Mock(LLM):
    """Oracle used ONLY by selftest: answers correctly iff all gold sentences are in the context."""
    name = "mock"

    def generate(self, prompt, meta=None):
        gold = {(t, i) for t, i in meta["item"]["supporting_facts"]}
        got = {(u["title"], u["i"]) for u in meta["units"]}
        if gold <= got and meta["units"]:
            return f"ANSWER: {meta['item']['answer']}\nEVIDENCE: {meta['units'][0]['text']}"
        return "ANSWER: insufficient\nEVIDENCE: none"


def make_llm(args):
    kind = getattr(args, "llm", "gemini")
    if kind == "mock":
        return Mock()
    if kind == "hf":
        return HFLocal(getattr(args, "model", None))
    return Gemini(getattr(args, "model", None), rpm=getattr(args, "rpm", 10))


# ----------------------------------------------------------------------------- run (cached)
def cache_path(tag):
    return WORK / "cache" / f"answers_{re.sub(r'[^A-Za-z0-9_.-]', '_', tag)}.jsonl"


def load_records(tag):
    p, recs = cache_path(tag), {}
    if p.exists():
        for line in open(p):
            r = json.loads(line); recs[r["key"]] = r
    return recs


def rec_key(system, qid, hops, budget):
    return f"{system}|{qid}|h{hops}|b{budget}"


def run_systems(items, retr, llm, systems, hops, limit=None, tag=None):
    tag = tag or llm.name
    p = cache_path(tag); p.parent.mkdir(parents=True, exist_ok=True)
    recs = load_records(tag); todo = failed = 0
    f = open(p, "a")
    try:
        for it in (items[:limit] if limit else items):
            for s in systems:
                h = hops if s != "baseline" else 0
                key = rec_key(s, it["_id"], h, CFG["budget_words"])
                if key in recs:
                    continue
                todo += 1
                t0 = time.time()
                res = retr.retrieve(s, it["question"], hops)
                prompt = build_prompt(it["question"], res["units"])
                try:
                    raw = llm.generate(prompt, meta=dict(item=it, units=res["units"]))
                except QuotaExhausted as e:
                    log.error("daily quota exhausted -> stop. Re-run later; cache keeps progress. %s", e)
                    return recs
                except Exception as e:
                    failed += 1; log.error("%s q=%s failed: %s (not cached; re-run resumes)", s, it["_id"], e); continue
                ans, ev = parse_output(raw)
                r = dict(key=key, system=s, hops=h, qid=it["_id"], answer=ans, evidence=ev, raw=raw,
                         units=[[u["title"], u["i"], u["depth"], u["src"]] for u in res["units"]],
                         context=" ".join(u["text"] for u in res["units"]), meta=res["meta"],
                         latency=round(time.time() - t0, 3))
                recs[key] = r; f.write(json.dumps(r) + "\n"); f.flush()
    finally:
        f.close()
    log.info("run done: %d attempted this session, %d failed, %d total cached", todo, failed, len(recs))
    return recs


# ----------------------------------------------------------------------------- metrics
def f1_tok(p, g):
    p, g = norm_ans(p).split(), norm_ans(g).split()
    c = sum((Counter(p) & Counter(g)).values())
    if not p or not g or c == 0:
        return 0.0
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)


def is_correct(pred, gold):
    p, g = norm_ans(pred), norm_ans(gold)
    if not p or p.startswith("insufficient"):
        return False
    if g in ("yes", "no"):
        return p.split()[0] == g
    if p == g:
        return True
    return bool(re.search(rf"\b{re.escape(g)}\b", p)) and len(p.split()) <= len(g.split()) + 8


def faithfulness(rec):
    """Proxy: share of content tokens of the quoted EVIDENCE that occur in the retrieved context.
    Abstention counts as faithful (1.0). No evidence given for a real answer -> 0."""
    if norm_ans(rec["answer"]).startswith("insufficient"):
        return 1.0
    ev = [t for t in norm(rec["evidence"]).split() if t not in STOP]
    if not ev:
        return 0.0
    ctx = set(norm(rec["context"]).split())
    return sum(t in ctx for t in ev) / len(ev)


def sfr(rec, item):
    gold = {(t, i) for t, i in item["supporting_facts"]}
    got = {(u[0], u[1]) for u in rec["units"]}
    gp = {t for t, _ in gold}; gotp = {u[0] for u in rec["units"]}
    return len(gold & got) / len(gold), len(gp & gotp) / len(gp)


def compute_rows(items, recs):
    import pandas as pd
    rows = []
    for idx, it in enumerate(items):
        for s in SYSTEMS:
            r = recs.get(rec_key(s, it["_id"], 0 if s == "baseline" else CFG["hops"], CFG["budget_words"]))
            if not r:
                continue
            ss, sp_ = sfr(r, it)
            rows.append(dict(qid=it["_id"], type=it["type"], split="dev" if idx < CFG["dev_n"] else "test", system=s,
                             correct=int(is_correct(r["answer"], it["answer"])), f1=f1_tok(r["answer"], it["answer"]),
                             faith=faithfulness(r), sfr_sent=ss, sfr_par=sp_, ctx_words=len(r["context"].split()),
                             abstain=int(norm_ans(r["answer"]).startswith("insufficient")),
                             fallback=int(r["meta"]["fallback_used"]), linked=int(r["meta"]["linked"]),
                             n_graph_units=r["meta"]["n_graph_units"], latency=r["latency"]))
    return pd.DataFrame(rows)


def md(df, nd=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.{nd}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main_table(df, by_type=False):
    g = ["system"] + (["type"] if by_type else [])
    t = df.groupby(g).agg(n=("qid", "count"), correctness=("correct", "mean"), f1=("f1", "mean"),
                          faithfulness=("faith", "mean"), SFR_sent=("sfr_sent", "mean"), SFR_par=("sfr_par", "mean"),
                          ctx_words=("ctx_words", "mean"), abstain=("abstain", "mean"),
                          fallback_rate=("fallback", "mean")).reset_index()
    t["system"] = t["system"].astype(CAT)
    return t.sort_values(g).reset_index(drop=True)


import pandas as _pd
CAT = _pd.CategoricalDtype(SYSTEMS, ordered=True)


# ----------------------------------------------------------------------------- stats
def mcnemar_exact(x, y):
    from scipy.stats import binomtest
    b = int(((x == 1) & (y == 0)).sum()); c = int(((x == 0) & (y == 1)).sum())
    return b, c, (1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue))


def wilcoxon_p(x, y):
    from scipy.stats import wilcoxon
    d = np.asarray(x) - np.asarray(y)
    if not np.any(d):
        return 1.0
    try:
        return float(wilcoxon(x, y, zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def stats_table(df, subset="test"):
    import pandas as pd
    d = df[df["split"] == subset] if subset != "all" else df
    pairs = [("baseline", "graph_standalone"), ("baseline", "graph_fallback"), ("graph_standalone", "graph_fallback")]
    out = []
    for a, b in pairs:
        A = d[d.system == a].set_index("qid"); B = d[d.system == b].set_index("qid")
        ids = A.index.intersection(B.index)
        if len(ids) == 0:
            continue
        A, B = A.loc[ids], B.loc[ids]
        b01, c10, p = mcnemar_exact(A["correct"].values, B["correct"].values)
        out.append(dict(comparison=f"{a} vs {b}", metric="correctness", n=len(ids), mean_a=A["correct"].mean(),
                        mean_b=B["correct"].mean(), test="McNemar exact", note=f"a-only={b01}, b-only={c10}", p_raw=p))
        for m in ["faith", "sfr_sent"]:
            out.append(dict(comparison=f"{a} vs {b}", metric={"faith": "faithfulness", "sfr_sent": "SFR_sent"}[m],
                            n=len(ids), mean_a=A[m].mean(), mean_b=B[m].mean(), test="Wilcoxon signed-rank",
                            note="", p_raw=wilcoxon_p(A[m].values, B[m].values)))
    t = pd.DataFrame(out)
    if len(t):
        t["p_bonferroni"] = (t["p_raw"] * len(t)).clip(upper=1.0)
        t["significant_0.05"] = t["p_bonferroni"] < 0.05
    return t


# ----------------------------------------------------------------------------- ablation (retrieval-level, free)
def ablation_table(items, retr, subset="test"):
    import pandas as pd
    rows = []
    for h in (1, 2, 3):
        for s in ("graph_standalone", "graph_fallback"):
            v = []
            for idx, it in enumerate(items):
                if subset == "test" and idx < CFG["dev_n"]:
                    continue
                res = retr.retrieve(s, it["question"], h)
                gold = {(t, i) for t, i in it["supporting_facts"]}
                got = {(u["title"], u["i"]) for u in res["units"]}
                v.append((len(gold & got) / len(gold), int(gold <= got), int(res["meta"]["linked"]),
                          int(res["meta"]["fallback_used"]), res["meta"]["n_graph_units"], it["type"]))
            for typ in ("all", "bridge", "comparison"):
                w = [x for x in v if typ == "all" or x[5] == typ]
                if w:
                    rows.append(dict(hops=h, system=s, type=typ, n=len(w), SFR_sent=np.mean([x[0] for x in w]),
                                     all_gold=np.mean([x[1] for x in w]), linked=np.mean([x[2] for x in w]),
                                     fallback_rate=np.mean([x[3] for x in w]), avg_graph_units=np.mean([x[4] for x in w])))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- error analysis
def categorize(row, rec):
    if row["correct"]:
        return "correct"
    if row["abstain"]:
        return "abstained_no_sufficient_evidence" if row["sfr_sent"] < 1 else "abstained_despite_gold_evidence"
    if row["system"] != "baseline" and not row["linked"]:
        return "entity_linking_failed"
    if row["system"] != "baseline" and row["n_graph_units"] == 0:
        return "linked_but_no_graph_facts"
    if row["sfr_sent"] < 1:
        return "missing_supporting_fact(retrieval)"
    if row["f1"] >= 0.5:
        return "format/normalization_mismatch"
    return "reasoning_or_generation_error"


def error_analysis(items, recs):
    import pandas as pd
    df = compute_rows(items, recs)
    byid = {it["_id"]: it for it in items}
    cats = []
    for _, r in df.iterrows():
        rec = recs[rec_key(r.system, r.qid, 0 if r.system == "baseline" else CFG["hops"], CFG["budget_words"])]
        cats.append(categorize(r, rec))
    df["category"] = cats
    summ = df[df.category != "correct"].groupby(["system", "type", "category"]).size().reset_index(name="count")
    summ["system"] = summ["system"].astype(CAT)
    summ = summ.sort_values(["system", "type", "count"], ascending=[True, True, False])
    fails = df[(df.category != "correct") & (df.system != "baseline")].sample(frac=1, random_state=SEED).head(20)
    cases = []
    for _, r in fails.iterrows():
        rec = recs[rec_key(r.system, r.qid, CFG["hops"], CFG["budget_words"])]
        cases.append(dict(qid=r.qid, system=r.system, type=r["type"], category=r.category,
                          question=byid[r.qid]["question"], gold=byid[r.qid]["answer"], predicted=rec["answer"],
                          seeds="; ".join(rec["meta"]["seeds"]), sfr_sent=round(r.sfr_sent, 2), your_note=""))
    return summ, pd.DataFrame(cases), df


# ----------------------------------------------------------------------------- human validation
def human_sheet(items, recs, n=20):
    rng = random.Random(SEED)
    test = [it for k, it in enumerate(items) if k >= CFG["dev_n"]] or items
    br = [x for x in test if x["type"] == "bridge"]; co = [x for x in test if x["type"] == "comparison"]
    pick = rng.sample(br, min(len(br), n // 2)) + rng.sample(co, min(len(co), n - n // 2)); rng.shuffle(pick)
    d = WORK / "human"; d.mkdir(parents=True, exist_ok=True)
    key, rows = {}, []
    for it in pick:
        order = SYSTEMS[:]; rng.shuffle(order); key[it["_id"]] = order
        row = dict(qid=it["_id"], question=it["question"], gold_answer=it["answer"])
        for lab, s in zip("ABC", order):
            r = recs.get(rec_key(s, it["_id"], 0 if s == "baseline" else CFG["hops"], CFG["budget_words"]))
            row[f"answer_{lab}"] = r["answer"] if r else "(missing)"
        for lab in "ABC":
            row[f"correct_{lab}"] = ""
        rows.append(row)
    with open(d / "rater_sheet_template.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(key, open(d / "key_DO_NOT_SHARE.json", "w"))
    log.info("wrote %s. Copy it to rater1.csv / rater2.csv; each rater fills correct_A/B/C with 1 (answer matches gold "
             "in meaning) or 0.", d / "rater_sheet_template.csv")


def human_kappa(items, recs):
    from sklearn.metrics import cohen_kappa_score
    d = WORK / "human"
    r1 = list(csv.DictReader(open(d / "rater1.csv"))); r2 = list(csv.DictReader(open(d / "rater2.csv")))
    key = json.load(open(d / "key_DO_NOT_SHARE.json")); byid = {it["_id"]: it for it in items}
    a, b, auto = [], [], []
    for x, y in zip(r1, r2):
        for lab in "ABC":
            if x[f"correct_{lab}"] == "" or y[f"correct_{lab}"] == "":
                continue
            a.append(int(x[f"correct_{lab}"])); b.append(int(y[f"correct_{lab}"]))
            s = key[x["qid"]]["ABC".index(lab)]
            r = recs[rec_key(s, x["qid"], 0 if s == "baseline" else CFG["hops"], CFG["budget_words"])]
            auto.append(int(is_correct(r["answer"], byid[x["qid"]]["answer"])))
    k = cohen_kappa_score(a, b)
    cons = [int(p == q == 1) for p, q in zip(a, b)]
    k_auto = cohen_kappa_score(cons, auto)
    out = dict(n_judgements=len(a), raw_agreement=float(np.mean(np.array(a) == np.array(b))), kappa_rater1_rater2=float(k),
               kappa_consensus_vs_automatic_rule=float(k_auto))
    json.dump(out, open(d / "kappa.json", "w"), indent=1)
    return out


# ----------------------------------------------------------------------------- service (API / dashboard core)
class QueryService:
    MODES = ("baseline", "graph_experimental", "graph_production")

    def __init__(self, retr, llm=None):
        self.retr, self.llm, self.stats, self.lat = retr, llm, Counter(), []

    def query(self, question, mode="graph_production", hops=None):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        if not question or not question.strip():
            raise ValueError("empty question")
        t0 = time.time(); self.stats["requests"] += 1; err = None
        try:
            if mode == "baseline":
                res = self.retr.baseline(question)
            else:
                res = self.retr.graph(question, hops, fallback=(mode == "graph_production"))
        except Exception as e:
            log.exception("retrieval failed")
            self.stats["retrieval_errors"] += 1
            if mode != "graph_production":
                raise
            res = self.retr.baseline(question); res["meta"]["fallback_used"] = True    # production never goes down
        m = res["meta"]
        self.stats["fallback_used"] += int(m["fallback_used"]); self.stats["linking_failed"] += int(mode != "baseline" and not m["linked"])
        answer = None
        if self.llm is not None:
            try:
                answer = parse_output(self.llm.generate(build_prompt(question, res["units"]), meta=None))[0]
            except Exception as e:
                self.stats["llm_errors"] += 1; err = f"llm_unavailable: {type(e).__name__}"
        ms = round((time.time() - t0) * 1000, 1); self.lat.append(ms)
        return dict(answer=answer, mode=mode, evidence=[dict(title=u["title"], sentence_id=u["i"], text=u["text"],
                    hop=u["depth"], source=u["src"]) for u in res["units"]], seeds=m["seeds"],
                    fallback_used=m["fallback_used"], latency_ms=ms, error=err)

    def metrics(self):
        n = max(1, self.stats["requests"]); lat = sorted(self.lat) or [0]
        return dict(self.stats) | dict(fallback_rate=self.stats["fallback_used"] / n,
                                       linking_failure_rate=self.stats["linking_failed"] / n,
                                       p50_ms=lat[len(lat) // 2], p95_ms=lat[int(len(lat) * 0.95) - 1 if len(lat) > 1 else 0])


def serve(args):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    import uvicorn
    svc = QueryService(Retriever(load_index()), make_llm(args))
    app = FastAPI(title="GraphRAG QA")

    class Q(BaseModel):
        question: str
        mode: str = "graph_production"
        hops: int | None = None

    @app.post("/query")
    def q(body: Q):
        try:
            return svc.query(body.question, body.mode, body.hops)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(500, f"internal error: {type(e).__name__}")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics():
        return svc.metrics()

    uvicorn.run(app, host="0.0.0.0", port=8000)


def dashboard(args):                                   # run: streamlit run graphrag_full.py -- dashboard
    import streamlit as st
    st.set_page_config(layout="wide"); st.title("GraphRAG vs Vector RAG")

    @st.cache_resource
    def get():
        return QueryService(Retriever(load_index()), None)

    svc = get(); items = load_items()
    q = st.selectbox("Question", [it["question"] for it in items])
    hops = st.slider("Hops", 1, 3, CFG["hops"])
    it = next(x for x in items if x["question"] == q)
    st.caption(f"Gold answer: {it['answer']} | type: {it['type']}")
    cols = st.columns(3)
    for col, mode in zip(cols, QueryService.MODES):
        r = svc.query(q, mode, hops)
        with col:
            st.subheader(mode); st.write("seeds:", r["seeds"] or "-", "| fallback:", r["fallback_used"], f"| {r['latency_ms']} ms")
            for e in r["evidence"]:
                st.markdown(f"**[{e['title']} #{e['sentence_id']}]** (hop {e['hop']}, {e['source']}) {e['text']}")


# ----------------------------------------------------------------------------- report
def report(items, retr, tag):
    recs = load_records(tag)
    out = WORK / "results"; out.mkdir(parents=True, exist_ok=True)
    df = compute_rows(items, recs)
    if df.empty:
        log.error("no cached answers for tag %s; run `run` first", tag); return
    df.to_csv(out / "per_question.csv", index=False)
    parts = [f"# Results (generator tag: {tag})\n", f"Context budget: {CFG['budget_words']} words for every system; "
             f"dev = first {CFG['dev_n']} questions (used for tuning), test = remaining.\n"]
    for sub in ("test", "all"):
        d = df[df.split == "test"] if sub == "test" else df
        t = main_table(d); t.to_csv(out / f"main_{sub}.csv", index=False)
        parts += [f"## Main results ({sub})\n", md(t), "\n", f"### By question type ({sub})\n", md(main_table(d, True)), "\n"]
    st = stats_table(df, "test"); st.to_csv(out / "stats_test.csv", index=False)
    parts += ["## Significance (test split, Bonferroni over all rows)\n", md(st), "\n"]
    ab = ablation_table(items, retr); ab.to_csv(out / "ablation_hops.csv", index=False)
    parts += ["## Ablation: hops (retrieval level, test split)\n", md(ab), "\n"]
    summ, cases, _ = error_analysis(items, recs)
    summ.to_csv(out / "error_categories.csv", index=False); cases.to_csv(out / "error_cases_to_annotate.csv", index=False)
    parts += ["## Error categories (all failures)\n", md(summ), "\n"]
    k = WORK / "human" / "kappa.json"
    if k.exists():
        parts += ["## Human validation\n", "```\n" + k.read_text() + "\n```\n"]
    gs = WORK / "graph_stats.json"
    if gs.exists():
        parts += ["## Graph statistics\n", "```\n" + gs.read_text() + "\n```\n"]
    (out / "summary.md").write_text("\n".join(parts))
    log.info("wrote %s", out / "summary.md")


# ----------------------------------------------------------------------------- selftest (synthetic, no API/data)
def _synthetic():
    def P(t, s):
        return [t, s]
    ctx = [P("Film Alpha", ["Film Alpha is a 1999 drama film.", "It was directed by Mark Tulin."]),
           P("Mark Tulin", ["Mark Tulin (born 1950) is a director.", "He was born in Norvale, Freedonia."]),
           P("Brett Dallas McClure", ["Brett Dallas McClure (born 1970) is a gymnast.", "He won a medal at the 2001 Goodwill Games."]),
           P("Goodwill Games", ["The Goodwill Games were an international event.", "The competition was held in Queensland."]),
           P("Anna Reed", ["Anna Reed (born 1960) is an author."]), P("Bob Stone", ["Bob Stone (born 1975) is a poet."]),
           P("Zed Corp", ["Zed Corp is a company based in Utopia.", "It makes widgets."])]
    mk = lambda i, q, a, ty, sf: dict(_id=i, question=q, answer=a, type=ty, level="hard", context=ctx, supporting_facts=sf)
    return [mk("q1", "In which country was the director of Film Alpha born?", "Freedonia", "bridge", [["Film Alpha", 1], ["Mark Tulin", 1]]),
            mk("q2", "Who was born first, Anna Reed or Bob Stone?", "Anna Reed", "comparison", [["Anna Reed", 0], ["Bob Stone", 0]]),
            mk("q3", "Where was the competition held in which Brett McClure won a medal?", "Queensland", "bridge", [["Brett Dallas McClure", 1], ["Goodwill Games", 1]]),
            mk("q4", "Are Anna Reed and Bob Stone both authors?", "no", "comparison", [["Anna Reed", 0], ["Bob Stone", 0]])]


class SelfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global WORK
        cls.old = (WORK, dict(CFG)); WORK = Path(tempfile.mkdtemp()); CFG["dev_n"] = 1
        cls.items = _synthetic(); cls.idx = build_index(cls.items, use_spacy=False); cls.r = Retriever(cls.idx)

    @classmethod
    def tearDownClass(cls):
        global WORK
        WORK = cls.old[0]; CFG.update(cls.old[1])

    def test_title_alias(self):
        self.assertEqual(self.idx["kg"].canon("Brett McClure"), norm("Brett Dallas McClure"))

    def test_pronoun_subject_gets_title(self):
        self.assertIn("mark tulin", self.idx["kg"].sent_ents[("Mark Tulin", 1)])
        self.assertIn("goodwill games", self.idx["kg"].sent_ents[("Goodwill Games", 1)])   # "The competition ..."

    def test_linking(self):
        seeds = [s for s, _ in self.idx["kg"].link(self.items[2]["question"])]
        self.assertIn(norm("Brett Dallas McClure"), seeds)

    def test_hop_limit(self):
        u1 = {(u["title"], u["i"]) for u in self.r.graph(self.items[0]["question"], 1)["units"]}
        u2 = {(u["title"], u["i"]) for u in self.r.graph(self.items[0]["question"], 2)["units"]}
        self.assertNotIn(("Mark Tulin", 1), u1); self.assertIn(("Mark Tulin", 1), u2)
        self.assertLessEqual(max(u["depth"] for u in self.r.graph(self.items[0]["question"], 9)["units"]), 3)

    def test_fallback_and_standalone(self):
        q = "What is the airspeed velocity of Xyzzy?"
        self.assertEqual(self.r.graph(q, 2, False)["units"], [])
        fb = self.r.graph(q, 2, True)
        self.assertTrue(fb["meta"]["fallback_used"] and fb["units"])

    def test_budget_equal(self):
        for s in SYSTEMS:
            self.assertLessEqual(sum(len(u["text"].split()) for u in self.r.retrieve(s, self.items[0]["question"])["units"]),
                                 CFG["budget_words"] + 40)

    def test_metrics(self):
        self.assertTrue(is_correct("The Anna Reed.", "Anna Reed")); self.assertTrue(is_correct("No, they are not", "no"))
        self.assertFalse(is_correct("insufficient", "no")); self.assertFalse(is_correct("Bob Stone", "Anna Reed"))
        self.assertEqual(mcnemar_exact(np.array([1, 1, 0]), np.array([1, 1, 0]))[2], 1.0)
        self.assertEqual(wilcoxon_p([1, 1], [1, 1]), 1.0)

    def test_full_pipeline_cache_and_report(self):
        llm = Mock()
        recs = run_systems(self.items, self.r, llm, SYSTEMS, CFG["hops"], tag="selftest")
        n = len(recs); self.assertEqual(n, 12)
        run_systems(self.items, self.r, llm, SYSTEMS, CFG["hops"], tag="selftest")        # second run: all from cache
        self.assertEqual(len(load_records("selftest")), n)
        df = compute_rows(self.items, recs); self.assertEqual(len(df), 12)
        self.assertTrue((df[df.correct == 1].sfr_sent == 1).all())                       # mock: correct => gold retrieved
        summ, cases, _ = error_analysis(self.items, recs)
        human_sheet(self.items, recs, n=4)
        for r in ("rater1.csv", "rater2.csv"):
            rows = list(csv.DictReader(open(WORK / "human" / "rater_sheet_template.csv")))
            for x in rows:
                for lab in "ABC":
                    x[f"correct_{lab}"] = "1" if lab != "C" else "0"
            with open(WORK / "human" / r, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        self.assertIn("kappa_rater1_rater2", human_kappa(self.items, recs))
        report(self.items, self.r, "selftest"); self.assertTrue((WORK / "results" / "summary.md").exists())

    def test_service(self):
        svc = QueryService(self.r, Mock())
        out = svc.query(self.items[0]["question"], "graph_production")
        self.assertIn("evidence", out)
        with self.assertRaises(ValueError):
            svc.query("x", "bogus")
        self.assertEqual(svc.metrics()["requests"], 1)


def selftest():
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SelfTest))
    sys.exit(0 if res.wasSuccessful() else 1)


# ----------------------------------------------------------------------------- CLI
def main():
    global WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "metrics", "stats", "ablation", "errors", "human-sheet", "human-kappa",
                                    "report", "serve", "dashboard", "selftest", "all"])
    ap.add_argument("--llm", default="gemini", choices=["gemini", "hf", "mock"])
    ap.add_argument("--model"); ap.add_argument("--rpm", type=int, default=10)
    ap.add_argument("--limit", type=int); ap.add_argument("--hops", type=int, default=CFG["hops"])
    ap.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    ap.add_argument("--no-spacy", action="store_true")
    args = ap.parse_args([a for a in sys.argv[1:] if a != "--"])
    CFG["hops"] = args.hops
    WORK.mkdir(parents=True, exist_ok=True)
    if args.cmd == "selftest":
        return selftest()
    items = load_items()
    for i, it in enumerate(items):
        it.setdefault("_id", it.get("_id", f"q{i}"))
    if args.cmd in ("build", "all"):
        save_index(build_index(items, not args.no_spacy)); log.info("graph stats: %s", (WORK / "graph_stats.json").read_text())
    if args.cmd == "build":
        return
    if args.cmd == "serve":
        return serve(args)
    if args.cmd == "dashboard":
        return dashboard(args)
    retr = Retriever(load_index())
    tag = (args.model and f"{args.llm}_{args.model}") or (Mock.name if args.llm == "mock" else None)
    if args.cmd in ("run", "all"):
        llm = make_llm(args); tag = llm.name
        run_systems(items, retr, llm, args.systems, args.hops, args.limit, tag)
    if tag is None:                                   # metrics-only commands: use whichever cache exists
        found = sorted((WORK / "cache").glob("answers_*.jsonl"))
        if not found:
            sys.exit("no cached answers; run `run` first")
        tag = found[-1].stem.replace("answers_", ""); log.info("using cache tag %s", tag)
    recs = load_records(tag)
    if args.cmd in ("metrics", "stats", "ablation", "errors", "report", "all"):
        report(items, retr, tag)
    if args.cmd in ("human-sheet", "all"):
        human_sheet(items, recs)
    if args.cmd == "human-kappa":
        print(json.dumps(human_kappa(items, recs), indent=1))


if __name__ == "__main__":
    main()
