"""Retrieval algorithms (baseline vector RAG and GraphRAG) and query orchestration.

Preserves fit_budget and Retriever verbatim from graphrag_full.py.
"""
from __future__ import annotations

import concurrent.futures
import time
from collections import Counter

import numpy as np

from app.core.extraction import CFG, SYSTEMS, cos, log
from app.core.llm_client import build_prompt, parse_output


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


class RetrievalTimeoutError(TimeoutError):
    """Raised when retrieval exceeds the configured timeout."""


class QueryService:
    """Service orchestrator wrapping Retriever and optional LLM with real telemetry."""

    MODES = ("baseline", "graph_experimental", "graph_production")
    MAX_QUESTION_LEN = 2000

    def __init__(self, retr: Retriever, llm=None, llm_mode: str = "mock", retrieval_timeout_s: float = 30.0):
        self.retr = retr
        self.llm = llm
        self.llm_mode = llm_mode
        self.retrieval_timeout_s = retrieval_timeout_s
        self.stats = Counter()
        self.lat: list[float] = []

    def _run_retrieval(self, question: str, mode: str, hops: int | None):
        if mode == "baseline":
            return self.retr.baseline(question)
        return self.retr.graph(question, hops, fallback=(mode == "graph_production"))

    def _run_retrieval_with_timeout(self, question: str, mode: str, hops: int | None):
        if self.retrieval_timeout_s is None or self.retrieval_timeout_s <= 0:
            return self._run_retrieval(question, mode, hops)
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(self._run_retrieval, question, mode, hops)
        try:
            return fut.result(timeout=self.retrieval_timeout_s)
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            raise RetrievalTimeoutError(
                f"Retrieval timed out after {self.retrieval_timeout_s:.1f}s"
            ) from exc
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _classify_evidence_source(units: list[dict]) -> str:
        srcs = {u.get("src") for u in units}
        if not srcs:
            return "none"
        if srcs == {"graph"}:
            return "graph"
        if srcs == {"vector"}:
            return "vector"
        return "hybrid"

    def _extract_graph_paths(self, units: list[dict], seed_labels: list[str]) -> list[dict]:
        """Derive real graph edges between seed entities and retrieved sentence entities."""
        kg = self.retr.kg
        paths = []
        seen_pairs = set()
        seed_nodes = {kg.canon(s) for s in seed_labels}
        for u in units:
            if u.get("src") != "graph":
                continue
            key = (u["title"], u["i"])
            ents = kg.sent_ents.get(key, [])
            for a in ents:
                for b in ents:
                    if a >= b or not kg.G.has_edge(a, b):
                        continue
                    if seed_nodes and not (a in seed_nodes or b in seed_nodes):
                        continue
                    pair = (a, b, key)
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    paths.append(
                        {
                            "source": kg.display.get(a, a),
                            "target": kg.display.get(b, b),
                            "hop": u["depth"],
                            "title": u["title"],
                            "sentence_id": u["i"],
                        }
                    )
                    if len(paths) >= 25:
                        return paths
        return paths

    def query(self, question: str, mode: str = "graph_production", hops: int | None = None) -> dict:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must not be empty or whitespace-only.")
        if len(question) > self.MAX_QUESTION_LEN:
            raise ValueError(f"Question exceeds maximum length of {self.MAX_QUESTION_LEN} characters.")
        if hops is not None and not (1 <= hops <= 3):
            raise ValueError("hops must be between 1 and 3.")

        t0 = time.perf_counter()
        self.stats["requests"] += 1
        self.stats[f"mode_{mode}"] += 1
        err = None
        fallback_reason = None

        t_ret0 = time.perf_counter()
        try:
            res = self._run_retrieval_with_timeout(question, mode, hops)
        except RetrievalTimeoutError:
            self.stats["retrieval_errors"] += 1
            raise
        except Exception as e:
            log.exception("retrieval failed")
            self.stats["retrieval_errors"] += 1
            if mode != "graph_production":
                raise
            # Production mode falls back to baseline retrieval
            res = self.retr.baseline(question)
            res["meta"]["fallback_used"] = True
            fallback_reason = f"graph_retrieval_error:{type(e).__name__}"
        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000, 2)

        m = res["meta"]
        if m["fallback_used"] and fallback_reason is None:
            if not m["linked"]:
                fallback_reason = "entity_linking_failed"
            else:
                fallback_reason = f"insufficient_graph_units(<{CFG['min_units']})"

        self.stats["fallback_used"] += int(m["fallback_used"])
        self.stats["linking_failed"] += int(mode != "baseline" and not m["linked"])

        answer = None
        if self.llm is not None:
            try:
                raw = self.llm.generate(build_prompt(question, res["units"]), meta=None)
                answer = parse_output(raw)[0]
            except Exception as e:
                self.stats["llm_errors"] += 1
                err = f"llm_unavailable: {type(e).__name__}"

        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        self.lat.append(total_ms)

        kg = self.retr.kg
        evidence = []
        for u in res["units"]:
            sent_key = (u["title"], u["i"])
            rel_ents = [kg.display.get(e, e) for e in kg.sent_ents.get(sent_key, [])]
            evidence.append(
                {
                    "title": u["title"],
                    "sentence_id": u["i"],
                    "text": u["text"],
                    "hop": u["depth"],
                    "source": u["src"],
                    "score": round(float(u["score"]), 4) if "score" in u else None,
                    "entities": rel_ents,
                }
            )

        hops_present = sorted({u["depth"] for u in res["units"]})
        graph_paths = self._extract_graph_paths(res["units"], m["seeds"]) if mode != "baseline" else []

        return {
            "question": question,
            "mode": mode,
            "answer": answer,
            "llm_mode": self.llm_mode,
            "evidence": evidence,
            "evidence_source": self._classify_evidence_source(res["units"]),
            "hop_numbers": hops_present,
            "seed_entities": m["seeds"],
            "seeds": m["seeds"],
            "graph_paths": graph_paths,
            "linked": m["linked"],
            "n_graph_units": m["n_graph_units"],
            "fallback_used": m["fallback_used"],
            "fallback_reason": fallback_reason,
            "retrieval_latency_ms": retrieval_ms,
            "total_latency_ms": total_ms,
            "latency_ms": total_ms,
            "error": err,
        }

    def metrics(self) -> dict:
        total = self.stats["requests"]
        baseline_q = self.stats["mode_baseline"]
        graph_exp_q = self.stats["mode_graph_experimental"]
        graph_prod_q = self.stats["mode_graph_production"]
        graph_q = graph_exp_q + graph_prod_q
        lat = sorted(self.lat)
        p50 = lat[len(lat) // 2] if lat else 0.0
        p95 = lat[int(len(lat) * 0.95) - 1 if len(lat) > 1 else 0] if lat else 0.0
        avg = round(sum(lat) / len(lat), 2) if lat else 0.0
        return {
            "total_queries": total,
            "requests": total,
            "baseline_queries": baseline_q,
            "graph_queries": graph_q,
            "graph_experimental_queries": graph_exp_q,
            "graph_production_queries": graph_prod_q,
            "fallback_count": self.stats["fallback_used"],
            "fallback_used": self.stats["fallback_used"],
            "fallback_rate": round(self.stats["fallback_used"] / graph_q, 4) if graph_q > 0 else 0.0,
            "linking_failed_count": self.stats["linking_failed"],
            "linking_failed": self.stats["linking_failed"],
            "entity_linking_failure_rate": round(self.stats["linking_failed"] / graph_q, 4) if graph_q > 0 else None,
            "linking_failure_rate": round(self.stats["linking_failed"] / graph_q, 4) if graph_q > 0 else 0.0,
            "retrieval_errors": self.stats["retrieval_errors"],
            "llm_errors": self.stats["llm_errors"],
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "avg_latency_ms": avg,
            "p50_ms": p50,
            "p95_ms": p95,
        }
