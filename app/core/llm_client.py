"""Prompt construction, output parsing, and LLM client implementations.

Preserves build_prompt, parse_output, QuotaExhausted, LLM, Gemini, HFLocal, Mock, and make_llm
from graphrag_full.py without altering research logic.
"""
from __future__ import annotations

import os
import random
import re
import time

from app.core.extraction import log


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


def create_service_llm(mode: str | None = None):
    """Create LLM client for the FastAPI service.

    In mock mode (default, or when GEMINI_API_KEY is unset), returns (None, 'mock')
    so QueryService returns retrieval evidence honestly without claiming a generated answer.
    """
    requested = (mode or os.environ.get("LLM_MODE") or ("gemini" if os.environ.get("GEMINI_API_KEY") else "mock")).lower()
    if requested == "mock":
        return None, "mock"
    if requested == "gemini":
        return Gemini(os.environ.get("GEMINI_MODEL")), "gemini"
    if requested == "hf":
        return HFLocal(os.environ.get("HF_MODEL")), "hf"
    raise ValueError(f"Unsupported LLM_MODE: {requested}")
