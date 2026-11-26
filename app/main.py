"""FastAPI application entrypoint and state lifecycle management."""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.routes import router
from app.core.extraction import log
from app.core.graph import load_index
from app.core.llm_client import create_service_llm
from app.core.retrieval import QueryService, Retriever


@dataclass
class PlatformState:
    index: dict[str, Any] | None = None
    service: QueryService | None = None
    llm_mode: str = "mock"
    index_error: str | None = None
    model_error: str | None = None
    _history: deque = field(default_factory=lambda: deque(maxlen=500))

    @property
    def history(self) -> list[dict]:
        return list(self._history)

    def record_history(self, item: dict) -> None:
        self._history.append(item)


def create_app(
    *,
    index_path: str | None = None,
    llm_mode: str | None = None,
    service: QueryService | None = None,
    index: dict[str, Any] | None = None,
    index_loader: Callable[[], dict[str, Any]] | None = None,
    retrieval_timeout_s: float = 30.0,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Supports dependency injection for testing missing indexes, model failures,
    retrieval timeouts, and mock LLMs without requiring a Gemini API key.
    """
    app = FastAPI(
        title="GraphRAG vs Vector RAG Evaluation Platform",
        description="Comparative multi-hop retrieval and evaluation API built on HotpotQA.",
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    state = PlatformState()

    try:
        llm, resolved_llm_mode = create_service_llm(llm_mode)
    except Exception as exc:
        log.warning("LLM initialization failed (%s) -> falling back to mock retrieval-only mode", exc)
        llm, resolved_llm_mode = None, "mock"

    state.llm_mode = resolved_llm_mode

    if service is not None:
        state.service = service
        state.index = index if index is not None else {
            "kg": service.retr.kg,
            "emb": service.retr.emb,
        }
        state.llm_mode = service.llm_mode
    else:
        try:
            if index is not None:
                loaded_idx = index
            elif index_loader is not None:
                loaded_idx = index_loader()
            else:
                loaded_idx = load_index(index_path)
            state.index = loaded_idx
            retr = Retriever(loaded_idx)
            state.service = QueryService(
                retr,
                llm=llm,
                llm_mode=resolved_llm_mode,
                retrieval_timeout_s=retrieval_timeout_s,
            )
        except FileNotFoundError as exc:
            state.index_error = f"Graph index not found: {exc}"
            log.warning(state.index_error)
        except Exception as exc:
            state.index_error = f"Failed to load graph index or model: {type(exc).__name__}: {exc}"
            log.exception("Failed to initialize QueryService")

    app.state.platform = state
    app.include_router(router)
    return app


# Module-level ASGI app for `uvicorn app.main:app --reload`
def _should_autoload() -> bool:
    return os.environ.get("GRAPHRAG_SKIP_AUTOLOAD", "").lower() not in ("1", "true", "yes")


app = create_app() if _should_autoload() else FastAPI(title="GraphRAG Placeholder")
