"""Bi-encoder + cross-encoder wrappers, lazy singletons.

Both models load on first use and cache for the process lifetime — heavy
to instantiate (~600M and ~1.1B params), cheap to call afterwards.

  - BiEncoder    deepvk/USER-bge-m3            1024-dim, RU-tuned
  - CrossEncoder BAAI/bge-reranker-v2-m3       multilingual SOTA rerank

Used at query time only; the corpus is already vectorised and stored in
Qdrant from the offline pipeline.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import torch

log = logging.getLogger(__name__)

BI_MODEL = "deepvk/USER-bge-m3"
CROSS_MODEL = "BAAI/bge-reranker-v2-m3"
BI_MAX_LEN = 256
CROSS_MAX_LEN = 512


class BiEncoder:
    """USER-bge-m3 wrapper. Returns L2-normalized fp32 (N, 1024) arrays."""

    def __init__(self, model_name: str = BI_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("loading bi-encoder %s on %s", model_name, device)
        self._model = SentenceTransformer(model_name, device=device)
        self._model.max_seq_length = BI_MAX_LEN
        self.dim = 1024

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        emb = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return emb.astype(np.float32, copy=False)


class CrossEncoder:
    """bge-reranker-v2-m3. score(query, docs) → relevance per doc."""

    def __init__(self, model_name: str = CROSS_MODEL) -> None:
        from sentence_transformers import CrossEncoder as _STCrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("loading cross-encoder %s on %s", model_name, device)
        self._model = _STCrossEncoder(
            model_name, device=device, max_length=CROSS_MAX_LEN
        )

    def score(self, query: str, docs: list[str], batch_size: int = 16) -> np.ndarray:
        if not docs:
            return np.array([], dtype=np.float32)
        pairs = [(query, d) for d in docs]
        scores = self._model.predict(
            pairs,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return scores.astype(np.float32, copy=False)


@lru_cache(maxsize=1)
def get_bi_encoder() -> BiEncoder:
    return BiEncoder()


@lru_cache(maxsize=1)
def get_cross_encoder() -> CrossEncoder:
    return CrossEncoder()
