"""Embedding model wrapper.

Runs on CPU by default. That is not a compromise — stage 5 then costs zero
VRAM, which matters on a 6 GB card, and a multilingual-e5-base pass over a
handful of documents takes seconds either way.

e5 models are trained with asymmetric ``query:`` / ``passage:`` prefixes.
Dropping them costs real recall, so they are applied here rather than left to
each caller to remember.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from ..config import IndexConfig


class Embedder:
    def __init__(self, cfg: IndexConfig) -> None:
        self.cfg = cfg
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            from ..paths import HF_CACHE

            self._model = SentenceTransformer(
                self.cfg.embed_model,
                device=self.cfg.embed_device,
                cache_folder=str(HF_CACHE),
            )
        return self._model

    @property
    def dim(self) -> int:
        # sentence-transformers renamed this; support both spellings.
        getter = getattr(self.model, "get_embedding_dimension", None) or getattr(
            self.model, "get_sentence_embedding_dimension"
        )
        return int(getter())

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=self.cfg.embed_batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,   # cosine distance becomes a dot product
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_passages(self, texts: Iterable[str]) -> np.ndarray:
        items = [f"{self.cfg.passage_prefix}{t}" for t in texts]
        return self._encode(items) if items else np.zeros((0, self.dim), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([f"{self.cfg.query_prefix}{text}"])[0]
