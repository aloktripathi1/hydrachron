"""Text embeddings for the vector baselines: local ONNX models through fastembed, or an API model through litellm.

Vectors are L2-normalised and cached on disk per (model, texts) so a rerun embeds nothing.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Sequence

import numpy as np

CACHE_DIR = Path(os.environ.get("TENURE_CACHE", Path(__file__).resolve().parent.parent / ".cache")) / "emb"


def _key(model: str, texts: Sequence[str]) -> str:
    h = hashlib.sha256(model.encode())
    for t in texts:
        h.update(b"\x00" + t.encode())
    return h.hexdigest()[:24]


def _norm(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-12)


class Embedder:
    """``fastembed/<hf model>`` runs locally; any other name goes to litellm (e.g. ``openai/text-embedding-3-small``).
    ``hash/<dim>`` is a deterministic bag-of-words stand-in for offline tests only."""

    def __init__(self, model: str, batch: int = 64) -> None:
        self.model = model
        self.batch = batch
        self._fe = None

    def _embed_docs(self, texts: list[str], query: bool) -> np.ndarray:
        if self.model.startswith("hash/"):
            dim = int(self.model.split("/")[1])
            out = np.zeros((len(texts), dim), dtype=np.float32)
            for i, t in enumerate(texts):
                for w in t.lower().split():
                    out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
            return out
        if self.model.startswith("fastembed/"):
            if self._fe is None:
                from fastembed import TextEmbedding

                self._fe = TextEmbedding(self.model.split("/", 1)[1])
            gen = self._fe.query_embed(texts) if query else self._fe.passage_embed(texts, batch_size=self.batch)
            return np.array(list(gen), dtype=np.float32)
        import litellm

        vecs: list[list[float]] = []
        for i in range(0, len(texts), 256):
            resp = litellm.embedding(model=self.model, input=texts[i : i + 256])
            vecs.extend(d["embedding"] for d in resp.data)
        return np.array(vecs, dtype=np.float32)

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        texts = list(texts)
        path = CACHE_DIR / f"{'q' if query else 'd'}-{_key(self.model, texts)}.npy"
        if path.exists():
            return np.load(path)
        vecs = _norm(self._embed_docs(texts, query))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
        return vecs


class Reranker:
    """Cross-encoder reranking with a fastembed model; ``none`` disables it."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._ce = None

    def scores(self, query: str, docs: list[str]) -> list[float]:
        if self._ce is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._ce = TextCrossEncoder(self.model.split("/", 1)[1] if self.model.startswith("fastembed/") else self.model)
        return [float(s) for s in self._ce.rerank(query, docs)]
