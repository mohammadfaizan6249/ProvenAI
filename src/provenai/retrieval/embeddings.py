"""Embedding backends for retrieval indexing."""

from __future__ import annotations

import os
import time
from typing import Any, Iterable


_EMBEDDER_CACHE: dict[tuple[Any, ...], Any] = {}


class HashingEmbedder:
    """Deterministic local embedder backed by scikit-learn hashing."""

    def __init__(self, n_features: int = 1024) -> None:
        self.n_features = n_features

    def encode(self, texts: Iterable[str]) -> Any:
        """Encode texts into dense float32 vectors."""
        import numpy as np
        from sklearn.feature_extraction.text import HashingVectorizer

        vectorizer = HashingVectorizer(
            n_features=self.n_features,
            alternate_sign=False,
            norm="l2",
        )
        matrix = vectorizer.transform(list(texts))
        return matrix.astype(np.float32).toarray()


class SentenceTransformerEmbedder:
    """Dense embedder backed by transformers with mean pooling."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        progress_callback: Any | None = None,
        total_items: int | None = None,
        progress_interval_batches: int = 50,
        max_length: int = 256,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.progress_callback = progress_callback
        self.total_items = total_items
        self.progress_interval_batches = progress_interval_batches
        self.max_length = max_length
        self._encode_started_at: float | None = None

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "transformers is required for the dense retrieval backend."
            ) from exc

        torch.set_num_threads(1)
        if hasattr(torch, "set_num_interop_threads"):
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                # PyTorch only allows setting interop threads before parallel work starts.
                pass

        self._emit("Loading dense embedding tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._emit("Loading dense embedding transformer model")
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self._emit("Dense embedding model ready")

    def encode(self, texts: Iterable[str]) -> Any:
        """Encode texts into normalized dense float32 vectors."""
        import numpy as np

        self._encode_started_at = time.monotonic()
        chunks = []
        current_batch: list[str] = []
        batch_counter = 0
        text_counter = 0
        for text in texts:
            current_batch.append(text)
            if len(current_batch) >= self.batch_size:
                chunks.append(self._encode_batch(current_batch))
                batch_counter += 1
                text_counter += len(current_batch)
                self._report_progress(batch_counter, text_counter)
                current_batch = []
        if current_batch:
            chunks.append(self._encode_batch(current_batch))
            batch_counter += 1
            text_counter += len(current_batch)
            self._report_progress(batch_counter, text_counter, final=True)
        if not chunks:
            return np.zeros((0, 0), dtype=np.float32)
        return np.vstack(chunks).astype(np.float32)

    def _encode_batch(self, texts: list[str]) -> Any:
        """Encode one batch of texts."""
        import numpy as np
        import torch

        try:
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
        except TypeError as exc:
            if "max_length" not in str(exc):
                raise
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
        with torch.no_grad():
            outputs = self.model(**encoded)
        vectors = _mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
        vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
        return vectors.cpu().numpy().astype(np.float32)

    def _report_progress(self, batch_counter: int, text_counter: int, final: bool = False) -> None:
        """Emit periodic dense-encoding progress updates."""
        if self.progress_callback is None:
            return
        if not final and batch_counter != 1 and batch_counter % self.progress_interval_batches != 0:
            return

        elapsed = 0.0
        if self._encode_started_at is not None:
            elapsed = max(time.monotonic() - self._encode_started_at, 1e-9)
        rate = text_counter / elapsed if elapsed else 0.0
        message = (
            f"Dense embedding progress: {text_counter} texts across {batch_counter} batches "
            f"({rate:.1f} texts/sec)"
        )
        if self.total_items:
            percent = (text_counter / self.total_items) * 100
            remaining = max(self.total_items - text_counter, 0)
            eta_seconds = (remaining / rate) if rate > 0 else 0.0
            message = (
                f"Dense embedding progress: {text_counter}/{self.total_items} texts "
                f"({percent:.1f}%) across {batch_counter} batches "
                f"({rate:.1f} texts/sec, ETA {self._format_duration(eta_seconds)})"
            )
        self.progress_callback(message)

    def _emit(self, message: str) -> None:
        """Emit a one-off progress message when a callback is available."""
        if self.progress_callback is not None:
            self.progress_callback(message)

    def _format_duration(self, seconds: float) -> str:
        """Render a compact ETA string."""
        total_seconds = max(int(seconds), 0)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours:
            return f"{hours}h{minutes:02d}m"
        if minutes:
            return f"{minutes}m{secs:02d}s"
        return f"{secs}s"


def _mean_pool(last_hidden_state: Any, attention_mask: Any) -> Any:
    """Mean-pool token embeddings using the attention mask."""
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def build_embedder(
    backend: str,
    hashing_features: int = 1024,
    model_name: str | None = None,
    batch_size: int = 32,
    progress_callback: Any | None = None,
    total_items: int | None = None,
    progress_interval_batches: int = 50,
) -> Any:
    """Construct the configured embedding backend."""
    cache_key = _build_embedder_cache_key(
        backend=backend,
        hashing_features=hashing_features,
        model_name=model_name,
        batch_size=batch_size,
    )
    if progress_callback is None and total_items is None and cache_key in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[cache_key]

    if backend == "hashing":
        embedder = HashingEmbedder(n_features=hashing_features)
    elif backend == "sentence_transformers":
        if not model_name:
            raise ValueError("model_name is required for sentence_transformers embeddings.")
        embedder = SentenceTransformerEmbedder(
            model_name=model_name,
            batch_size=batch_size,
            progress_callback=progress_callback,
            total_items=total_items,
            progress_interval_batches=progress_interval_batches,
        )
    else:
        raise ValueError(f"Unsupported embedding backend: {backend}")

    if progress_callback is None and total_items is None:
        _EMBEDDER_CACHE[cache_key] = embedder
    return embedder


def _build_embedder_cache_key(
    backend: str,
    hashing_features: int,
    model_name: str | None,
    batch_size: int,
) -> tuple[Any, ...]:
    """Build a cache key that is stable for real runs and test-friendly for monkeypatching."""
    key: tuple[Any, ...] = (backend, hashing_features, model_name, batch_size)
    if backend != "sentence_transformers":
        return key
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        return key
    return (
        *key,
        id(getattr(AutoTokenizer, "from_pretrained", None)),
        id(getattr(AutoModel, "from_pretrained", None)),
    )
