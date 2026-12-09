"""Lazy wrapper around a sentence-transformers model.

The model (and torch) is only imported and loaded on first use so the bot
starts fast and keeps working when the semantic dependencies are missing.

Batches are formed by token budget instead of row count: texts are
sorted by token length and packed so that rows x padded length stays
under ``EMBEDDING_TOKEN_BUDGET``. Chat messages are mostly a dozen
tokens with rare 512-token pastes; a fixed row count pads a whole batch
to its longest member, which on MPS made the caching allocator grow to
tens of gigabytes and wasted most of the compute on padding.

Every batch is then padded to a bucketed shape: the sequence length up
to a power of two (at least ``MIN_BUCKET_LENGTH``, at most the model's
limit) and the row count up to a power of two. PyTorch's MPS backend
compiles and keeps an MPSGraph for every distinct input shape and never
frees them; with free-form shapes a long-running bot accumulated about
11,000 compiled graphs and roughly 9 GB of memory."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from ..config import Config

EMBEDDING_DIMENSIONS = 384
MIN_BUCKET_LENGTH = 16


def _next_power_of_two(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


def bucket_length(tokens: int, max_length: int) -> int:
    """Padded sequence length for a batch whose longest row has ``tokens``."""
    return min(max(_next_power_of_two(tokens), MIN_BUCKET_LENGTH), max_length)


def bucket_rows(rows: int, cap: int) -> int:
    """Padded row count for a batch of ``rows`` (never above ``cap``,
    which must be at least ``rows``)."""
    return min(_next_power_of_two(rows), cap)


class Embedder:
    def __init__(self, config: "Config") -> None:
        self._config = config
        self._model = None
        self._lock = asyncio.Lock()
        self._encode_lock = asyncio.Lock()
        self._import_error: str | None = None
        # E5-family models are trained with these input prefixes.
        self._is_e5 = "e5" in config.embedding_model.lower()

    @property
    def dimensions(self) -> int:
        return EMBEDDING_DIMENSIONS

    @property
    def device(self):
        return None if self._model is None else self._model.device

    async def available(self) -> bool:
        try:
            await self._ensure_model()
            return True
        except RuntimeError:
            return False

    async def _ensure_model(self):
        if self._model is not None:
            return self._model
        async with self._lock:
            if self._model is not None:
                return self._model
            if self._import_error is not None:
                raise RuntimeError(self._import_error)

            name = self._config.embedding_model

            def load():
                from sentence_transformers import SentenceTransformer

                return SentenceTransformer(
                    name, device=self._config.embedding_device
                )

            started = time.perf_counter()
            try:
                model = await asyncio.to_thread(load)
            except ImportError as exc:
                self._import_error = (
                    "Semantic dependencies are not installed"
                    f" ({exc}); install sentence-transformers to enable"
                    " semantic features."
                )
                raise RuntimeError(self._import_error) from exc
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load embedding model {name}: {exc}"
                ) from exc

            get_dimension = getattr(
                model,
                "get_embedding_dimension",
                model.get_sentence_embedding_dimension,
            )
            dimensions = get_dimension()
            if dimensions is not None and dimensions != EMBEDDING_DIMENSIONS:
                self._import_error = (
                    f"Embedding model {name} produces {dimensions}"
                    f" dimensions but the schema requires"
                    f" {EMBEDDING_DIMENSIONS}; configure a"
                    f" {EMBEDDING_DIMENSIONS}-dimension model."
                )
                raise RuntimeError(self._import_error)

            print(
                f"Loaded embedding model {name} on {model.device} in"
                f" {time.perf_counter() - started:.1f}s"
            )
            self._model = model
            return model

    def _encode_sync(self, model, inputs: list[str]) -> "np.ndarray":
        import numpy as np

        max_length = model.max_seq_length or 512
        lengths = np.fromiter(
            (
                min(len(ids), max_length)
                for ids in model.tokenizer(
                    inputs,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=max_length,
                )["input_ids"]
            ),
            dtype=np.int64,
            count=len(inputs),
        )
        budget = self._config.embedding_token_budget
        max_rows = self._config.embedding_batch_size
        order = np.argsort(lengths, kind="stable")
        out = np.empty((len(inputs), EMBEDDING_DIMENSIONS), dtype=np.float32)
        start = 0
        while start < len(order):
            end = start + 1
            # Sorted ascending, so the last row sets the padded length.
            while (
                end < len(order)
                and end - start < max_rows
                and (end - start + 1)
                * bucket_length(int(lengths[order[end]]), max_length)
                <= budget
            ):
                end += 1
            rows = order[start:end]
            length = bucket_length(int(lengths[rows[-1]]), max_length)
            row_cap = max(len(rows), min(max_rows, budget // length))
            padded_rows = bucket_rows(len(rows), row_cap)
            batch = [inputs[i] for i in rows]
            # Filler rows repeat a real input; their outputs are dropped.
            batch += [batch[0]] * (padded_rows - len(rows))
            out[rows] = model.encode(
                batch,
                batch_size=padded_rows,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
                processing_kwargs={
                    "text": {"padding": "max_length", "max_length": length}
                },
            )[: len(rows)]
            start = end
        return out

    async def _encode(self, texts: list[str], prefix: str) -> "np.ndarray":
        model = await self._ensure_model()
        inputs = [prefix + text for text in texts]
        # One encode at a time: concurrent MPS work only adds memory.
        async with self._encode_lock:
            return await asyncio.to_thread(self._encode_sync, model, inputs)

    async def encode_passages(self, texts: list[str]) -> "np.ndarray":
        prefix = "passage: " if self._is_e5 else ""
        return await self._encode(texts, prefix)

    async def encode_query(self, text: str) -> "np.ndarray":
        prefix = "query: " if self._is_e5 else ""
        result = await self._encode([text], prefix)
        return result[0]

    def release_memory(self) -> None:
        """Return cached accelerator memory to the system after bulk work."""
        if self._model is None:
            return
        try:
            import torch

            device = str(self._model.device)
            if device.startswith("mps"):
                torch.mps.empty_cache()
            elif device.startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"Could not release accelerator memory: {exc}")


_embedder: Embedder | None = None


def get_embedder(config: "Config") -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder(config)
    return _embedder
