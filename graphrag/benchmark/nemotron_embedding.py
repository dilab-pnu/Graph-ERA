"""Nemotron-3 dense embeddings for M3D seed retrieval."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence


class TransformersNemotronEncoder:
    """Average-pooled, L2-normalized Nemotron-3 embedding encoder."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        device: str = "cuda",
        batch_size: int = 32,
        max_length: int = 512,
        local_files_only: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if max_length < 1:
            raise ValueError("max_length must be positive")
        self.torch = torch
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            padding_side="left",
            local_files_only=local_files_only,
        )
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            model_path,
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()

    def _average_pool(self, hidden_states: Any, attention_mask: Any) -> Any:
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        return summed / counts

    def _encode(self, texts: Sequence[str], prefix: str) -> Any:
        import numpy as np

        batches = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = [f"{prefix}{text}" for text in texts[start:start + self.batch_size]]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {
                    key: value.to(self.device) for key, value in encoded.items()
                }
                output = self.model(**encoded)
                embeddings = self._average_pool(
                    output.last_hidden_state,
                    encoded["attention_mask"],
                )
                embeddings = self.torch.nn.functional.normalize(
                    embeddings, p=2, dim=1
                )
                batches.append(embeddings.float().cpu().numpy())
        if not batches:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(batches, axis=0).astype(np.float32, copy=False)

    def encode_documents(self, texts: Sequence[str]) -> Any:
        return self._encode(texts, "passage: ")

    def encode_queries(self, texts: Sequence[str]) -> Any:
        return self._encode(texts, "query: ")


class DenseEmbeddingIndex:
    """Cosine-similarity index with a fingerprint-checked embedding cache."""

    def __init__(
        self,
        documents: Sequence[Any],
        encoder: Any,
        *,
        cache_path: Path | None = None,
        candidate_depth: int = 256,
        encoder_id: str = "",
    ) -> None:
        import numpy as np

        if not documents:
            raise ValueError("dense embedding retrieval requires at least one document")
        if candidate_depth < 1:
            raise ValueError("candidate_depth must be positive")
        self.documents = list(documents)
        self.encoder = encoder
        self.candidate_depth = candidate_depth
        self.query_cache: dict[str, Any] = {}
        source = "\n".join(
            f"{document.document_id}\t{document.text}"
            for document in self.documents
        )
        self.fingerprint = hashlib.sha256(
            f"{encoder_id}\n{source}".encode("utf-8")
        ).hexdigest()
        self.embeddings = None
        if cache_path and cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as cached:
                if str(cached["fingerprint"].item()) == self.fingerprint:
                    self.embeddings = cached["embeddings"].astype(
                        np.float32, copy=False
                    )
        if self.embeddings is None:
            unique_texts = list(
                dict.fromkeys(document.text for document in self.documents)
            )
            unique_embeddings = encoder.encode_documents(unique_texts)
            if len(unique_embeddings) != len(unique_texts):
                raise ValueError(
                    "embedding encoder returned a different number of rows than inputs"
                )
            by_text = {
                text: unique_embeddings[index]
                for index, text in enumerate(unique_texts)
            }
            self.embeddings = np.stack(
                [by_text[document.text] for document in self.documents]
            ).astype(np.float32, copy=False)
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache_path.with_suffix(cache_path.suffix + ".tmp.npz")
                np.savez_compressed(
                    temporary,
                    fingerprint=np.asarray(self.fingerprint),
                    embeddings=self.embeddings,
                )
                temporary.replace(cache_path)
        if self.embeddings is None:
            raise RuntimeError("embedding index initialization failed")
        if len(self.embeddings) != len(self.documents):
            raise ValueError(
                "embedding cache row count does not match the indexed documents"
            )

    def scores(
        self, query: str, allowed_indices: set[int] | None = None
    ) -> dict[int, float]:
        import numpy as np

        if query not in self.query_cache:
            self.query_cache[query] = self.encoder.encode_queries([query])[0]
        query_embedding = self.query_cache[query]
        if allowed_indices is None:
            indices = np.arange(len(self.documents), dtype=np.int64)
        else:
            indices = np.asarray(sorted(allowed_indices), dtype=np.int64)
        if not len(indices):
            return {}
        embeddings = self.embeddings
        if embeddings is None:
            raise RuntimeError("embedding index is not initialized")
        similarities = embeddings[indices] @ query_embedding
        depth = min(self.candidate_depth, len(indices))
        selected = (
            np.argpartition(similarities, -depth)[-depth:]
            if depth < len(indices)
            else np.arange(len(indices))
        )
        ranked = sorted(
            (
                (int(indices[position]), float(similarities[position]))
                for position in selected
            ),
            key=lambda item: (-item[1], item[0]),
        )
        return dict(ranked[:depth])

    def top(
        self,
        query: str,
        *,
        top_k: int,
        allowed_indices: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        return list(self.scores(query, allowed_indices).items())[:top_k]
