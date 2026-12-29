"""Nemotron-3 dense embeddings for M3D seed retrieval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

NAME = "nvidia/Nemotron-3-Embed-8B"
WIDTH = 4096
FILES = {
    "config.json": "477b576bb187d03a936e0136a54fc4835adf86483ce9361d5f1d87373fe51968",
    "tokenizer.json": "797410dfb649a5b9ba92bc4fef7dbf4022d00e73de6867c4ac199a8846439421",
    "tokenizer_config.json": "7bbb77c55282bc679b86d21a1b3953ed8d5d63aaf75f10800c20596eab30b980",
    "model.safetensors.index.json": "7351665437207bfe7e295286ad2ab93a3a8439629a8513502df1a4379972276c",
    "model-00001-of-00004.safetensors": "9f76c1359913d8bd47a00b84fa00e078369beed6eee4eec8bcd9662b59f79257",
    "model-00002-of-00004.safetensors": "3b6a31ecd38827c15c86645477f3384d2389940adac6c73d5ffbd1fd924bf4bc",
    "model-00003-of-00004.safetensors": "46321d661b89b96ec19f62aa526561c9b39b4f2847168ef617737429da4901c2",
    "model-00004-of-00004.safetensors": "eb9b7f0e415cc4fb6b744cdcf45f03a623d7e9a1da625a7cab2b32323658dccc",
}


def identity(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def verify_checkpoint(root):
    root = Path(root)
    if (
        not root.is_dir()
        or (root / "model.safetensors").exists()
        or (root / "adapter_config.json").exists()
    ):
        raise ValueError("Expected the original sharded Nemotron BF16 directory")
    for name, expected in FILES.items():
        digest = hashlib.sha256()
        with (root / name).open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Nemotron checkpoint mismatch: " + name)
    return identity(FILES)


def validate_vectors(values, count, width):
    import numpy as np

    if values.shape != (count, width) or not np.isfinite(values).all():
        raise ValueError("Invalid embedding dimensions or non-finite values")
    norms = np.linalg.norm(values, axis=1)
    if not np.allclose(norms, 1.0, atol=0.02):
        raise ValueError("Expected normalized Nemotron vectors")


def validate_study_index(seed):
    if seed.encoder_name != NAME or seed.encoder_digest != identity(FILES):
        raise ValueError("Only the pinned Nemotron-3-Embed-8B checkpoint is supported")
    for table in (seed.node_index, seed.paper_index):
        if (
            not isinstance(table.encoder, TransformersNemotronEncoder)
            or table.encoder.digest != seed.encoder_digest
        ):
            raise ValueError("Incorrect query encoder")
        validate_vectors(table.embeddings, len(table.documents), WIDTH)


class TransformersNemotronEncoder:
    """Average-pooled, L2-normalized Nemotron-3 embedding encoder."""

    model_name = NAME
    width = WIDTH

    def __init__(
        self,
        model_path: Path | str,
        *,
        device: str = "cuda",
        batch_size: int = 32,
        max_length: int = 512,
        local_files_only: bool = True,
    ) -> None:
        self.digest = verify_checkpoint(model_path)
        import torch
        from transformers import AutoModel, AutoTokenizer

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if max_length != 512 or not local_files_only:
            raise ValueError(
                "Use local study weights and original 512-token encoder input"
            )
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; no silent fallback")
        self.encoder_id = ":".join(
            [NAME, "average-l2-query-passage-512", self.device.type, self.digest]
        )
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
            use_safetensors=True,
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()
        if self.model.config.hidden_size != WIDTH or self.model.config.is_causal:
            raise ValueError("Unexpected checkpoint architecture")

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
                batch = [
                    f"{prefix}{text}" for text in texts[start : start + self.batch_size]
                ]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                output = self.model(**encoded)
                embeddings = self._average_pool(
                    output.last_hidden_state,
                    encoded["attention_mask"],
                )
                embeddings = self.torch.nn.functional.normalize(embeddings, p=2, dim=1)
                batches.append(embeddings.float().cpu().numpy())
        if not batches:
            return np.empty((0, 0), dtype=np.float32)
        result = np.concatenate(batches, axis=0).astype(np.float32, copy=False)
        validate_vectors(result, len(texts), WIDTH)
        return result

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
            f"{document.document_id}\t{document.text}" for document in self.documents
        )
        self.fingerprint = hashlib.sha256(
            f"{encoder_id}\n{source}".encode("utf-8")
        ).hexdigest()
        self.embeddings = None
        if cache_path and cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as cached:
                if str(cached["fingerprint"].item()) != self.fingerprint:
                    raise ValueError(
                        "Embedding index mismatch: use a new cache directory"
                    )
                self.embeddings = cached["embeddings"].astype(np.float32, copy=False)
                if getattr(encoder, "width", None):
                    validate_vectors(self.embeddings, len(documents), encoder.width)
                    if (
                        "checksum" not in cached
                        or cached["checksum"].item()
                        != hashlib.sha256(self.embeddings).hexdigest()
                    ):
                        raise ValueError("Embedding cache checksum mismatch")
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
                if getattr(encoder, "width", None):
                    validate_vectors(self.embeddings, len(documents), encoder.width)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache_path.with_suffix(cache_path.suffix + ".tmp.npz")
                np.savez_compressed(
                    temporary,
                    fingerprint=np.asarray(self.fingerprint),
                    embeddings=self.embeddings,
                    checksum=np.asarray(hashlib.sha256(self.embeddings).hexdigest()),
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
