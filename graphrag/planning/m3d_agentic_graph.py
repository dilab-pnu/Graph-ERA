#!/usr/bin/env python3
"""Graph tools for the finalized M3D Agentic GraphRAG policy.

The environment receives only a natural-language question and a frozen property
graph. It does not receive benchmark levels, target node types, gold paths, or a
retrieval-versus-reasoning mode. The LLM controls search, expansion, evidence
acceptance, pruning, and termination through a small graph-tool interface.
"""

from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

from nemotron_embedding import DenseEmbeddingIndex, TransformersNemotronEncoder


ADMIN_FIELDS = {
    "analysis_readiness",
    "atomic_occurrence_index",
    "evidence_count",
    "evidence_ids",
    "evidence_mode",
    "evidence_page",
    "evidence_quote",
    "evidence_score",
    "grounding_status",
    "match_details",
    "paper_id",
    "recommended_analysis_use",
    "source_pdf",
    "source_row_count",
    "source_text_status",
}


def read_csv(
    path: Path, required_columns: Sequence[str] = ()
) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"required CSV file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        missing = sorted(set(required_columns) - fieldnames)
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        return list(reader)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number} contains invalid JSON"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            rows.append(row)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def split_ids(value: str) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                normalized
                for item in re.split(r"[;|,]", value)
                if (normalized := item.strip())
            }
        )
    )


def strip_html(value: Any) -> str:
    return re.sub(r"<[^>]+>", "", str(value)).strip()


def normalize_text(value: Any) -> str:
    value = unicodedata.normalize("NFKC", strip_html(value)).lower()
    replacements = {
        "≤": " less_equal ",
        "≥": " greater_equal ",
        "<": " less_than ",
        ">": " greater_than ",
        "°": " degree ",
        "µ": "u",
        "μ": "u",
        "−": "-",
        "–": "-",
        "—": "-",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    return re.sub(r"\s+", " ", value).strip()


def tokenize(value: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_text(value))


def compact(value: Any) -> str:
    return "".join(tokenize(value))


def shortened(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def render_properties(properties: dict[str, Any], limit: int | None = 520) -> str:
    parts: list[str] = []
    for key, value in sorted(properties.items()):
        if key in ADMIN_FIELDS or value in (None, "", [], {}):
            continue
        rendered = (
            json.dumps(value, ensure_ascii=False, sort_keys=True)
            if isinstance(value, (list, dict))
            else str(value)
        )
        parts.append(f"{key}={rendered}")
    text = "; ".join(parts)
    return text if limit is None else shortened(text, limit)


@dataclass(frozen=True)
class SearchDocument:
    document_id: str
    text: str
    node_id: str | None = None
    paper_id: str | None = None


@dataclass(frozen=True)
class NodeSearchHit:
    node_id: str
    score: float
    query: str
    paper_id: str | None
    match_type: str
    matched_queries: tuple[str, ...] = ()
    content_matched_queries: tuple[str, ...] = ()
    provenance_matched_queries: tuple[str, ...] = ()
    node_query_coverage: int = 0
    paper_query_coverage: int = 0


class SearchIndex(Protocol):
    """Common interface implemented by lexical and dense retrieval indexes."""

    def scores(
        self, query: str, allowed_indices: set[int] | None = None
    ) -> dict[int, float]: ...


class BM25Index:
    """Small deterministic Okapi BM25 implementation."""

    def __init__(
        self,
        documents: Sequence[SearchDocument],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not documents:
            raise ValueError("BM25 requires at least one document")
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, document in enumerate(self.documents):
            counts = Counter(tokenize(document.text))
            self.lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                self.postings[term].append((index, frequency))
        self.average_length = sum(self.lengths) / max(1, len(self.lengths))
        count = len(self.documents)
        self.idf = {
            term: math.log(
                1.0 + (count - len(posting) + 0.5) / (len(posting) + 0.5)
            )
            for term, posting in self.postings.items()
        }

    def scores(
        self, query: str, allowed_indices: set[int] | None = None
    ) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        query_counts = Counter(tokenize(query))
        for term, query_frequency in query_counts.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, term_frequency in self.postings[term]:
                if allowed_indices is not None and index not in allowed_indices:
                    continue
                length_norm = 1.0 - self.b + self.b * (
                    self.lengths[index] / max(self.average_length, 1e-9)
                )
                scores[index] += (
                    idf
                    * (
                        term_frequency
                        * (self.k1 + 1.0)
                        / (term_frequency + self.k1 * length_norm)
                    )
                    * (1.0 + math.log1p(query_frequency))
                )
        return dict(scores)

    def top(
        self,
        query: str,
        *,
        top_k: int,
        allowed_indices: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        scores = self.scores(query, allowed_indices)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]


RRF_K = 60.0
RRF_RANK_DEPTH = 256
CONTROLLER_CANDIDATE_LIMIT = 30
DEFAULT_MAX_SEED_NODES = 20
SEED_FUSION_METHODS = ("rrf", "normalized_combsum")
SEED_RETRIEVAL_BACKENDS = ("bm25", "dense_embedding")
DEFAULT_SEED_RETRIEVAL_BACKEND = "dense_embedding"


class PropertyGraphStore:
    """Read-only property graph plus configurable seed-retrieval profiles."""

    def __init__(
        self,
        kg_release: Path,
        *,
        seed_fusion: str = "rrf",
        seed_retrieval_backend: str = DEFAULT_SEED_RETRIEVAL_BACKEND,
        embedding_model: Path | str | None = None,
        embedding_device: str = "cuda",
        embedding_batch_size: int = 32,
        embedding_max_length: int = 512,
        embedding_cache_dir: Path | None = None,
        embedding_encoder: Any | None = None,
    ) -> None:
        if seed_fusion not in SEED_FUSION_METHODS:
            raise ValueError(f"unsupported seed fusion method: {seed_fusion}")
        if seed_retrieval_backend not in SEED_RETRIEVAL_BACKENDS:
            raise ValueError(
                f"unsupported seed retrieval backend: {seed_retrieval_backend}"
            )
        self.kg_release = kg_release
        self.seed_fusion = seed_fusion
        self.seed_retrieval_backend = seed_retrieval_backend
        origin_path = kg_release / "provenance" / "node_origins.csv"
        if not origin_path.exists():
            origin_path = kg_release / "audit" / "node_origins.csv"
        origin_rows = read_csv(origin_path, ("node_id", "paper_ids"))
        origin_ids = [
            str(row.get("node_id") or "").strip() for row in origin_rows
        ]
        if any(not node_id for node_id in origin_ids):
            raise ValueError(f"{origin_path} contains an empty node_id")
        if len(origin_ids) != len(set(origin_ids)):
            raise ValueError(f"{origin_path} contains duplicate node_id values")
        self.origins = {
            str(row.get("node_id") or "").strip(): split_ids(
                row.get("paper_ids", "")
            )
            for row in origin_rows
        }
        self.nodes: dict[str, dict[str, Any]] = {}
        node_path = kg_release / "nodes.csv"
        node_rows = read_csv(
            node_path,
            ("node_id", "node_type", "display_label", "properties_json"),
        )
        for row_number, row in enumerate(node_rows, start=2):
            node_id = str(row.get("node_id") or "").strip()
            if not node_id:
                raise ValueError(f"{node_path}:{row_number} has an empty node_id")
            if node_id in self.nodes:
                raise ValueError(f"{node_path} contains duplicate node_id {node_id!r}")
            if not str(row.get("node_type") or "").strip():
                raise ValueError(f"{node_path}:{row_number} has an empty node_type")
            if not str(row.get("display_label") or "").strip():
                raise ValueError(
                    f"{node_path}:{row_number} has an empty display_label"
                )
            try:
                properties = json.loads(row.get("properties_json") or "{}")
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{node_path}:{row_number} has invalid properties_json"
                ) from exc
            if not isinstance(properties, dict):
                raise ValueError(
                    f"{node_path}:{row_number} properties_json must be an object"
                )
            self.nodes[node_id] = {
                **row,
                "node_id": node_id,
                "properties": properties,
                "paper_ids": self.origins.get(node_id, ()),
            }
        if not self.nodes:
            raise ValueError(f"{node_path} contains no graph nodes")
        unknown_origin_nodes = sorted(set(self.origins) - set(self.nodes))
        if unknown_origin_nodes:
            sample = unknown_origin_nodes[:5]
            raise ValueError(
                f"{origin_path} references unknown node IDs: {sample}"
            )

        self.paper_meta: dict[str, dict[str, str]] = {}
        for node in self.nodes.values():
            properties = node["properties"]
            node_paper_ids = node["paper_ids"]
            if len(node_paper_ids) != 1 or not properties.get("title"):
                continue
            self.paper_meta[node_paper_ids[0]] = {
                "title": strip_html(properties.get("title", node["display_label"])),
                "year": str(properties.get("year", "")),
                "doi": str(properties.get("doi", "")),
            }

        self.relationships: dict[str, dict[str, Any]] = {}
        self.adjacency: dict[str, list[tuple[str, str]]] = defaultdict(list)
        relationship_path = kg_release / "relationships.csv"
        relationship_rows = read_csv(
            relationship_path,
            (
                "relationship_id",
                "source_id",
                "target_id",
                "relation",
                "properties_json",
            ),
        )
        for row_number, row in enumerate(relationship_rows, start=2):
            relationship_id = str(row.get("relationship_id") or "").strip()
            if not relationship_id:
                raise ValueError(
                    f"{relationship_path}:{row_number} has an empty relationship_id"
                )
            if relationship_id in self.relationships:
                raise ValueError(
                    f"{relationship_path} contains duplicate relationship_id "
                    f"{relationship_id!r}"
                )
            source_id = str(row.get("source_id") or "").strip()
            target_id = str(row.get("target_id") or "").strip()
            relation = str(row.get("relation") or "").strip()
            if not relation:
                raise ValueError(
                    f"{relationship_path}:{row_number} has an empty relation"
                )
            missing_nodes = [
                node_id
                for node_id in (source_id, target_id)
                if node_id not in self.nodes
            ]
            if missing_nodes:
                raise ValueError(
                    f"{relationship_path}:{row_number} references unknown nodes: "
                    f"{missing_nodes}"
                )
            source = self.nodes[source_id]
            target = self.nodes[target_id]
            source_papers = set(source["paper_ids"])
            target_papers = set(target["paper_ids"])
            shared = source_papers & target_papers
            paper_ids = tuple(sorted(shared or source_papers or target_papers))
            try:
                relationship_properties = json.loads(
                    row.get("properties_json") or "{}"
                )
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{relationship_path}:{row_number} has invalid properties_json"
                ) from exc
            if not isinstance(relationship_properties, dict):
                raise ValueError(
                    f"{relationship_path}:{row_number} properties_json must be an object"
                )
            record = {
                **row,
                "relationship_id": relationship_id,
                "source_id": source_id,
                "target_id": target_id,
                "relation": relation,
                "properties": relationship_properties,
                "paper_ids": paper_ids,
            }
            self.relationships[relationship_id] = record
            self.adjacency[source_id].append((target_id, relationship_id))
            self.adjacency[target_id].append((source_id, relationship_id))
        if not self.relationships:
            raise ValueError(f"{relationship_path} contains no graph relationships")

        # Seed retrieval uses paper-scoped views of canonical KG nodes. A shared
        # node is indexed once per paper provenance, but graph identity remains
        # the original node_id. Neighbor labels and relation signatures are
        # deliberately excluded; graph structure is inspected only after the
        # controller selects a seed.
        self.node_documents: list[SearchDocument] = []
        for node_id, node in sorted(self.nodes.items()):
            intrinsic_fields = [
                node["node_type"].replace("_", " "),
                strip_html(node["display_label"]),
                render_properties(node["properties"], limit=2400),
            ]
            document_paper_ids: tuple[str | None, ...] = (
                node["paper_ids"] or (None,)
            )
            for paper_id in document_paper_ids:
                scope_key = paper_id or "__unscoped__"
                document_id = f"{node_id}@@{scope_key}"
                document = SearchDocument(
                    document_id=document_id,
                    text=" ; ".join(value for value in intrinsic_fields if value),
                    node_id=node_id,
                    paper_id=paper_id,
                )
                self.node_documents.append(document)
        self.paper_documents = [
            SearchDocument(
                document_id=paper_id,
                text=" ; ".join(
                    value
                    for value in (
                        metadata.get("title", ""),
                        metadata.get("year", ""),
                        metadata.get("doi", ""),
                    )
                    if value
                ),
                paper_id=paper_id,
            )
            for paper_id, metadata in sorted(self.paper_meta.items())
        ]
        if seed_retrieval_backend == "dense_embedding":
            encoder = embedding_encoder
            if encoder is None:
                if embedding_model is None:
                    raise ValueError(
                        "embedding_model is required for dense embedding retrieval"
                    )
                encoder = TransformersNemotronEncoder(
                    embedding_model,
                    device=embedding_device,
                    batch_size=embedding_batch_size,
                    max_length=embedding_max_length,
                )
            encoder_id = (
                "nemotron3_average_pool_query_passage::"
                f"{embedding_model or type(encoder).__name__}::"
                f"max_length={embedding_max_length}"
            )
            self.node_index: SearchIndex = DenseEmbeddingIndex(
                self.node_documents,
                encoder,
                cache_path=(
                    embedding_cache_dir / "node_embeddings.npz"
                    if embedding_cache_dir
                    else None
                ),
                candidate_depth=RRF_RANK_DEPTH,
                encoder_id=encoder_id,
            )
            self.paper_index: SearchIndex = DenseEmbeddingIndex(
                self.paper_documents,
                encoder,
                cache_path=(
                    embedding_cache_dir / "paper_embeddings.npz"
                    if embedding_cache_dir
                    else None
                ),
                candidate_depth=RRF_RANK_DEPTH,
                encoder_id=encoder_id,
            )
        else:
            self.node_index = BM25Index(self.node_documents)
            self.paper_index = BM25Index(self.paper_documents)
        fusion_policy = (
            {
                "query_fusion": (
                    f"provenance_aware_{seed_retrieval_backend}_dense_rank_rrf_only"
                ),
                "rrf_k": int(RRF_K),
            }
            if seed_fusion == "rrf"
            else {
                "query_fusion": (
                    f"provenance_aware_{seed_retrieval_backend}_normalized_combsum"
                ),
                "score_normalization": (
                    "per_query_top_depth_minmax"
                    if seed_retrieval_backend == "dense_embedding"
                    else "per_query_per_index_max"
                ),
            }
        )
        self.seed_retrieval_policy = {
            "backend": seed_retrieval_backend,
            "index_unit": "canonical_node_x_single_paper_provenance",
            "canonical_graph_nodes_unchanged": True,
            **fusion_policy,
            "per_query_rank_depth": RRF_RANK_DEPTH,
            "final_candidate_limit": CONTROLLER_CANDIDATE_LIMIT,
            "rank_list_weights": {
                "node_content": 1.0,
                "paper_provenance": 1.0,
            },
            "exact_match_bonus": False,
            "post_fusion_diversity_reranking": False,
            "query_role_classifier": False,
            "node_index_fields": [
                "node_type",
                "display_label",
                "non_administrative_node_properties",
            ],
            "paper_index_fields": [
                "single_paper_title",
                "single_paper_year",
                "single_paper_doi",
            ],
            "excluded_fields": [
                "incident_relation_signatures",
                "neighbor_labels",
                "neighbor_properties",
            ],
            "retrieval_document_count": len(self.node_documents),
            "canonical_node_count": len(self.nodes),
            "paper_document_count": len(self.paper_documents),
            "paper_scoped_document_count": sum(
                document.paper_id is not None for document in self.node_documents
            ),
            "unscoped_document_count": sum(
                document.paper_id is None for document in self.node_documents
            ),
        }
        if seed_retrieval_backend == "dense_embedding":
            self.seed_retrieval_policy.update(
                {
                    "embedding_model": str(embedding_model),
                    "embedding_device": embedding_device,
                    "embedding_batch_size": embedding_batch_size,
                    "embedding_max_length": embedding_max_length,
                    "embedding_pooling": "attention_masked_average",
                    "query_prefix": "query: ",
                    "document_prefix": "passage: ",
                    "similarity": "cosine_via_l2_normalized_dot_product",
                    "embedding_cache_dir": str(embedding_cache_dir or ""),
                }
            )

        self.edge_documents: list[SearchDocument] = []
        for relationship_id, edge in sorted(self.relationships.items()):
            source = self.nodes[edge["source_id"]]
            target = self.nodes[edge["target_id"]]
            paper_terms = [
                f"{self.paper_meta[paper_id]['title']} {self.paper_meta[paper_id]['year']}"
                for paper_id in edge["paper_ids"]
                if paper_id in self.paper_meta
            ]
            fields = [
                source["node_type"].replace("_", " "),
                strip_html(source["display_label"]),
                render_properties(source["properties"], limit=1400),
                edge["relation"].replace("_", " "),
                target["node_type"].replace("_", " "),
                strip_html(target["display_label"]),
                render_properties(target["properties"], limit=1400),
                render_properties(edge["properties"], limit=800),
                " ".join(paper_terms),
            ]
            self.edge_documents.append(
                SearchDocument(
                    relationship_id, " ; ".join(value for value in fields if value)
                )
            )
        self.edge_doc_index = {
            document.document_id: index
            for index, document in enumerate(self.edge_documents)
        }
        self.edge_index = BM25Index(self.edge_documents)

    def paper_titles(self, paper_ids: Iterable[str], limit: int = 3) -> list[str]:
        titles = []
        for paper_id in sorted(set(paper_ids)):
            metadata = self.paper_meta.get(paper_id)
            if metadata:
                titles.append(metadata["title"])
            if len(titles) >= limit:
                break
        return titles

    def prompt_label(self, node_id: str) -> str:
        node = self.nodes[node_id]
        label = strip_html(node["display_label"])
        prefix = node["node_type"].replace("_", " ")
        return label if compact(prefix) in compact(label) else f"{prefix} | {label}"

    def schema_summary(self) -> dict[str, Any]:
        properties: dict[str, set[str]] = defaultdict(set)
        relation_patterns: set[tuple[str, str, str]] = set()
        for node in self.nodes.values():
            properties[node["node_type"]].update(
                key for key in node["properties"] if key not in ADMIN_FIELDS
            )
        for edge in self.relationships.values():
            relation_patterns.add(
                (
                    self.nodes[edge["source_id"]]["node_type"],
                    edge["relation"],
                    self.nodes[edge["target_id"]]["node_type"],
                )
            )
        return {
            "node_types": {
                node_type: sorted(keys)
                for node_type, keys in sorted(properties.items())
            },
            "relation_patterns": [
                {"source": source, "relation": relation, "target": target}
                for source, relation, target in sorted(relation_patterns)
            ],
        }

    def search_nodes(
        self, queries: Sequence[str], *, top_k: int = CONTROLLER_CANDIDATE_LIMIT
    ) -> list[NodeSearchHit]:
        query_list = unique(str(q).strip() for q in queries if str(q).strip())
        if not query_list:
            return []
        if top_k < 1:
            raise ValueError("top_k must be positive")

        record_scores: dict[tuple[str, str | None], float] = defaultdict(float)
        record_queries: dict[tuple[str, str | None], set[str]] = defaultdict(set)
        paper_scores: dict[str, float] = defaultdict(float)
        paper_queries: dict[str, set[str]] = defaultdict(set)

        def dense_ranks(scores: dict[int, float]) -> list[tuple[int, float, int]]:
            ranked_scores = sorted(
                scores.items(), key=lambda item: (-item[1], item[0])
            )
            rows: list[tuple[int, float, int]] = []
            previous_score: float | None = None
            dense_rank = 0
            for index, score in ranked_scores:
                if previous_score is None or score != previous_score:
                    dense_rank += 1
                    previous_score = score
                if dense_rank > RRF_RANK_DEPTH:
                    break
                rows.append((index, score, dense_rank))
            return rows

        for query in query_list:
            content_rows = dense_ranks(self.node_index.scores(query))
            content_max = content_rows[0][1] if content_rows else 0.0
            content_min = content_rows[-1][1] if content_rows else 0.0

            for index, score, rank in content_rows:
                document = self.node_documents[index]
                if document.node_id is None:
                    continue
                scope = (document.node_id, document.paper_id)
                contribution = (
                    1.0 / (RRF_K + rank)
                    if self.seed_fusion == "rrf"
                    else self._normalized_seed_score(
                        score, content_min, content_max
                    )
                )
                record_scores[scope] += contribution
                record_queries[scope].add(query)

            provenance_rows = dense_ranks(self.paper_index.scores(query))
            provenance_max = provenance_rows[0][1] if provenance_rows else 0.0
            provenance_min = provenance_rows[-1][1] if provenance_rows else 0.0
            for index, score, rank in provenance_rows:
                paper_id = self.paper_documents[index].document_id
                contribution = (
                    1.0 / (RRF_K + rank)
                    if self.seed_fusion == "rrf"
                    else self._normalized_seed_score(
                        score, provenance_min, provenance_max
                    )
                )
                paper_scores[paper_id] += contribution
                paper_queries[paper_id].add(query)

        best_by_node: dict[str, NodeSearchHit] = {}
        for (node_id, scope_paper_id), node_score in record_scores.items():
            paper_score = paper_scores.get(scope_paper_id or "", 0.0)
            node_matches = record_queries[(node_id, scope_paper_id)]
            provenance_matches = paper_queries.get(scope_paper_id or "", set())
            matched_queries = tuple(
                query
                for query in query_list
                if query in node_matches or query in provenance_matches
            )
            hit = NodeSearchHit(
                node_id=node_id,
                score=node_score + paper_score,
                query=" || ".join(matched_queries),
                paper_id=scope_paper_id,
                match_type=(
                    f"provenance_aware_{self.seed_retrieval_backend}_rrf"
                    if self.seed_fusion == "rrf"
                    else (
                        f"provenance_aware_{self.seed_retrieval_backend}_"
                        "normalized_combsum"
                    )
                ),
                matched_queries=matched_queries,
                content_matched_queries=tuple(
                    query for query in query_list if query in node_matches
                ),
                provenance_matched_queries=tuple(
                    query for query in query_list if query in provenance_matches
                ),
                node_query_coverage=len(node_matches),
                paper_query_coverage=len(provenance_matches),
            )
            previous = best_by_node.get(node_id)
            hit_key = (
                hit.score,
                hit.paper_id or "",
            )
            previous_key = (
                previous.score,
                previous.paper_id or "",
            ) if previous else None
            if previous_key is None or hit_key > previous_key:
                best_by_node[node_id] = hit

        ranked = sorted(
            best_by_node.values(),
            key=lambda hit: (
                -hit.score,
                hit.node_id,
            ),
        )
        return ranked[:top_k]

    def _normalized_seed_score(
        self, score: float, minimum: float, maximum: float
    ) -> float:
        if self.seed_retrieval_backend == "dense_embedding":
            span = maximum - minimum
            return (score - minimum) / span if span > 1e-12 else 1.0
        return score / maximum if maximum > 0 else 0.0

    def rank_relationships(
        self, relationship_ids: Sequence[str], query: str
    ) -> list[tuple[str, float]]:
        allowed_indices = {
            self.edge_doc_index[relationship_id]
            for relationship_id in relationship_ids
            if relationship_id in self.edge_doc_index
        }
        score_by_index = self.edge_index.scores(query, allowed_indices)
        ranked = sorted(
            relationship_ids,
            key=lambda relationship_id: (
                -score_by_index.get(self.edge_doc_index[relationship_id], 0.0),
                relationship_id,
            ),
        )
        return [
            (
                relationship_id,
                score_by_index.get(self.edge_doc_index[relationship_id], 0.0),
            )
            for relationship_id in ranked
        ]


class UnifiedGraphEnvironment:
    """Question-specific working graph controlled by one LLM policy."""

    def __init__(
        self,
        graph: PropertyGraphStore,
        question: str,
        *,
        max_seed_nodes: int = DEFAULT_MAX_SEED_NODES,
        candidate_display_limit: int = CONTROLLER_CANDIDATE_LIMIT,
        path_batch_limit: int = 20,
    ) -> None:
        self.graph = graph
        self.question = question
        self.max_seed_nodes = max_seed_nodes
        self.candidate_display_limit = candidate_display_limit
        self.path_batch_limit = path_batch_limit

        self.node_to_handle: dict[str, str] = {}
        self.handle_to_node: dict[str, str] = {}
        self.candidate_scores: dict[str, NodeSearchHit] = {}
        self.candidate_order: list[str] = []
        self.seed_handles: list[str] = []
        self.working_handles: list[str] = []
        self.frontier_handles: list[str] = []
        self.parked_frontier_handles: list[str] = []

        self.option_map: dict[str, dict[str, Any]] = {}
        self.relation_option_ids: dict[tuple[str, str, str, str], str] = {}
        self.pending_paths: dict[str, dict[str, Any]] = {}
        self.pending_review_frontier: list[str] = []
        self.pending_expansion_sources: list[str] = []
        self.observed_candidate_provenance: dict[str, dict[str, Any]] = {}
        self.presented_relationship_ids: set[str] = set()
        self.rejected_relationship_ids: set[str] = set()
        self.active_relationship_ids: set[str] = set()
        self.evidence: list[dict[str, Any]] = []
        self.evidence_by_id: dict[str, dict[str, Any]] = {}

        self.active_information_need = question
        self.hypotheses: list[str] = []
        self.unresolved_questions: list[str] = [question]
        self.action_history: list[dict[str, Any]] = []
        self.search_pages: dict[str, dict[str, Any]] = {}
        self.search_cursors: dict[str, tuple[str, int]] = {}
        self.pending_search_candidate_handles: list[str] = []
        self.expansion_pages: dict[str, dict[str, Any]] = {}
        self.expansion_cursors: dict[str, tuple[str, int]] = {}
        self.expansion_page_history: list[dict[str, Any]] = []
        self.relation_coverage: dict[str, dict[str, Any]] = {}
        self.provenance_sets: dict[str, dict[str, Any]] = {}
        self.observed_paths: dict[str, dict[str, Any]] = {}
        self.path_status: dict[str, str] = {}
        self.terminated = False
        self.termination_reason = ""
        self.termination_detail = ""

    def _candidate_provenance_key(self, node_id: str) -> str:
        """Return one retrieval-scoped source key without changing graph identity."""
        hit = self.candidate_scores.get(node_id)
        if hit and hit.paper_id:
            return hit.paper_id
        paper_ids = self.graph.nodes[node_id]["paper_ids"]
        if len(paper_ids) == 1:
            return paper_ids[0]
        if paper_ids:
            return "shared:" + "|".join(paper_ids[:3])
        return "unscoped"

    def _provenance_diverse_order(self, node_ids: Sequence[str]) -> list[str]:
        """Surface one high-ranked representative per source before duplicates."""
        representatives: list[str] = []
        remaining: list[str] = []
        seen_sources: set[str] = set()
        for node_id in unique(node_ids):
            source = self._candidate_provenance_key(node_id)
            if source not in seen_sources:
                representatives.append(node_id)
                seen_sources.add(source)
            else:
                remaining.append(node_id)
        return representatives + remaining

    def candidate_provenance_groups(
        self, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Summarize visible candidates by retrieval provenance for navigation."""
        grouped: dict[str, list[str]] = defaultdict(list)
        for node_id in self.candidate_order:
            if node_id in self.candidate_scores:
                grouped[self._candidate_provenance_key(node_id)].append(node_id)
        active_papers = {
            paper_id
            for row in self.active_evidence()
            for paper_id in row.get("paper_ids", [])
        }
        working = set(self.working_handles)
        rows: list[dict[str, Any]] = []
        for source, node_ids in grouped.items():
            handles = [self.node_to_handle[node_id] for node_id in node_ids]
            paper_id = source if source in self.graph.paper_meta else ""
            content_queries = unique(
                query
                for node_id in node_ids
                for query in self.candidate_scores[node_id].content_matched_queries
            )
            provenance_queries = unique(
                query
                for node_id in node_ids
                for query in self.candidate_scores[node_id].provenance_matched_queries
            )
            if paper_id in active_papers:
                status = "evidence_accepted"
            elif any(handle in working for handle in handles):
                status = "selected_or_explored"
            else:
                status = "unexamined"
            rows.append(
                {
                    "paper_id": paper_id or source,
                    "paper_title": self.graph.paper_meta.get(paper_id, {}).get(
                        "title", ""
                    ),
                    "candidate_nodes": handles[:6],
                    "candidate_count": len(handles),
                    "content_matched_queries": content_queries,
                    "provenance_matched_queries": provenance_queries,
                    "status": status,
                }
            )
        return rows if limit is None else rows[:limit]

    def _node_handle(self, node_id: str) -> str:
        existing = self.node_to_handle.get(node_id)
        if existing:
            return existing
        handle = f"N{len(self.node_to_handle) + 1}"
        self.node_to_handle[node_id] = handle
        self.handle_to_node[handle] = node_id
        return handle

    def _node_public(self, handle: str, *, compact: bool = False) -> dict[str, Any]:
        node_id = self.handle_to_node[handle]
        node = self.graph.nodes[node_id]
        candidate = self.candidate_scores.get(node_id)
        score = candidate.score if candidate else 0.0
        trigger = candidate.query if candidate else "working graph"
        matched_paper = self.graph.paper_meta.get(
            candidate.paper_id if candidate and candidate.paper_id else ""
        )
        intrinsic_text = " ; ".join(
            value
            for value in (
                node["node_type"].replace("_", " "),
                strip_html(node["display_label"]),
                render_properties(node["properties"], limit=None),
            )
            if value
        )
        intrinsic_tokens = set(tokenize(intrinsic_text))
        content_query_matches = []
        if candidate:
            for query in candidate.matched_queries:
                query_tokens = set(tokenize(query))
                matched_tokens = sorted(query_tokens & intrinsic_tokens)
                content_query_matches.append(
                    {
                        "query": query,
                        "matched_token_count": len(matched_tokens),
                        "query_token_count": len(query_tokens),
                        "token_coverage": round(
                            len(matched_tokens) / max(1, len(query_tokens)), 3
                        ),
                    }
                )
        relation_types = {
            self.graph.relationships[relationship_id]["relation"]
            for _, relationship_id in self.graph.adjacency.get(node_id, [])
        }
        paper_limit = 1 if compact else 2
        paper_examples = self.graph.paper_titles(node["paper_ids"], limit=paper_limit)
        if matched_paper:
            paper_examples = unique(
                [matched_paper["title"], *paper_examples]
            )[:paper_limit]
        public = {
            "node": handle,
            "type": node["node_type"],
            "label": self.graph.prompt_label(node_id),
            "properties": render_properties(node["properties"], limit=None),
            "paper_count": len(node["paper_ids"]),
            "paper_ids": list(node["paper_ids"]),
            "paper_examples": paper_examples,
            "degree": len(self.graph.adjacency.get(node_id, [])),
            "relation_types": sorted(relation_types),
            "retrieval_query": trigger,
            "retrieval_match": candidate.match_type if candidate else "working_graph",
            "content_matched_queries": (
                list(candidate.content_matched_queries) if candidate else []
            ),
            "provenance_matched_queries": (
                list(candidate.provenance_matched_queries) if candidate else []
            ),
            "content_query_matches": content_query_matches,
            "node_query_coverage": (
                candidate.node_query_coverage if candidate else 0
            ),
            "paper_query_coverage": (
                candidate.paper_query_coverage if candidate else 0
            ),
        }
        if matched_paper:
            public["retrieval_provenance"] = {
                "title": matched_paper["title"],
                "year": matched_paper["year"],
            }
        if not compact:
            public["retrieval_score"] = round(score, 4)
        return public

    def _update_investigation(self, action: dict[str, Any]) -> None:
        update = action.get("state_update")
        if not isinstance(update, dict):
            return
        information_need = str(update.get("information_need", "")).strip()
        if information_need:
            self.active_information_need = information_need
        hypotheses = update.get("hypotheses")
        if isinstance(hypotheses, list):
            self.hypotheses = unique(
                shortened(value, 320)
                for value in hypotheses
                if str(value).strip()
            )[:8]
        unresolved = update.get("unresolved_questions")
        if isinstance(unresolved, list):
            self.unresolved_questions = unique(
                shortened(value, 320)
                for value in unresolved
                if str(value).strip()
            )[:10]

    def search(self, queries: Sequence[str], next_page: str = "") -> dict[str, Any]:
        queries = unique(str(query).strip() for query in queries if str(query).strip())
        if next_page:
            if next_page not in self.search_cursors:
                raise ValueError("search next_page must copy a visible cursor")
            key, offset = self.search_cursors[next_page]
            page = self.search_pages[key]
            queries = page["queries"]
        elif queries:
            key = json.dumps(queries, ensure_ascii=False)
            offset = 0
            if key not in self.search_pages:
                self.search_pages[key] = {
                    "queries": queries,
                    "hits": self.graph.search_nodes(queries, top_k=len(self.graph.nodes)),
                }
            page = self.search_pages[key]
        else:
            raise ValueError("search requires at least one non-empty query")
        ranked = page["hits"][offset:offset + self.candidate_display_limit]
        end = offset + len(ranked)
        cursor = ""
        if end < len(page["hits"]):
            cursor = next((c for c, scope in self.search_cursors.items()
                           if scope == (key, end)), "")
            if not cursor:
                cursor = f"S{len(self.search_cursors) + 1}"
                self.search_cursors[cursor] = (key, end)
        page["public"] = {"queries": queries, "first_rank": offset + 1 if ranked else 0,
                          "last_rank": end, "candidate_count": len(page["hits"]),
                          "next_page": cursor}
        before = set(self.candidate_scores)
        for hit in ranked:
            previous = self.candidate_scores.get(hit.node_id)
            if previous is None or hit.score > previous.score:
                self.candidate_scores[hit.node_id] = hit
            self._node_handle(hit.node_id)
        raw_current_order = unique(hit.node_id for hit in ranked)
        current_order = self._provenance_diverse_order(raw_current_order)
        previous_order = [
            node_id for node_id in self.candidate_order if node_id not in current_order
        ]
        retained = (current_order + previous_order)[: self.candidate_display_limit]
        protected = {
            self.handle_to_node[handle]
            for handle in [*self.seed_handles, *self.working_handles]
        }
        retained_set = set(retained) | protected
        self.candidate_scores = {
            node_id: score
            for node_id, score in self.candidate_scores.items()
            if node_id in retained_set
        }
        self.candidate_order = retained + sorted(protected - set(retained))
        new_handles = [
            self.node_to_handle[node_id]
            for node_id in retained
            if node_id not in before
        ]
        self.pending_search_candidate_handles = list(new_handles)
        return {
            "queries": queries,
            "search_page": page["public"],
            "candidate_count": len(retained),
            "new_candidates": [
                self._node_public(handle, compact=True) for handle in new_handles
            ],
            "presentation_order": "relevance_preserving_source_diversity",
        }

    def select_nodes(self, handles: Sequence[str]) -> dict[str, Any]:
        candidate_node_ids = set(self.candidate_scores)
        previous_working = set(self.working_handles)
        previous_frontier = list(self.frontier_handles)
        valid = unique(
            str(handle)
            for handle in handles
            if str(handle) in self.handle_to_node
            and (
                self.handle_to_node[str(handle)] in candidate_node_ids
                or str(handle) in self.working_handles
                or any(str(handle) in (p["from_handle"], p["to_handle"])
                       for p in self.observed_paths.values())
            )
        )
        if not valid:
            raise ValueError("select requires at least one valid candidate or working node")
        requested_valid = list(valid)
        valid = valid[: self.max_seed_nodes]
        for handle in valid:
            if handle not in self.seed_handles and handle not in self.working_handles:
                self.seed_handles.append(handle)
            if handle not in self.working_handles:
                self.working_handles.append(handle)
        if set(valid) & set(self.pending_search_candidate_handles):
            self.parked_frontier_handles = unique([
                *(handle for handle in previous_frontier if handle not in valid),
                *self.parked_frontier_handles,
            ])
        self.frontier_handles = valid
        self.pending_paths = {}
        self.pending_review_frontier = []
        self.pending_expansion_sources = []
        if set(valid) & set(self.pending_search_candidate_handles):
            self.pending_search_candidate_handles = []
        return {
            "selected_frontier": [self._node_public(handle) for handle in valid],
            "selection_truncated": len(requested_valid) > len(valid),
            "omitted_handles": requested_valid[len(valid) :],
            "new_working_nodes": [
                handle for handle in valid if handle not in previous_working
            ],
            "frontier_changed": valid != previous_frontier,
            "message": "Inspect relation groups before choosing an expansion.",
        }

    def resumable_frontier(self) -> list[dict[str, Any]]:
        """Return currently selectable earlier nodes, without exposing stale option IDs."""
        visited = self.active_relationship_ids | self.rejected_relationship_ids | self.presented_relationship_ids
        live = set(self.frontier_handles)
        rows = []
        for handle in self.parked_frontier_handles:
            if handle in live:
                continue
            node_id = self.handle_to_node[handle]
            remaining = {}
            for _, edge_id in self.graph.adjacency.get(node_id, []):
                if edge_id in visited:
                    continue
                edge = self.graph.relationships[edge_id]
                direction = "out" if edge["source_id"] == node_id else "in"
                key = (edge["relation"], direction)
                remaining[key] = remaining.get(key, 0) + 1
            if remaining:
                node = self.graph.nodes[node_id]
                rows.append({
                    "node": handle,
                    "label": shortened(self.graph.prompt_label(node_id), 112),
                    "paper_ids": node["paper_ids"],
                    "uninspected_relations": [
                        {"relation": rel, "direction": direction, "edge_count": count}
                        for (rel, direction), count in sorted(remaining.items())
                    ],
                })
            if len(rows) >= self.max_seed_nodes:
                break
        return rows

    def relation_options(self) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, str, str, str], list[tuple[str, str]]] = defaultdict(list)
        for handle in self.frontier_handles:
            node_id = self.handle_to_node[handle]
            for neighbor_id, relationship_id in self.graph.adjacency.get(node_id, []):
                edge = self.graph.relationships[relationship_id]
                direction = "out" if edge["source_id"] == node_id else "in"
                neighbor_type = self.graph.nodes[neighbor_id]["node_type"]
                grouped[(handle, edge["relation"], direction, neighbor_type)].append(
                    (neighbor_id, relationship_id)
                )
        self.option_map = {}
        public: list[dict[str, Any]] = []
        for key, pairs in sorted(grouped.items(), key=lambda item: item[0]):
            handle, relation, direction, neighbor_type = key
            # Keep a relation group's handle stable for this investigation.
            if key not in self.relation_option_ids:
                self.relation_option_ids[key] = f"R{len(self.relation_option_ids) + 1}"
            option_id = self.relation_option_ids[key]
            unique_neighbors = {neighbor_id for neighbor_id, _ in pairs}
            paper_ids = {
                paper_id
                for _, relationship_id in pairs
                for paper_id in self.graph.relationships[relationship_id]["paper_ids"]
            }
            unseen = [
                pair
                for pair in pairs
                if pair[1] not in self.active_relationship_ids
                and pair[1] not in self.rejected_relationship_ids
                and pair[1] not in self.presented_relationship_ids
            ]
            row = {
                "option": option_id,
                "from_node": handle,
                "relation": relation,
                "direction": direction,
                "neighbor_type": neighbor_type,
                "edge_count": len(pairs),
                "unique_neighbor_count": len(unique_neighbors),
                "paper_count": len(paper_ids),
                "unseen_edge_count": len(unseen),
                "examples": [
                    shortened(self.graph.prompt_label(node_id), 110)
                    for node_id in sorted(unique_neighbors)[:3]
                ],
                "pairs": pairs,
            }
            self.option_map[option_id] = row
            public.append({key: value for key, value in row.items() if key != "pairs"})
        return public

    def _path_public(self, path_id: str) -> dict[str, Any]:
        row = self.observed_paths.get(path_id) or self.pending_paths[path_id]
        return {
            "path": path_id,
            "from_node": row["from_handle"],
            "to_node": row["to_handle"],
            "relation": row["relation"],
            "direction": row["direction"],
            "source": row["source"],
            "target": row["target"],
            "source_properties": row["source_properties"],
            "target_properties": row["target_properties"],
            "edge_properties": row["edge_properties"],
            "paper_provenance": row["paper_provenance"],
            "paper_ids": row["paper_ids"],
            "matched_paper_ids": row.get("matched_paper_ids", []),
            "frontier_provenance_support": row["frontier_provenance_support"],
            "retrieval_score": row["retrieval_score"],
        }

    def _frontier_provenance_groups(self, limit: int = 12) -> list[dict[str, Any]]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for handle in self.frontier_handles:
            node_id = self.handle_to_node[handle]
            for paper_id in self.graph.nodes[node_id]["paper_ids"]:
                grouped[paper_id].append(handle)
        rows: list[dict[str, Any]] = [
            {
                "paper_id": paper_id,
                "paper_title": self.graph.paper_titles([paper_id], limit=1)[0],
                "supporting_nodes": unique(handles),
                "support_count": len(set(handles)),
            }
            for paper_id, handles in grouped.items()
            if len(set(handles)) >= 2
        ]
        rows.sort(key=lambda row: (-row["support_count"], row["paper_id"]))
        return rows[:limit]

    def _pending_provenance_groups(self, limit: int = 12) -> list[dict[str, Any]]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for path_id, row in self.pending_paths.items():
            for paper_id in row.get("matched_paper_ids") or row["paper_ids"]:
                grouped[paper_id].append(path_id)
        rows: list[dict[str, Any]] = []
        for paper_id, path_ids in grouped.items():
            from_nodes = {
                self.pending_paths[path_id]["from_handle"] for path_id in path_ids
            }
            if len(from_nodes) < 2:
                continue
            rows.append(
                {
                    "paper_id": paper_id,
                    "paper_title": self.graph.paper_titles([paper_id], limit=1)[0],
                    "candidate_paths": unique(path_ids),
                    "supporting_from_nodes": sorted(from_nodes),
                    "relations": sorted(
                        {
                            self.pending_paths[path_id]["relation"]
                            for path_id in path_ids
                        }
                    ),
                }
            )
        rows.sort(
            key=lambda row: (
                -len(row["supporting_from_nodes"]),
                row["paper_id"],
            )
        )
        return rows[:limit]

    def observed_provenance_groups(self, limit: int | None = None) -> list[dict[str, Any]]:
        rows = list(self.observed_candidate_provenance.values())
        rows.sort(
            key=lambda row: (
                -len(row["supporting_from_nodes"]),
                row["paper_id"],
            )
        )
        return rows if limit is None else rows[:limit]

    def rejected_observations(self) -> list[dict[str, Any]]:
        """Return graph observations rejected as positive answer evidence.

        These records remain factual graph observations and can justify excluding
        a candidate source, but they must never support a positive requirement or
        an answer item.
        """
        return [
            {
                "observation": path_id,
                "status": "rejected",
                "paper_ids": list(row["paper_ids"]),
                "from_node": row["from_handle"],
                "to_node": row["to_handle"],
                "relation": row["relation"],
                "source": row["source"],
                "target": row["target"],
                "source_properties": row["source_properties"],
                "target_properties": row["target_properties"],
                "edge_properties": row["edge_properties"],
            }
            for path_id, row in self.observed_paths.items()
            if self.path_status.get(path_id) == "rejected"
        ]

    def _new_expansion_cursor(self, page_key: str, offset: int) -> str:
        existing = next(
            (
                cursor
                for cursor, location in self.expansion_cursors.items()
                if location == (page_key, offset)
            ),
            "",
        )
        if existing:
            return existing
        cursor = f"X{len(self.expansion_cursors) + 1}"
        self.expansion_cursors[cursor] = (page_key, offset)
        return cursor

    def _public_provenance_set(self, handle: str) -> dict[str, Any]:
        row = self.provenance_sets[handle]
        return {
            "set": handle,
            "label": row["label"],
            "basis": row["basis"],
            "status": row["status"],
            "paper_count": len(row["paper_ids"]),
            "paper_ids": list(row["paper_ids"]),
            "paper_examples": self.graph.paper_titles(row["paper_ids"], limit=5),
            "source_items": list(row["source_items"]),
            "operation": row.get("operation", ""),
            "input_sets": list(row.get("input_sets", [])),
        }

    def collect_provenance(
        self, source: str, items: Sequence[str], label: str
    ) -> dict[str, Any]:
        source = str(source).strip().lower()
        items = unique(str(item) for item in items)
        paper_ids: set[str] = set()
        if source == "nodes":
            for handle in items:
                paper_ids.update(
                    self.graph.nodes[self.handle_to_node[handle]]["paper_ids"]
                )
            status = "candidate_navigation_set"
        elif source == "paths":
            for path_id in items:
                paper_ids.update(self.observed_paths[path_id]["paper_ids"])
            status = "observed_path_set"
        elif source == "evidence":
            for evidence_id in items:
                paper_ids.update(self.evidence_by_id[evidence_id]["paper_ids"])
            status = "accepted_evidence_set"
        else:
            raise ValueError("collect_provenance source must be nodes, paths, or evidence")
        handle = f"G{len(self.provenance_sets) + 1}"
        self.provenance_sets[handle] = {
            "label": shortened(label, 240) or f"{source} provenance",
            "basis": source,
            "status": status,
            "paper_ids": tuple(sorted(paper_ids)),
            "source_items": tuple(items),
        }
        return {"provenance_set": self._public_provenance_set(handle)}

    def set_operation(
        self, operation: str, set_handles: Sequence[str], label: str
    ) -> dict[str, Any]:
        operation = str(operation).strip().lower()
        set_handles = unique(str(handle) for handle in set_handles)
        values = [set(self.provenance_sets[handle]["paper_ids"]) for handle in set_handles]
        if operation == "intersection":
            result = set.intersection(*values)
        elif operation == "union":
            result = set.union(*values)
        elif operation == "difference":
            result = values[0] - set.union(*values[1:])
        else:
            raise ValueError("set_operation must be intersection, union, or difference")
        statuses = {self.provenance_sets[handle]["status"] for handle in set_handles}
        status = (
            "accepted_evidence_set"
            if statuses == {"accepted_evidence_set"}
            else "candidate_navigation_set"
        )
        handle = f"G{len(self.provenance_sets) + 1}"
        self.provenance_sets[handle] = {
            "label": shortened(label, 240) or f"{operation} result",
            "basis": "set_operation",
            "status": status,
            "paper_ids": tuple(sorted(result)),
            "source_items": tuple(),
            "operation": operation,
            "input_sets": tuple(set_handles),
        }
        return {"provenance_set": self._public_provenance_set(handle)}

    def compare_provenance(
        self,
        groups: Sequence[dict[str, Any]],
        operation: str,
        label: str,
    ) -> dict[str, Any]:
        component_sets: list[dict[str, Any]] = []
        for group in groups:
            component = self.collect_provenance(
                str(group["source"]),
                group["items"],
                str(group.get("label", "")),
            )["provenance_set"]
            component_sets.append(component)
        result = self.set_operation(
            operation,
            [row["set"] for row in component_sets],
            label,
        )["provenance_set"]
        return {
            "component_sets": component_sets,
            "result_set": result,
            "message": (
                "The result is a navigation set. Verify each requirement with "
                "direct relationship paths before answering."
            ),
        }

    def expand(
        self,
        option_ids: Sequence[str] = (),
        *,
        query: str = "",
        batch_size: int | None = None,
        paper_ids: Sequence[str] = (),
        paper_set: str = "",
        next_page: str = "",
    ) -> dict[str, Any]:
        if next_page:
            page_key, offset = self.expansion_cursors[next_page]
            page = self.expansion_pages[page_key]
            ranked = page["ranked"]
            query = page["query"]
            limit = page["batch_size"]
            filtered_paper_ids = page["paper_ids"]
            filter_source = page["filter_source"]
            filter_enabled = page["filter_enabled"]
        else:
            if not self.option_map:
                self.relation_options()
            valid = unique(
                str(option_id)
                for option_id in option_ids
                if str(option_id) in self.option_map
            )
            if not valid:
                raise ValueError("expand requires at least one valid relation option")
            query = str(query).strip() or self.active_information_need or self.question
            limit = self.path_batch_limit
            if batch_size is not None:
                limit = max(1, min(int(batch_size), self.path_batch_limit))
            if paper_set:
                filtered_paper_ids = tuple(
                    self.provenance_sets[paper_set]["paper_ids"]
                )
                filter_source = paper_set
            else:
                filtered_paper_ids = tuple(sorted(unique(str(p) for p in paper_ids)))
                filter_source = "explicit_ids" if filtered_paper_ids else ""
            filter_enabled = bool(paper_set or filtered_paper_ids)
            paper_filter = set(filtered_paper_ids)
            frontier_paper_support: Counter[str] = Counter()
            for handle in self.frontier_handles:
                node_id = self.handle_to_node[handle]
                frontier_paper_support.update(
                    set(self.graph.nodes[node_id]["paper_ids"])
                )

            eligible: dict[str, dict[str, Any]] = {}
            eligible_by_option: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
            for option_id in valid:
                option = self.option_map[option_id]
                from_handle = option["from_node"]
                from_node_id = self.handle_to_node[from_handle]
                for neighbor_id, relationship_id in option["pairs"]:
                    if (
                        relationship_id in self.active_relationship_ids
                        or relationship_id in self.rejected_relationship_ids
                        or relationship_id in self.presented_relationship_ids
                    ):
                        continue
                    edge_papers = set(
                        self.graph.relationships[relationship_id]["paper_ids"]
                    )
                    matched_papers = edge_papers & paper_filter if filter_enabled else set()
                    if filter_enabled and not matched_papers:
                        continue
                    provenance_support = max(
                        (
                            frontier_paper_support[paper_id]
                            for paper_id in edge_papers
                        ),
                        default=0,
                    )
                    meta = {
                        "option": option_id,
                        "from_handle": from_handle,
                        "from_node_id": from_node_id,
                        "neighbor_id": neighbor_id,
                        "frontier_provenance_support": provenance_support,
                        "matched_paper_ids": tuple(sorted(matched_papers)),
                    }
                    eligible[relationship_id] = meta
                    eligible_by_option[option_id][relationship_id] = meta

            # Rank inside each relation group, then interleave complete groups.
            # Paging exposes the remaining ranked paths without silently dropping them.
            ranked_by_option: list[list[tuple[str, float, dict[str, Any]]]] = []
            for option_id in valid:
                option_eligible = eligible_by_option.get(option_id, {})
                lexical_scores = dict(
                    self.graph.rank_relationships(list(option_eligible), query)
                )
                rows = [
                    (
                        relationship_id,
                        lexical_scores.get(relationship_id, 0.0),
                        meta,
                    )
                    for relationship_id, meta in option_eligible.items()
                ]
                rows.sort(
                    key=lambda row: (
                        -row[2]["frontier_provenance_support"],
                        -row[1],
                        row[0],
                    )
                )
                ranked_by_option.append(rows)

            ranked = []
            ranked_ids: set[str] = set()
            max_length = max((len(rows) for rows in ranked_by_option), default=0)
            for rank in range(max_length):
                for rows in ranked_by_option:
                    if rank >= len(rows):
                        continue
                    row = rows[rank]
                    if row[0] in ranked_ids:
                        continue
                    ranked.append(row)
                    ranked_ids.add(row[0])
            page_key = f"E{len(self.expansion_pages) + 1}"
            self.expansion_pages[page_key] = {
                "query": query,
                "ranked": ranked,
                "batch_size": limit,
                "paper_ids": filtered_paper_ids,
                "filter_source": filter_source,
                "filter_enabled": filter_enabled,
                "options": tuple(valid),
                "eligible_counts": {
                    option_id: len(eligible_by_option.get(option_id, {}))
                    for option_id in valid
                },
            }
            offset = 0

        selected: list[tuple[int, tuple[str, float, dict[str, Any]]]] = []
        position = offset
        while position < len(ranked) and len(selected) < limit:
            row = ranked[position]
            rank = position + 1
            position += 1
            relationship_id = row[0]
            if (
                relationship_id in self.active_relationship_ids
                or relationship_id in self.rejected_relationship_ids
                or relationship_id in self.presented_relationship_ids
            ):
                continue
            selected.append((rank, row))

        has_remaining = any(
            row[0] not in self.active_relationship_ids
            and row[0] not in self.rejected_relationship_ids
            and row[0] not in self.presented_relationship_ids
            for row in ranked[position:]
        )
        cursor = self._new_expansion_cursor(page_key, position) if has_remaining else ""
        if not has_remaining:
            page = self.expansion_pages[page_key]
            for option_id in page["options"]:
                relation_option = self.option_map.get(option_id)
                if not relation_option:
                    continue
                coverage_key = f"{page_key}:{option_id}"
                self.relation_coverage[coverage_key] = {
                    "expansion": page_key,
                    "option": option_id,
                    "from_node": relation_option["from_node"],
                    "relation": relation_option["relation"],
                    "eligible_edge_count": int(
                        page.get("eligible_counts", {}).get(option_id, 0)
                    ),
                    "paper_filter": list(page["paper_ids"]),
                    "filter_source": page["filter_source"],
                    "enumeration_complete": True,
                }
        self.pending_paths = {}
        self.pending_review_frontier = []
        self.pending_expansion_sources = unique(
            row[1][2]["from_handle"] for row in selected
        )
        for _, (relationship_id, score, meta) in selected:
            edge = self.graph.relationships[relationship_id]
            source = self.graph.nodes[edge["source_id"]]
            target = self.graph.nodes[edge["target_id"]]
            to_handle = self._node_handle(meta["neighbor_id"])
            path_id = f"P{len(self.observed_paths) + 1}"
            direction = "out" if edge["source_id"] == meta["from_node_id"] else "in"
            self.pending_paths[path_id] = {
                "path": path_id,
                "option": meta["option"],
                "relationship_id": relationship_id,
                "from_handle": meta["from_handle"],
                "to_handle": to_handle,
                "neighbor_id": meta["neighbor_id"],
                "relation": edge["relation"],
                "direction": direction,
                "source": self.graph.prompt_label(edge["source_id"]),
                "target": self.graph.prompt_label(edge["target_id"]),
                "source_properties": render_properties(source["properties"], None),
                "target_properties": render_properties(target["properties"], None),
                "edge_properties": render_properties(edge["properties"], None),
                "paper_provenance": self.graph.paper_titles(edge["paper_ids"], limit=3),
                "paper_ids": list(edge["paper_ids"]),
                "matched_paper_ids": list(meta["matched_paper_ids"]),
                "frontier_provenance_support": meta[
                    "frontier_provenance_support"
                ],
                "retrieval_score": round(score, 4),
            }
            self.observed_paths[path_id] = self.pending_paths[path_id]
            self.path_status[path_id] = "pending"
            self.presented_relationship_ids.add(relationship_id)
        provenance_groups = self._pending_provenance_groups()
        for provenance_group in provenance_groups:
            paper_id = provenance_group["paper_id"]
            previous = self.observed_candidate_provenance.get(paper_id)
            if previous is None:
                self.observed_candidate_provenance[paper_id] = {
                    "paper_id": paper_id,
                    "paper_title": provenance_group["paper_title"],
                    "supporting_from_nodes": provenance_group[
                        "supporting_from_nodes"
                    ],
                    "relations": provenance_group["relations"],
                }
            else:
                previous["supporting_from_nodes"] = sorted(
                    set(previous["supporting_from_nodes"])
                    | set(provenance_group["supporting_from_nodes"])
                )
                previous["relations"] = sorted(
                    set(previous["relations"])
                    | set(provenance_group["relations"])
                )
        public_page = {
            "expansion": page_key,
            "first_rank": selected[0][0] if selected else 0,
            "last_rank": selected[-1][0] if selected else 0,
            "candidate_count": len(ranked),
            "returned_path_count": len(self.pending_paths),
            "filtered_paper_ids": list(filtered_paper_ids),
            "filter_source": filter_source,
            "filter_enabled": filter_enabled,
            "next_page": cursor,
        }
        self.expansion_page_history.append(public_page)
        return {
            "query": query,
            "eligible_path_count": len(ranked),
            "returned_path_count": len(self.pending_paths),
            "expansion_page": public_page,
            "candidate_paths": [
                self._path_public(path_id) for path_id in self.pending_paths
            ],
            "candidate_path_provenance_groups": provenance_groups,
            "message": "Accept supporting observations even if they satisfy only one requirement; defer navigation paths; reject unrelated paths. All observations remain available via recall.",
        }

    def _render_evidence(self, evidence_id: str, row: dict[str, Any]) -> str:
        lines = [
            f"{evidence_id} | {row['source']} --{row['relation']}--> {row['target']}"
        ]
        if row["source_properties"]:
            lines.append("source properties: " + row["source_properties"])
        if row["target_properties"]:
            lines.append("target properties: " + row["target_properties"])
        if row["edge_properties"]:
            lines.append("relationship properties: " + row["edge_properties"])
        if row["paper_provenance"]:
            lines.append("paper provenance: " + " | ".join(row["paper_provenance"]))
        return "\n".join(lines)

    def review_paths(
        self,
        accepted_path_ids: Sequence[str],
        rejected_path_ids: Sequence[str],
        deferred_path_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        pending = set(self.pending_paths)
        provided_accepted = unique(str(path_id) for path_id in accepted_path_ids)
        provided_rejected = unique(str(path_id) for path_id in rejected_path_ids)
        deferred = unique(str(path_id) for path_id in deferred_path_ids)
        unknown = (set(provided_accepted) | set(provided_rejected) | set(deferred)) - pending
        if unknown:
            raise ValueError(f"review_paths received unknown paths: {sorted(unknown)}")
        overlap = ((set(provided_accepted) & set(provided_rejected))
                   | (set(deferred) & (set(provided_accepted) | set(provided_rejected))))
        if overlap:
            raise ValueError(
                f"review_paths cannot both accept and reject: {sorted(overlap)}"
            )
        accepted = unique(
            str(path_id)
            for path_id in provided_accepted
            if str(path_id) in self.pending_paths
        )
        rejected = unique(
            str(path_id)
            for path_id in provided_rejected
            if str(path_id) in self.pending_paths and str(path_id) not in accepted
        )
        if not accepted and not rejected and not deferred:
            raise ValueError("review_paths requires an accepted, deferred, or rejected path")
        new_evidence: list[str] = []
        new_frontier: list[str] = []
        for path_id in accepted:
            path = self.pending_paths[path_id]
            relationship_id = path["relationship_id"]
            if relationship_id in self.active_relationship_ids:
                continue
            evidence_id = f"EV{len(self.evidence) + 1}"
            evidence = {
                "evidence": evidence_id,
                "active": True,
                "relationship_id": relationship_id,
                "from_handle": path["from_handle"],
                "to_handle": path["to_handle"],
                "relation": path["relation"],
                "paper_ids": path["paper_ids"],
                "paper_provenance": path["paper_provenance"],
                "text": self._render_evidence(evidence_id, path),
            }
            self.evidence.append(evidence)
            self.evidence_by_id[evidence_id] = evidence
            self.active_relationship_ids.add(relationship_id)
            if path["to_handle"] not in self.working_handles:
                self.working_handles.append(path["to_handle"])
            new_frontier.append(path["to_handle"])
            new_evidence.append(evidence_id)
        for path_id in rejected:
            self.rejected_relationship_ids.add(
                self.pending_paths[path_id]["relationship_id"]
            )
        for path_id in deferred:
            handle = self.pending_paths[path_id]["to_handle"]
            if handle not in self.working_handles:
                self.working_handles.append(handle)
            new_frontier.append(handle)
        for status, paths in (("accepted", accepted), ("rejected", rejected), ("deferred", deferred)):
            for path_id in paths:
                self.path_status[path_id] = status
        decided = set(accepted) | set(rejected) | set(deferred)
        for path_id in decided:
            self.pending_paths.pop(path_id, None)
        self.pending_review_frontier = unique(
            self.pending_review_frontier + new_frontier
        )
        if not self.pending_paths:
            untouched_frontier = [
                handle
                for handle in self.frontier_handles
                if handle not in self.pending_expansion_sources
            ]
            self.frontier_handles = unique(
                untouched_frontier + self.pending_review_frontier
            )
            self.pending_review_frontier = []
            self.pending_expansion_sources = []
        return {
            "accepted_evidence": new_evidence,
            "rejected_path_count": len(rejected),
            "deferred_path_count": len(deferred),
            "reviewed_path_count": len(decided),
            "remaining_path_count": len(self.pending_paths),
            "remaining_candidate_paths": [
                self._path_public(path_id) for path_id in self.pending_paths
            ],
            "new_frontier": [
                self._node_public(handle) for handle in self.frontier_handles
            ],
        }

    def prune_evidence(self, evidence_ids: Sequence[str]) -> dict[str, Any]:
        valid = unique(
            str(evidence_id)
            for evidence_id in evidence_ids
            if str(evidence_id) in self.evidence_by_id
            and self.evidence_by_id[str(evidence_id)]["active"]
        )
        if not valid:
            raise ValueError("prune requires at least one active evidence ID")
        for evidence_id in valid:
            evidence = self.evidence_by_id[evidence_id]
            evidence["active"] = False
            self.active_relationship_ids.discard(evidence["relationship_id"])
            self.rejected_relationship_ids.add(evidence["relationship_id"])
        return {"pruned_evidence": valid}

    def active_evidence(self) -> list[dict[str, Any]]:
        return [row for row in self.evidence if row["active"]]

    def evidence_context(self, max_chars: int | None = None) -> str:
        blocks: list[str] = []
        used = 0
        for row in self.active_evidence():
            block = row["text"]
            if max_chars is not None and used + len(block) > max_chars:
                raise RuntimeError("evidence context exceeds explicit limit; no evidence was silently dropped")
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        self._update_investigation(action)
        name = str(action.get("action", "")).strip().lower()
        if name == "search":
            queries = action.get("queries", [])
            if isinstance(queries, str):
                queries = [queries]
            result = self.search(queries, str(action.get("next_page", "")))
        elif name == "recall":
            paths = action.get("paths", [])
            if not isinstance(paths, list) or not paths or any(p not in self.observed_paths for p in paths):
                raise ValueError("recall requires known observation path IDs")
            if len(paths) > self.path_batch_limit:
                raise ValueError("recall exceeds path batch limit")
            for path_id in paths:
                self.pending_paths[path_id] = self.observed_paths[path_id]
            result = {"candidate_paths": [self._path_public(p) for p in paths]}
        elif name == "select":
            nodes = action.get("nodes", [])
            if isinstance(nodes, str):
                nodes = [nodes]
            result = self.select_nodes(nodes)
        elif name == "expand":
            options = action.get("options", [])
            if isinstance(options, str):
                options = [options]
            paper_ids = action.get("paper_ids", [])
            if isinstance(paper_ids, str):
                paper_ids = [paper_ids]
            result = self.expand(
                options,
                query=str(action.get("query", "")),
                batch_size=action.get("batch_size"),
                paper_ids=paper_ids,
                paper_set=str(action.get("paper_set", "")),
                next_page=str(action.get("next_page", "")),
            )
        elif name == "collect_provenance":
            items = action.get("items", [])
            if isinstance(items, str):
                items = [items]
            result = self.collect_provenance(
                str(action.get("source", "")),
                items,
                str(action.get("label", "")),
            )
        elif name == "set_operation":
            set_handles = action.get("sets", [])
            if isinstance(set_handles, str):
                set_handles = [set_handles]
            result = self.set_operation(
                str(action.get("operation", "")),
                set_handles,
                str(action.get("label", "")),
            )
        elif name == "compare_provenance":
            result = self.compare_provenance(
                action.get("groups", []),
                str(action.get("operation", "")),
                str(action.get("label", "")),
            )
        elif name == "review_paths":
            accepted = action.get("accept", [])
            rejected = action.get("reject", [])
            if isinstance(accepted, str):
                accepted = [accepted]
            if isinstance(rejected, str):
                rejected = [rejected]
            deferred = action.get("defer", [])
            if isinstance(deferred, str):
                deferred = [deferred]
            result = self.review_paths(accepted, rejected, deferred)
        elif name == "prune":
            evidence_ids = action.get("evidence", [])
            if isinstance(evidence_ids, str):
                evidence_ids = [evidence_ids]
            result = self.prune_evidence(evidence_ids)
        elif name in {"finish", "insufficient"}:
            self.terminated = True
            self.termination_reason = name
            self.termination_detail = str(action.get("termination_detail", name))
            result = {"terminated": True, "reason": name}
        else:
            raise ValueError(f"unknown action: {name or '(empty)'}")
        self.action_history.append({"action": action, "result": result})
        return result

    def validate_action(self, action: dict[str, Any]) -> None:
        """Validate visible tool arguments before any state mutation."""
        name = action.get("action")
        def handles(key: str) -> list[str]:
            values = action.get(key, [])
            if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
                raise ValueError(f"{key} must be a list of handle strings")
            return values
        if name == "expand":
            cursor = str(action.get("next_page", ""))
            if cursor:
                if cursor not in self.expansion_cursors:
                    raise ValueError(
                        "next_page must copy a visible expansion_pages cursor"
                    )
                if action.get("options") or action.get("paper_ids") or action.get("paper_set"):
                    raise ValueError(
                        "a paged expand copies only next_page; its options and paper filter are retained"
                    )
            else:
                options = handles("options")
                usable = {key: row for key, row in self.option_map.items() if row["unseen_edge_count"] > 0}
                if not options or any(option not in usable for option in options):
                    menu = [{"option": key, "from_node": row["from_node"],
                             "relation": row["relation"], "unseen_edge_count": row["unseen_edge_count"]}
                            for key, row in usable.items()]
                    resumable = self.resumable_frontier()
                    known_owners = {
                        option_id: key[0] for key, option_id in self.relation_option_ids.items()
                        if option_id in options and option_id not in usable
                    }
                    hint = ""
                    if resumable:
                        hint = (
                            f" Stale options refer to {known_owners}, not necessarily your intended node. "
                            "If your information need concerns an earlier node, select it from "
                            "resumable_frontier first, then use its new current options. "
                            f"Available earlier nodes: {json.dumps(resumable)}."
                        )
                    raise ValueError(
                        f"Unknown or exhausted relation option {options}. Copy option IDs, not relation names."
                        f"{hint} Available options: {json.dumps(menu)}"
                    )
                paper_ids = handles("paper_ids") if "paper_ids" in action else []
                paper_set = str(action.get("paper_set", ""))
                if paper_ids and paper_set:
                    raise ValueError("expand accepts paper_ids or paper_set, not both")
                if paper_set and paper_set not in self.provenance_sets:
                    raise ValueError("paper_set must copy a visible provenance set handle")
                if any(paper_id not in self.graph.paper_meta for paper_id in paper_ids):
                    raise ValueError("paper_ids must copy known paper IDs")
                if action.get("batch_size") is not None:
                    batch_size = int(action["batch_size"])
                    if batch_size < 1 or batch_size > self.path_batch_limit:
                        raise ValueError(
                            f"batch_size must be between 1 and {self.path_batch_limit}"
                        )
        elif name == "select":
            nodes = handles("nodes")
            if not nodes or any(n not in self.handle_to_node for n in nodes):
                raise ValueError("select must copy known node handles from candidates or observations")
            if len(nodes) > self.max_seed_nodes:
                raise ValueError(f"select accepts at most {self.max_seed_nodes} nodes per action")
        elif name == "search":
            cursor = action.get("next_page", "")
            if cursor and cursor not in self.search_cursors:
                raise ValueError("next_page must copy a visible search_pages cursor")
            if self.pending_search_candidate_handles and not cursor:
                raise ValueError(
                    "new search candidates are awaiting assessment; select useful "
                    "candidates or request a visible next_page before a new search"
                )
            if not cursor and not handles("queries"):
                raise ValueError("search requires queries or next_page")
        elif name in {"review_paths", "recall"}:
            if name == "recall":
                groups = [handles("paths")]
                known_paths = self.observed_paths
            else:
                groups = [handles(key) for key in ("accept", "defer", "reject")]
                known_paths = self.pending_paths
            combined = [path for group in groups for path in group]
            if (
                not combined
                or len(combined) != len(set(combined))
                or any(path not in known_paths for path in combined)
            ):
                raise ValueError(
                    f"{name} requires distinct known paths; "
                    f"available: {list(known_paths)}"
                )
        elif name == "prune":
            ids = handles("evidence")
            if not ids or any(ev not in self.evidence_by_id or not self.evidence_by_id[ev]["active"] for ev in ids):
                raise ValueError("prune must copy active evidence IDs")
        elif name == "collect_provenance":
            source = str(action.get("source", "")).strip().lower()
            items = handles("items")
            if source not in {"nodes", "paths", "evidence"} or not items:
                raise ValueError(
                    "collect_provenance requires source nodes, paths, or evidence and visible items"
                )
            known_items: set[str]
            if source == "nodes":
                known_items = set(self.handle_to_node)
            elif source == "paths":
                known_items = set(self.observed_paths)
            else:
                known_items = {
                    evidence_id
                    for evidence_id, row in self.evidence_by_id.items()
                    if row["active"]
                }
            if any(item not in known_items for item in items):
                raise ValueError(
                    f"collect_provenance items must copy visible {source} handles"
                )
        elif name == "set_operation":
            operation = str(action.get("operation", "")).strip().lower()
            set_handles = handles("sets")
            if operation not in {"intersection", "union", "difference"}:
                raise ValueError(
                    "set_operation must be intersection, union, or difference"
                )
            if len(set_handles) < 2 or len(set_handles) != len(set(set_handles)):
                raise ValueError("set_operation requires at least two distinct set handles")
            if any(handle not in self.provenance_sets for handle in set_handles):
                raise ValueError("set_operation must copy visible provenance set handles")
        elif name == "compare_provenance":
            operation = str(action.get("operation", "")).strip().lower()
            groups = action.get("groups", [])
            if operation not in {"intersection", "union", "difference"}:
                raise ValueError(
                    "compare_provenance must use intersection, union, or difference"
                )
            if not isinstance(groups, list) or not 2 <= len(groups) <= 6:
                raise ValueError(
                    "compare_provenance requires between two and six groups"
                )
            for group in groups:
                if not isinstance(group, dict):
                    raise ValueError("each provenance group must be an object")
                source = str(group.get("source", "")).strip().lower()
                items = group.get("items", [])
                if (
                    source not in {"nodes", "paths", "evidence"}
                    or not isinstance(items, list)
                    or not items
                    or any(not isinstance(item, str) for item in items)
                ):
                    raise ValueError(
                        "each provenance group requires a source and visible item handles"
                    )
                if source == "nodes":
                    known = set(self.handle_to_node)
                elif source == "paths":
                    known = set(self.observed_paths)
                else:
                    known = {
                        evidence_id
                        for evidence_id, row in self.evidence_by_id.items()
                        if row["active"]
                    }
                if any(item not in known for item in items):
                    raise ValueError(
                        f"provenance group items must copy visible {source} handles"
                    )

    def allowed_actions(self) -> list[str]:
        if self.pending_paths:
            return ["review_paths"]
        actions = ["search"]
        if self.observed_paths:
            actions.append("recall")
        if self.candidate_scores or self.working_handles:
            actions.append("select")
        if self.frontier_handles and any(
            option["unseen_edge_count"] > 0 for option in self.relation_options()
        ):
            actions.append("expand")
        if any(
            row[0] not in self.active_relationship_ids
            and row[0] not in self.rejected_relationship_ids
            and row[0] not in self.presented_relationship_ids
            for page in self.expansion_pages.values()
            for row in page["ranked"]
        ):
            actions.append("expand")
        if self.handle_to_node or self.observed_paths or self.active_evidence():
            actions.append("collect_provenance")
            actions.append("compare_provenance")
        if len(self.provenance_sets) >= 2:
            actions.append("set_operation")
        if self.active_evidence():
            actions.extend(["prune", "finish", "insufficient"])
        elif self.action_history:
            actions.append("insufficient")
        return unique(actions)

    def state(self, step: int, max_steps: int) -> dict[str, Any]:
        ranked_candidates = [
            node_id
            for node_id in self.candidate_order
            if node_id in self.candidate_scores
        ][: self.candidate_display_limit]
        relation_options = self.relation_options() if self.frontier_handles else []
        return {
            "question": self.question,
            "step": step,
            "max_steps": max_steps,
            "max_seed_nodes_per_selection": self.max_seed_nodes,
            "active_information_need": self.active_information_need,
            "current_hypotheses": self.hypotheses,
            "unresolved_questions": self.unresolved_questions,
            "allowed_actions_now": self.allowed_actions(),
            "candidate_nodes": [
                self._node_public(self.node_to_handle[node_id], compact=True)
                for node_id in ranked_candidates
            ],
            "candidate_provenance_groups": self.candidate_provenance_groups(),
            "search_followup": {
                "selection_required": bool(self.pending_search_candidate_handles),
                "new_candidate_nodes": self.pending_search_candidate_handles,
                "instruction": (
                    "Select one or more useful candidates, or inspect the visible "
                    "next search page before issuing a different search."
                    if self.pending_search_candidate_handles
                    else ""
                ),
            },
            "search_pages": [page["public"] for page in self.search_pages.values()],
            "expansion_pages": list(self.expansion_page_history),
            "relation_coverage": list(self.relation_coverage.values()),
            "provenance_sets": [
                self._public_provenance_set(handle)
                for handle in self.provenance_sets
            ],
            "observations": [
                {"path": p, "status": self.path_status[p],
                 "from_node": row["from_handle"], "to_node": row["to_handle"],
                 "source": row["source"], "relation": row["relation"], "target": row["target"],
                 "paper_ids": row["paper_ids"]}
                for p, row in self.observed_paths.items()
            ],
            "selected_seed_nodes": [
                self._node_public(handle) for handle in self.seed_handles
            ],
            "working_graph_nodes": [
                self._node_public(handle) for handle in self.working_handles
            ],
            "frontier_nodes": [
                self._node_public(handle) for handle in self.frontier_handles
            ],
            "shared_frontier_provenance": self._frontier_provenance_groups(),
            "relation_options": relation_options,
            "resumable_frontier": self.resumable_frontier(),
            "pending_candidate_paths": [
                self._path_public(path_id) for path_id in self.pending_paths
            ],
            "active_evidence": [
                {
                    "evidence": row["evidence"],
                    "relation": row["relation"],
                    "text": row["text"],
                    "paper_ids": row["paper_ids"],
                }
                for row in self.active_evidence()
            ],
            "pruned_evidence_count": sum(
                1 for row in self.evidence if not row["active"]
            ),
            "recent_actions": [
                {
                    "action": row["action"].get("action", ""),
                    "information_need": row["action"]
                    .get("state_update", {})
                    .get("information_need", ""),
                    "result_keys": sorted(row["result"]),
                }
                for row in self.action_history[-6:]
            ],
        }

    def audit_record(self) -> dict[str, Any]:
        active = self.active_evidence()
        paper_ids = {
            paper_id for row in active for paper_id in row.get("paper_ids", [])
        }
        relation_types = sorted({row["relation"] for row in active})
        return {
            "termination_reason": self.termination_reason,
            "termination_detail": self.termination_detail,
            "action_count": len(self.action_history),
            "action_sequence": [
                row["action"].get("action", "") for row in self.action_history
            ],
            "search_count": sum(
                row["action"].get("action") == "search"
                for row in self.action_history
            ),
            "expansion_count": sum(
                row["action"].get("action") == "expand"
                for row in self.action_history
            ),
            "review_count": sum(
                row["action"].get("action") == "review_paths"
                for row in self.action_history
            ),
            "provenance_collection_count": sum(
                row["action"].get("action") == "collect_provenance"
                for row in self.action_history
            ),
            "set_operation_count": sum(
                row["action"].get("action") == "set_operation"
                for row in self.action_history
            ),
            "provenance_comparison_count": sum(
                row["action"].get("action") == "compare_provenance"
                for row in self.action_history
            ),
            "provenance_sets": [
                self._public_provenance_set(handle)
                for handle in self.provenance_sets
            ],
            "relation_coverage": list(self.relation_coverage.values()),
            "active_evidence_count": len(active),
            "pruned_evidence_count": sum(
                1 for row in self.evidence if not row["active"]
            ),
            "paper_count": len(paper_ids),
            "relation_types": relation_types,
            "working_node_count": len(self.working_handles),
            "final_hypotheses": self.hypotheses,
            "final_unresolved_questions": self.unresolved_questions,
            "active_relationship_ids": [
                row["relationship_id"] for row in active
            ],
        }


def action_signature(action: dict[str, Any]) -> str:
    normalized = {
        key: action.get(key)
        for key in (
            "action",
            "queries",
            "next_page",
            "paths",
            "nodes",
            "options",
            "query",
            "batch_size",
            "paper_ids",
            "paper_set",
            "source",
            "items",
            "label",
            "operation",
            "sets",
            "groups",
            "accept",
            "reject",
            "defer",
            "evidence",
        )
        if key in action
    }
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True)


def information_outcome_signature(
    action: dict[str, Any], result: dict[str, Any]
) -> str:
    """Identify repeated information results while ignoring volatile handles."""
    name = str(action.get("action", "")).strip().lower()
    if name in {"collect_provenance", "set_operation"}:
        row = result.get("provenance_set", {})
    elif name == "compare_provenance":
        row = result.get("result_set", {})
    else:
        return ""
    if not isinstance(row, dict):
        return ""
    normalized = {
        "action": name,
        "status": row.get("status", ""),
        "paper_ids": sorted(str(value) for value in row.get("paper_ids", [])),
    }
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True)


class ActionGuard:
    """Protocol validation that contains no domain traversal rules."""

    def __init__(self) -> None:
        self.attempted: set[str] = set()
        self.no_progress_signatures: set[str] = set()
        self.information_outcomes: set[str] = set()
        self.no_progress_count = 0

    def validate(self, action: dict[str, Any], allowed_actions: Sequence[str]) -> None:
        name = str(action.get("action", "")).strip().lower()
        if name not in set(allowed_actions):
            raise ValueError(f"action {name or '(empty)'} is not allowed now")
        signature = action_signature(action)
        if signature in self.no_progress_signatures:
            raise ValueError(
                "this exact graph action already returned no new information; "
                "choose another option, search, finish, or insufficient"
            )
        # Path handles are local to each expansion batch and are intentionally
        # reused (P1, P2, ...).  A later review with the same visible handles
        # therefore does not imply that the underlying graph action is a
        # duplicate.
        if signature in self.attempted and name not in {
            "search",
            "expand",
            "review_paths",
            "recall",
            "select",
            "finish",
        }:
            raise ValueError("the same graph action was already attempted")

    def record(self, action: dict[str, Any], result: dict[str, Any]) -> None:
        signature = action_signature(action)
        self.attempted.add(signature)
        name = str(action.get("action", "")).strip().lower()
        outcome_signature = information_outcome_signature(action, result)
        progressed = True
        if name == "search" and not result.get("new_candidates"):
            progressed = False
        elif name == "select" and not (
            result.get("new_working_nodes") or result.get("frontier_changed")
        ):
            progressed = False
        elif name == "expand" and not result.get("candidate_paths"):
            progressed = False
        elif name == "review_paths" and not result.get("reviewed_path_count"):
            progressed = False
        elif outcome_signature and outcome_signature in self.information_outcomes:
            progressed = False
        if progressed:
            self.no_progress_count = 0
            self.no_progress_signatures.clear()
            if outcome_signature:
                self.information_outcomes.add(outcome_signature)
        else:
            self.no_progress_count += 1
            self.no_progress_signatures.add(signature)
