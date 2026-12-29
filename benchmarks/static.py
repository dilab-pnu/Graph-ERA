"""Provenance-aware dense seed fusion and lexical relationship ranking."""

from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graph_era.nemotron_embedding import DenseEmbeddingIndex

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


def read_csv(path: Path, required_columns: Sequence[str] = ()) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"required CSV file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        missing = sorted(set(required_columns) - fieldnames)
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        return list(reader)


def split_ids(value: str) -> tuple[str, ...]:
    return tuple(
        sorted({normalized for item in re.split(r"[;|,]", value) if (normalized := item.strip())})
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
            term: math.log(1.0 + (count - len(posting) + 0.5) / (len(posting) + 0.5))
            for term, posting in self.postings.items()
        }

    def scores(self, query: str, allowed_indices: set[int] | None = None) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        query_counts = Counter(tokenize(query))
        for term, query_frequency in query_counts.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, term_frequency in self.postings[term]:
                if allowed_indices is not None and index not in allowed_indices:
                    continue
                length_norm = (
                    1.0 - self.b + self.b * (self.lengths[index] / max(self.average_length, 1e-9))
                )
                scores[index] += (
                    idf
                    * (term_frequency * (self.k1 + 1.0) / (term_frequency + self.k1 * length_norm))
                    * (1.0 + math.log1p(query_frequency))
                )
        return dict(scores)


DENSE_DEPTH = 256
CONTROLLER_CANDIDATE_LIMIT = 30


class PropertyGraphStore:
    """Read-only property graph for fixed two-hop retrieval."""

    def __init__(self, kg_release: Path, encoder) -> None:
        origin_path = kg_release / "provenance" / "node_origins.csv"
        if not origin_path.exists():
            origin_path = kg_release / "audit" / "node_origins.csv"
        origin_rows = read_csv(origin_path, ("node_id", "paper_ids"))
        origin_ids = [str(row.get("node_id") or "").strip() for row in origin_rows]
        if any(not node_id for node_id in origin_ids):
            raise ValueError(f"{origin_path} contains an empty node_id")
        if len(origin_ids) != len(set(origin_ids)):
            raise ValueError(f"{origin_path} contains duplicate node_id values")
        self.origins = {
            str(row.get("node_id") or "").strip(): split_ids(row.get("paper_ids", ""))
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
                raise ValueError(f"{node_path}:{row_number} has an empty display_label")
            try:
                properties = json.loads(row.get("properties_json") or "{}")
            except json.JSONDecodeError as exc:
                raise ValueError(f"{node_path}:{row_number} has invalid properties_json") from exc
            if not isinstance(properties, dict):
                raise TypeError(f"{node_path}:{row_number} properties_json must be an object")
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
            raise ValueError(f"{origin_path} references unknown node IDs: {sample}")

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
                raise ValueError(f"{relationship_path}:{row_number} has an empty relationship_id")
            if relationship_id in self.relationships:
                raise ValueError(
                    f"{relationship_path} contains duplicate relationship_id {relationship_id!r}"
                )
            source_id = str(row.get("source_id") or "").strip()
            target_id = str(row.get("target_id") or "").strip()
            relation = str(row.get("relation") or "").strip()
            if not relation:
                raise ValueError(f"{relationship_path}:{row_number} has an empty relation")
            missing_nodes = [
                node_id for node_id in (source_id, target_id) if node_id not in self.nodes
            ]
            if missing_nodes:
                raise ValueError(
                    f"{relationship_path}:{row_number} references unknown nodes: {missing_nodes}"
                )
            source = self.nodes[source_id]
            target = self.nodes[target_id]
            source_papers = set(source["paper_ids"])
            target_papers = set(target["paper_ids"])
            shared = source_papers & target_papers
            paper_ids = tuple(sorted(shared or source_papers or target_papers))
            try:
                relationship_properties = json.loads(row.get("properties_json") or "{}")
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{relationship_path}:{row_number} has invalid properties_json"
                ) from exc
            if not isinstance(relationship_properties, dict):
                raise TypeError(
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
            document_paper_ids: tuple[str | None, ...] = node["paper_ids"] or (None,)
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
        self.node_index = DenseEmbeddingIndex(
            self.node_documents, encoder, candidate_depth=DENSE_DEPTH
        )
        self.paper_index = DenseEmbeddingIndex(
            self.paper_documents, encoder, candidate_depth=DENSE_DEPTH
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
                SearchDocument(relationship_id, " ; ".join(value for value in fields if value))
            )
        self.edge_doc_index = {
            document.document_id: index for index, document in enumerate(self.edge_documents)
        }
        self.edge_index = BM25Index(self.edge_documents)

    def prompt_label(self, node_id: str) -> str:
        node = self.nodes[node_id]
        label = strip_html(node["display_label"])
        prefix = node["node_type"].replace("_", " ")
        return label if compact(prefix) in compact(label) else f"{prefix} | {label}"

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
            ranked_scores = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
            rows: list[tuple[int, float, int]] = []
            previous_score: float | None = None
            dense_rank = 0
            for index, score in ranked_scores:
                if previous_score is None or score != previous_score:
                    dense_rank += 1
                    previous_score = score
                if dense_rank > DENSE_DEPTH:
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
                contribution = self._normalized_seed_score(score, content_min, content_max)
                record_scores[scope] += contribution
                record_queries[scope].add(query)

            provenance_rows = dense_ranks(self.paper_index.scores(query))
            provenance_max = provenance_rows[0][1] if provenance_rows else 0.0
            provenance_min = provenance_rows[-1][1] if provenance_rows else 0.0
            for index, score, rank in provenance_rows:
                paper_id = self.paper_documents[index].document_id
                contribution = self._normalized_seed_score(score, provenance_min, provenance_max)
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
                match_type="provenance_aware_dense_embedding_normalized_combsum",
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
                (
                    previous.score,
                    previous.paper_id or "",
                )
                if previous
                else None
            )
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

    def _normalized_seed_score(self, score: float, minimum: float, maximum: float) -> float:
        span = maximum - minimum
        return (score - minimum) / span if span > 1e-12 else 1.0


def source_text(graph: Any, paper_ids: Sequence[str]) -> str:
    rows = []
    for paper_id in sorted(set(paper_ids)):
        metadata = graph.paper_meta.get(paper_id, {})
        rows.append(
            f"{paper_id}: {metadata.get('title', '')} "
            f"({metadata.get('year', '')}); DOI: {metadata.get('doi', '')}"
        )
    return "; ".join(rows)


def node_text(graph: Any, node_id: str) -> str:
    node = graph.nodes[node_id]
    return (
        f"{node['node_type']}: {graph.prompt_label(node_id)}. "
        f"Attributes: {render_properties(node['properties'], limit=None)}"
    )


def edge_text(graph: Any, relationship_id: str) -> str:
    edge = graph.relationships[relationship_id]
    return (
        f"{node_text(graph, edge['source_id'])}\n"
        f"Relation: {edge['relation']}. "
        f"Attributes: {render_properties(edge.get('properties', {}), limit=None)}\n"
        f"{node_text(graph, edge['target_id'])}\n"
        f"Sources of this relation: {source_text(graph, edge['paper_ids'])}"
    )


def static_two_hop(
    graph: Any,
    queries: Sequence[str],
    *,
    candidate_limit: int = 30,
    seed_limit: int = 20,
) -> dict[str, Any]:
    """Retrieve top seeds once and enumerate every undirected path up to two hops."""
    hits = graph.search_nodes(queries, top_k=candidate_limit)
    seeds = {hit.node_id: hit.score for hit in hits[:seed_limit]}

    paths: dict[tuple[Any, ...], dict[str, Any]] = {}
    for seed_id, seed_score in seeds.items():
        for neighbor, relationship_id in graph.adjacency.get(seed_id, []):
            candidates = [([seed_id, neighbor], [relationship_id])]
            for other, second_relationship_id in graph.adjacency.get(neighbor, []):
                if second_relationship_id != relationship_id and other != seed_id:
                    candidates.append(
                        (
                            [seed_id, neighbor, other],
                            [relationship_id, second_relationship_id],
                        )
                    )

            for node_ids, relationship_ids in candidates:
                forward = tuple(zip(node_ids[:-1], relationship_ids, node_ids[1:]))
                reverse = tuple(
                    (target, relationship, source)
                    for source, relationship, target in reversed(forward)
                )
                key = min(forward, reverse)
                previous = paths.get(key)
                if previous and previous["seed_score"] >= seed_score:
                    continue
                paths[key] = {
                    "node_ids": node_ids,
                    "relationship_ids": relationship_ids,
                    "seed_score": seed_score,
                }

    allowed_relationship_ids = {
        relationship_id for path in paths.values() for relationship_id in path["relationship_ids"]
    }
    allowed_indices = {
        graph.edge_doc_index[relationship_id] for relationship_id in allowed_relationship_ids
    }
    edge_scores = {relationship_id: 0.0 for relationship_id in allowed_relationship_ids}
    for query in dict.fromkeys(queries):
        raw_scores = graph.edge_index.scores(query, allowed_indices)
        maximum = max(raw_scores.values(), default=0.0)
        if maximum <= 0:
            continue
        for relationship_id in allowed_relationship_ids:
            index = graph.edge_doc_index[relationship_id]
            edge_scores[relationship_id] += raw_scores.get(index, 0.0) / maximum

    seed_documents = []
    for rank, hit in enumerate(hits[:seed_limit], start=1):
        node = graph.nodes[hit.node_id]
        seed_documents.append(
            {
                "document_id": f"seed:{hit.node_id}",
                "kind": "seed_node",
                "node_ids": [hit.node_id],
                "relationship_ids": [],
                "paper_ids": list(node["paper_ids"]),
                "score": hit.score,
                "text": (
                    f"Retrieved seed rank: {rank}\n"
                    f"{node_text(graph, hit.node_id)}\n"
                    f"Sources of this node: {source_text(graph, node['paper_ids'])}"
                ),
            }
        )

    path_documents = []
    for key, path in paths.items():
        relationship_ids = path["relationship_ids"]
        relation_score = sum(
            edge_scores[relationship_id] for relationship_id in relationship_ids
        ) / len(relationship_ids)
        path_documents.append(
            {
                "document_id": repr(key),
                "kind": f"{len(relationship_ids)}_hop_path",
                **path,
                "score": path["seed_score"] + relation_score,
                "paper_ids": sorted(
                    {
                        paper_id
                        for relationship_id in relationship_ids
                        for paper_id in graph.relationships[relationship_id]["paper_ids"]
                    }
                ),
                "edge_provenance": {
                    relationship_id: list(graph.relationships[relationship_id]["paper_ids"])
                    for relationship_id in relationship_ids
                },
                "text": "\n\n".join(
                    f"Edge {index}:\n{edge_text(graph, relationship_id)}"
                    for index, relationship_id in enumerate(relationship_ids, start=1)
                ),
            }
        )
    path_documents.sort(key=lambda row: (-row["score"], row["document_id"]))

    return {
        "candidate_nodes": [
            {
                "rank": rank,
                "node_id": hit.node_id,
                "paper_id": hit.paper_id,
                "score": hit.score,
            }
            for rank, hit in enumerate(hits, start=1)
        ],
        "selected_seed_node_ids": list(seeds),
        "enumerated_path_count": len(path_documents),
        "documents": seed_documents + path_documents,
    }


def answer_user(question: str, documents: Sequence[dict[str, Any]]) -> str:
    evidence = "\n\n".join(
        f"[E{index}]\n{row['text']}" for index, row in enumerate(documents, start=1)
    )
    return f"Question:\n{question}\n\nRetrieved graph evidence:\n{evidence}"
