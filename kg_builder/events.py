"""Keep separate atomic process occurrences unless source actions explicitly agree."""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from itertools import pairwise
from typing import Any


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def norm(value: Any) -> str:
    return clean_text(value).casefold()


def slug_hash(*parts: Any, length: int = 12) -> str:
    content = "\x1f".join(clean_text(part) for part in parts)
    return hashlib.sha1(content.encode("utf-8")).hexdigest()[:length]


def make_id(prefix: str, *parts: Any) -> str:
    hint = re.sub(r"[^a-z0-9]+", "-", norm(parts[0] if parts else prefix)).strip("-")
    hint = hint[:32] or prefix.casefold()
    return f"{prefix}:{hint}:{slug_hash(*parts)}"


def merge_values(left: Any, right: Any) -> Any:
    if left in (None, "", [], {}):
        return right
    if right in (None, "", [], {}) or left == right:
        return left
    left_items = left if isinstance(left, list) else [left]
    right_items = right if isinstance(right, list) else [right]
    merged: list[Any] = []
    for item in [*left_items, *right_items]:
        if item not in merged:
            merged.append(item)
    return merged


def merge_dicts(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = dict(left)
    for key, value in right.items():
        merged[key] = merge_values(merged.get(key), value)
    return merged


def numeric_order(value: Any) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", clean_text(value))
    if not match:
        return None
    try:
        return float(match.group())
    except ValueError:
        return None


class GraphBuilder:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.origins: dict[str, set[str]] = defaultdict(set)

    def add_node(
        self,
        node_id: str,
        node_type: str,
        display_label: str,
        properties: dict[str, Any],
        paper_ids: Iterable[str] = (),
    ) -> None:
        clean = {key: value for key, value in properties.items() if value not in (None, "", [], {})}
        existing = self.nodes.get(node_id)
        if existing:
            if existing["node_type"] != node_type:
                raise ValueError(f"Node type conflict for {node_id}")
            existing["properties"] = merge_dicts(existing["properties"], clean)
            if not existing.get("display_label") and display_label:
                existing["display_label"] = display_label
        else:
            self.nodes[node_id] = {
                "node_id": node_id,
                "node_type": node_type,
                "display_label": display_label,
                "properties": clean,
            }
        self.origins[node_id].update(paper_ids)

    def add_edge(
        self,
        source_id: str,
        relation: str,
        target_id: str,
        properties: dict[str, Any] | None = None,
    ) -> None:
        if source_id == target_id:
            return
        key = (source_id, relation, target_id)
        clean = {
            name: value
            for name, value in (properties or {}).items()
            if value not in (None, "", [], {})
        }
        if key in self.edges:
            self.edges[key] = merge_dicts(self.edges[key], clean)
        else:
            self.edges[key] = clean

    def rows(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        nodes = sorted(self.nodes.values(), key=lambda row: row["node_id"])
        edges = [
            {
                "source_id": source,
                "relation": relation,
                "target_id": target,
                "properties": properties,
            }
            for (source, relation, target), properties in sorted(self.edges.items())
        ]
        return nodes, edges


def paper_for_node(origins: dict[str, set[str]], node_id: str) -> str:
    papers = sorted(origins.get(node_id, set()))
    if len(papers) != 1:
        raise ValueError(f"Expected one paper for {node_id}, found {papers}")
    return papers[0]


def rank_recommendation(values: Iterable[str]) -> str:
    ranks = {"primary": 0, "sensitivity_only": 1, "exclude": 2}
    cleaned = [clean_text(value) for value in values if clean_text(value)]
    if not cleaned:
        return ""
    return min(cleaned, key=lambda value: ranks.get(value, 99))


def build_evidence_node(
    graph: GraphBuilder,
    paper_id: str,
    paper_node_id: str,
    paper_properties: dict[str, Any],
    quote: str,
    page: str,
    mode: str,
    verification: str,
    score: str,
    evidence_kind: str,
) -> str | None:
    quote = clean_text(quote)
    if not quote:
        return None
    evidence_id = make_id(
        "Evidence",
        paper_id,
        quote,
        page,
        mode,
        evidence_kind,
    )
    graph.add_node(
        evidence_id,
        "Evidence",
        f"Evidence | p. {page or '?'}",
        {
            "paper_id": paper_id,
            "evidence_kind": evidence_kind,
            "quote": quote,
            "page": page,
            "mode": mode,
            "verification_status": verification,
            "verification_score": score,
            "source_pdf": paper_properties.get("source_pdf", ""),
        },
        [paper_id],
    )
    graph.add_edge(evidence_id, "FROM_PAPER", paper_node_id)
    return evidence_id


def add_assertion(
    graph: GraphBuilder,
    paper_id: str,
    paper_node_id: str,
    subject_id: str,
    predicate: str,
    object_id: str,
    evidence_id: str | None,
    properties: dict[str, Any],
) -> str:
    assertion_id = make_id(
        "Assertion",
        paper_id,
        subject_id,
        predicate,
        object_id,
    )
    status = "source_grounded" if evidence_id else "structural_extraction"
    graph.add_node(
        assertion_id,
        "Assertion",
        f"Assertion | {predicate}",
        {
            "paper_id": paper_id,
            "predicate": predicate,
            "subject_id": subject_id,
            "object_id": object_id,
            "evidence_status": status,
            **properties,
        },
        [paper_id],
    )
    graph.add_edge(paper_node_id, "REPORTS_ASSERTION", assertion_id)
    graph.add_edge(assertion_id, "ASSERTS_SUBJECT", subject_id)
    graph.add_edge(assertion_id, "ASSERTS_OBJECT", object_id)
    if evidence_id:
        graph.add_edge(assertion_id, "SUPPORTED_BY", evidence_id)
    return assertion_id


def add_process_events(
    graph: GraphBuilder,
    base_nodes: dict[str, dict[str, Any]],
    base_edges: list[dict[str, Any]],
    origins: dict[str, set[str]],
    process_sources: dict[str, dict[str, str]],
    paper_node_by_id: dict[str, str],
) -> dict[str, Any]:
    targets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    methods: dict[str, str] = {}
    for edge in base_edges:
        if edge["relation"] == "PRODUCES_OR_MODIFIES":
            targets[edge["source_id"]].append(edge)
        elif edge["relation"] == "USES_METHOD":
            methods[edge["source_id"]] = edge["target_id"]

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for step_id, target_edges in targets.items():
        node_props = base_nodes[step_id]["properties"]
        paper_id = paper_for_node(origins, step_id)
        for target_edge in target_edges:
            edge_props = target_edge["properties"]
            quote = (
                edge_props.get("verified_pdf_quote")
                or edge_props.get("source_quote")
                or node_props.get("verified_pdf_quote")
                or node_props.get("source_quote")
                or process_sources.get(step_id, {}).get("process_raw_text", "")
            )
            page = edge_props.get("evidence_page") or node_props.get("evidence_page") or ""
            relation_scope = norm(edge_props.get("relation_scope", ""))
            is_explicit_shared_action = relation_scope == "shared"
            identity_basis = (
                "explicit_shared_source_action"
                if is_explicit_shared_action
                else "target_specific_source_step"
            )
            identity_token = "" if is_explicit_shared_action else step_id
            key = (
                paper_id,
                methods.get(step_id, ""),
                norm(quote),
                clean_text(page),
                norm(node_props.get("temperature", "")),
                norm(node_props.get("time", "")),
                norm(node_props.get("ambient", "")),
                identity_basis,
                identity_token,
            )
            groups[key].append(
                {
                    "step_id": step_id,
                    "target_id": target_edge["target_id"],
                    "node_properties": node_props,
                    "edge_properties": edge_props,
                    "quote": clean_text(quote),
                    "page": clean_text(page),
                    "identity_basis": identity_basis,
                }
            )

    # A shared source sentence can still describe more than one atomic action.
    # Preserve repeated occurrences for the same target, then align those
    # occurrences across targets by their target-local sequence order.
    atomic_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for key, rows in groups.items():
        identity_basis = key[-2]
        if identity_basis != "explicit_shared_source_action":
            atomic_groups[(*key, 0)] = rows
            continue
        rows_by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            rows_by_target[row["target_id"]].append(row)
        for target_rows in rows_by_target.values():
            target_rows.sort(
                key=lambda row: (
                    numeric_order(row["node_properties"].get("process_step_order", "")) is None,
                    numeric_order(row["node_properties"].get("process_step_order", "")) or math.inf,
                    row["step_id"],
                )
            )
        occurrence_count = max(len(value) for value in rows_by_target.values())
        for occurrence_index in range(occurrence_count):
            atomic_groups[(*key, occurrence_index)] = [
                target_rows[occurrence_index]
                for target_rows in rows_by_target.values()
                if occurrence_index < len(target_rows)
            ]
    groups = atomic_groups

    step_to_event: dict[str, str] = {}
    target_sequences: dict[str, list[tuple[float, str]]] = defaultdict(list)
    event_to_evidence: dict[str, str] = {}
    event_count = 0
    assertion_count = 0
    grouping_audit: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items(), key=lambda item: repr(item[0])):
        (
            paper_id,
            method_id,
            quote_key,
            page,
            _,
            _,
            _,
            identity_basis,
            identity_token,
            atomic_occurrence_index,
        ) = key
        paper_node_id = paper_node_by_id[paper_id]
        paper_props = graph.nodes[paper_node_id]["properties"]
        method_name = ""
        if method_id:
            method_name = clean_text(base_nodes[method_id]["properties"].get("method_name", ""))
        quote = rows[0]["quote"]
        orders = sorted(
            {
                clean_text(row["node_properties"].get("process_step_order", ""))
                for row in rows
                if clean_text(row["node_properties"].get("process_step_order", ""))
            },
            key=lambda value: (
                numeric_order(value) is None,
                numeric_order(value) or math.inf,
                value,
            ),
        )
        temperatures = sorted(
            {
                clean_text(row["node_properties"].get("temperature", ""))
                for row in rows
                if clean_text(row["node_properties"].get("temperature", ""))
            }
        )
        times = sorted(
            {
                clean_text(row["node_properties"].get("time", ""))
                for row in rows
                if clean_text(row["node_properties"].get("time", ""))
            }
        )
        ambients = sorted(
            {
                clean_text(row["node_properties"].get("ambient", ""))
                for row in rows
                if clean_text(row["node_properties"].get("ambient", ""))
            }
        )
        scopes = sorted(
            {
                clean_text(row["edge_properties"].get("relation_scope", ""))
                for row in rows
                if clean_text(row["edge_properties"].get("relation_scope", ""))
            }
        )
        verification_values = [
            clean_text(row["edge_properties"].get("quote_verification", "")) for row in rows
        ]
        verification_scores = [
            clean_text(row["edge_properties"].get("verification_score", ""))
            for row in rows
            if clean_text(row["edge_properties"].get("verification_score", ""))
        ]
        event_id = make_id(
            "ProcessEvent",
            paper_id,
            method_id,
            quote_key,
            page,
            temperatures,
            times,
            ambients,
            identity_basis,
            identity_token,
            atomic_occurrence_index,
        )
        source_step_ids = sorted({row["step_id"] for row in rows})
        target_ids = sorted({row["target_id"] for row in rows})
        is_shared_action = identity_basis == "explicit_shared_source_action"
        graph.add_node(
            event_id,
            "Process_Event",
            f"Process Event | {method_name or 'method not reported'}",
            {
                "paper_id": paper_id,
                "method_name": method_name,
                "sequence_orders": orders,
                "temperature": temperatures,
                "time": times,
                "ambient": ambients,
                "relation_scopes": scopes,
                "event_identity_basis": identity_basis,
                "shared_action": is_shared_action,
                "atomic_occurrence_index": atomic_occurrence_index,
                "source_step_ids": source_step_ids,
                "source_row_count": len(rows),
                "target_count": len(target_ids),
                "recommended_analysis_use": rank_recommendation(
                    row["edge_properties"].get("recommended_analysis_use", "") for row in rows
                ),
                "quote_verification": sorted(set(verification_values)),
                "verification_scores": sorted(set(verification_scores)),
            },
            [paper_id],
        )
        if method_id:
            graph.add_edge(event_id, "USES_METHOD", method_id)
        first = rows[0]
        evidence_id = build_evidence_node(
            graph,
            paper_id,
            paper_node_id,
            paper_props,
            quote,
            page,
            clean_text(first["edge_properties"].get("evidence_mode", "")),
            clean_text(first["edge_properties"].get("quote_verification", "")),
            clean_text(first["edge_properties"].get("verification_score", "")),
            "process_event",
        )
        if evidence_id:
            graph.add_edge(event_id, "SUPPORTED_BY", evidence_id)
            event_to_evidence[event_id] = evidence_id

        target_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            target_rows[row["target_id"]].append(row)
            step_to_event[row["step_id"]] = event_id
        for target_id, grouped_rows in target_rows.items():
            edge_props: dict[str, Any] = {}
            for grouped_row in grouped_rows:
                edge_props = merge_dicts(edge_props, grouped_row["edge_properties"])
            edge_props["source_step_count"] = len(grouped_rows)
            edge_props["event_target_relation"] = "direct_target_binding"
            graph.add_edge(event_id, "APPLIES_TO", target_id, edge_props)
            add_assertion(
                graph,
                paper_id,
                paper_node_id,
                event_id,
                "APPLIES_TO",
                target_id,
                evidence_id,
                {
                    "relation_scope": edge_props.get("relation_scope", ""),
                    "verification_score": edge_props.get("verification_score", ""),
                    "recommended_analysis_use": edge_props.get("recommended_analysis_use", ""),
                },
            )
            assertion_count += 1
            order_numbers = [
                numeric_order(row["node_properties"].get("process_step_order", ""))
                for row in grouped_rows
            ]
            order_numbers = [value for value in order_numbers if value is not None]
            if order_numbers:
                target_sequences[target_id].append((min(order_numbers), event_id))
        merge_decision = (
            "merged_explicit_shared_action"
            if is_shared_action and len(source_step_ids) > 1
            else ("shared_scope_single_source_row" if is_shared_action else "kept_target_specific")
        )
        for row in rows:
            grouping_audit.append(
                {
                    "paper_id": paper_id,
                    "source_step_id": row["step_id"],
                    "process_event_id": event_id,
                    "target_id": row["target_id"],
                    "method_name": method_name,
                    "relation_scope": clean_text(row["edge_properties"].get("relation_scope", "")),
                    "identity_basis": identity_basis,
                    "atomic_occurrence_index": atomic_occurrence_index,
                    "merge_decision": merge_decision,
                    "group_source_row_count": len(rows),
                    "group_target_count": len(target_ids),
                    "process_step_order": clean_text(
                        row["node_properties"].get("process_step_order", "")
                    ),
                    "evidence_page": row["page"],
                    "source_quote": row["quote"],
                }
            )
        event_count += 1

    precedes_count = 0
    for target_id, entries in target_sequences.items():
        order_groups: dict[float, set[str]] = defaultdict(set)
        for order, event_id in entries:
            order_groups[order].add(event_id)
        ordered = sorted(order_groups.items())
        for (lower_order, lower_events), (upper_order, upper_events) in pairwise(ordered):
            for lower_event in lower_events:
                for upper_event in upper_events:
                    if lower_event == upper_event:
                        continue
                    graph.add_edge(
                        lower_event,
                        "PRECEDES",
                        upper_event,
                        {
                            "sequence_scope": "target_layer",
                            "target_id": target_id,
                            "lower_order": lower_order,
                            "upper_order": upper_order,
                            "ordering_confidence": (
                                "explicit"
                                if len(lower_events) == len(upper_events) == 1
                                else "group_order"
                            ),
                        },
                    )
                    precedes_count += 1

    return {
        "source_process_steps": len(targets),
        "process_events": event_count,
        "collapsed_source_rows": len(targets) - event_count,
        "event_target_relations": sum(
            node["properties"].get("target_count", 0)
            for node in graph.nodes.values()
            if node["node_type"] == "Process_Event"
        ),
        "duplicate_source_target_rows": len(targets)
        - sum(
            node["properties"].get("target_count", 0)
            for node in graph.nodes.values()
            if node["node_type"] == "Process_Event"
        ),
        "multi_target_events": sum(
            1
            for node in graph.nodes.values()
            if node["node_type"] == "Process_Event"
            and int(node["properties"].get("target_count", 0)) > 1
        ),
        "explicit_shared_events": sum(
            1
            for node in graph.nodes.values()
            if node["node_type"] == "Process_Event"
            and bool(node["properties"].get("shared_action", False))
        ),
        "target_specific_events": sum(
            1
            for node in graph.nodes.values()
            if node["node_type"] == "Process_Event"
            and not bool(node["properties"].get("shared_action", False))
        ),
        "event_assertions": assertion_count,
        "precedes_edges_before_deduplication": precedes_count,
        "step_to_event": step_to_event,
        "event_to_evidence": event_to_evidence,
        "grouping_audit": grouping_audit,
    }
