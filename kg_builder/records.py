"""Paper-local entities, ordered material stacks and process steps."""

from __future__ import annotations

import hashlib
import re
import textwrap
from collections import Counter

from .canonicalization import VocabularyCanonicalizer, assert_protected_distinctions
from .composition import MaterialCompositionResolver, element_metadata


def first_nonempty(rows: list[dict[str, str]], field: str) -> str:
    for row in rows:
        value = row.get(field, "").strip()
        if value:
            return value
    return ""


def slug(value: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return clean[:36] or "blank"


def make_id(node_type: str, *parts: str) -> str:
    raw = "|".join(parts)
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    return f"{node_type}:{slug(parts[-1] if parts else node_type)}:{digest}"


def split_labels(value: str) -> list[str]:
    return [part.strip() for part in value.split(";") if part.strip()]


THICKNESS_UNIT_RE = re.compile(r"(?:nm|um|µm|μm|Å|A)\b", re.IGNORECASE)
LEADING_THICKNESS_RE = re.compile(
    r"^\s*(?P<thickness>\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*"
    r"(?:nm|um|µm|μm|Å|A))\s+(?P<material>.+?)\s*$",
    re.IGNORECASE,
)


def normalize_component_thickness(value: str, inherited_unit: str = "") -> str:
    clean = value.strip().replace("–", "-")
    clean = re.sub(r"(?<=\d)-(?=(?:nm|um|µm|μm|Å|A)\b)", " ", clean, flags=re.IGNORECASE)
    clean = clean.strip(" -")
    if clean and inherited_unit and not THICKNESS_UNIT_RE.search(clean):
        clean = f"{clean} {inherited_unit}"
    return re.sub(r"\s+", " ", clean)


def split_material_expression(material: str, thickness: str) -> list[dict[str, str | int]]:
    """Split a slash-delimited expression while preserving the physical layer node."""

    raw_parts = [part.strip() for part in material.split("/") if part.strip()]
    if len(raw_parts) <= 1:
        return [
            {
                "material": material.strip(),
                "component_order": 1,
                "component_thickness": thickness.strip(),
            }
        ]

    thickness_parts = [part.strip() for part in thickness.split("/")] if "/" in thickness else []
    inherited_unit = ""
    unit_matches = list(THICKNESS_UNIT_RE.finditer(thickness))
    if unit_matches:
        inherited_unit = unit_matches[-1].group(0)

    components: list[dict[str, str | int]] = []
    for index, raw_part in enumerate(raw_parts, start=1):
        component_material = raw_part
        component_thickness = ""
        leading = LEADING_THICKNESS_RE.match(raw_part)
        if leading:
            component_material = leading.group("material").strip()
            component_thickness = normalize_component_thickness(leading.group("thickness"))
        elif len(thickness_parts) == len(raw_parts):
            component_thickness = normalize_component_thickness(
                thickness_parts[index - 1],
                inherited_unit,
            )
        components.append(
            {
                "material": component_material,
                "component_order": index,
                "component_thickness": component_thickness,
            }
        )
    return components


def classify_material_expression(material: str, layer_type: str, owner_type: str) -> str:
    if "/" not in material:
        return "single_material"
    lower = material.casefold()
    if material.strip().casefold() == "ag/agcl":
        return "reference_electrode"
    if any(
        marker in lower
        for marker in (
            "binder",
            "cross-linked",
            "polystyrene",
            "poly(",
            "p3ht/",
            "/plcl",
        )
    ):
        return "blend_or_composite"
    if owner_type == "Interlayer_Dielectric" or "dielectric" in layer_type.casefold():
        return "hybrid_dielectric"
    if layer_type.casefold() in {"channel", "semiconductor", "active_layer"}:
        return "heterostructure"
    return "layer_stack"


def compact_label(node_type: str, props: dict[str, str]) -> str:
    if node_type == "Paper":
        return "Paper\n" + textwrap.fill(props.get("title", ""), 27)
    if node_type == "M3D_Device_Stack":
        budget = props.get("thermal_budget") or "not reported"
        return f"M3D Device Stack\nthermal budget: {budget}"
    if node_type == "Transistor":
        return "Transistor\n" + textwrap.fill(props.get("transistor_label", ""), 22)
    if node_type == "Transistor_Layer":
        values = [
            props.get("layer_type", ""),
            props.get("material", ""),
            props.get("thickness", ""),
        ]
        return "Layer\n" + "\n".join(value for value in values if value)
    if node_type == "Interlayer_Dielectric":
        values = [props.get("ild_label", ""), props.get("thickness", "")]
        return "ILD\n" + "\n".join(value for value in values if value)
    if node_type == "Material":
        return "Material\n" + props.get("material", "")
    if node_type == "Element":
        return f"Element\n{props.get('symbol', '')}"
    if node_type == "Circuit":
        return "Circuit\n" + textwrap.fill(props.get("circuit_label", ""), 20)
    if node_type.endswith("Performance"):
        value = " ".join(filter(None, [props.get("value", ""), props.get("unit", "")]))
        return textwrap.fill(f"{props.get('metric', '')}\n{value}", 20)
    if node_type == "Process_Step":
        return f"Process Step\norder {props.get('process_step_order') or '?'}"
    if node_type == "Process_Method":
        return "Method\n" + textwrap.fill(props.get("method_name", ""), 20)
    return node_type


def build_graph(tables):
    metadata = tables["metadata"]
    paper_id = metadata[0]["paper_id"]
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    process_sources: list[dict] = []
    term_alias_counts: Counter[tuple[str, str, str, str]] = Counter()
    canonicalizer = VocabularyCanonicalizer()
    composition_resolver = MaterialCompositionResolver()
    assert_protected_distinctions(canonicalizer)

    def add_node(node_id: str, node_type: str, props: dict[str, str], rank: int) -> None:
        clean_props = {
            key: value.strip() for key, value in props.items() if value and value.strip()
        }
        nodes[node_id] = {
            "node_id": node_id,
            "node_type": node_type,
            "display_label": compact_label(node_type, clean_props),
            "properties": clean_props,
            "rank": rank,
        }

    def add_edge(
        source: str,
        relation: str,
        target: str,
        properties: dict[str, str | float | bool] | None = None,
    ) -> None:
        if source not in nodes or target not in nodes:
            raise ValueError(f"Invalid edge endpoint: {source} -[{relation}]-> {target}")
        edge = {"source_id": source, "relation": relation, "target_id": target}
        if properties:
            edge["properties"] = properties
        edges.append(edge)

    paper_node = make_id("Paper", paper_id)
    stack_node = make_id("Stack", paper_id)
    add_node(
        paper_node,
        "Paper",
        {field: metadata[0].get(field, "") for field in ("title", "journal", "doi", "year")},
        0,
    )
    stack = tables["paper_stack"][0] if tables["paper_stack"] else {}
    add_node(stack_node, "M3D_Device_Stack", {"thermal_budget": stack.get("thermal_budget", "")}, 1)
    add_edge(paper_node, "REPORTS", stack_node)

    material_ids: dict[str, str] = {}
    method_ids: dict[str, str] = {}
    element_ids: dict[str, str] = {}
    unresolved_materials: set[str] = set()
    material_stack_audit: list[dict[str, str | int]] = []

    def attach_elements(material_id: str, canonical_material: str) -> None:
        composition = composition_resolver.resolve(canonical_material)
        if not composition.resolved:
            unresolved_materials.add(canonical_material)
            return
        for component in composition.components:
            if component.symbol not in element_ids:
                element_id = make_id("Element", component.symbol)
                add_node(element_id, "Element", element_metadata(component.symbol), 6)
                element_ids[component.symbol] = element_id
            properties: dict[str, str | float | bool] = {
                "composition_rule": composition.rule,
                "composition_complete": composition.complete,
            }
            if component.amount is not None:
                properties["stoichiometric_coefficient"] = component.amount
            add_edge(
                material_id,
                "CONTAINS_ELEMENT",
                element_ids[component.symbol],
                properties,
            )

    def material_node(material: str) -> str:
        term = canonicalizer.material(material)
        key = " ".join(term.canonical.casefold().split())
        term_alias_counts[("material", term.source, term.canonical, term.rule)] += 1
        if key not in material_ids:
            node_id = make_id("Material", key)
            add_node(
                node_id,
                "Material",
                {"material": term.canonical, "source_terms": term.source},
                5,
            )
            material_ids[key] = node_id
            attach_elements(node_id, term.canonical)
        else:
            node_id = material_ids[key]
            source_terms = set(nodes[node_id]["properties"].get("source_terms", "").split("; "))
            source_terms.add(term.source)
            nodes[node_id]["properties"]["source_terms"] = "; ".join(
                sorted(source_terms, key=str.casefold)
            )
        return material_ids[key]

    def method_node(method: str) -> str:
        term = canonicalizer.method(method)
        key = " ".join(term.canonical.casefold().split())
        term_alias_counts[("method", term.source, term.canonical, term.rule)] += 1
        if key not in method_ids:
            node_id = make_id("Method", key)
            add_node(
                node_id,
                "Process_Method",
                {"method_name": term.canonical, "source_terms": term.source},
                5,
            )
            method_ids[key] = node_id
        else:
            node_id = method_ids[key]
            source_terms = set(nodes[node_id]["properties"].get("source_terms", "").split("; "))
            source_terms.add(term.source)
            nodes[node_id]["properties"]["source_terms"] = "; ".join(
                sorted(source_terms, key=str.casefold)
            )
        return method_ids[key]

    def attach_material_expression(
        owner_id: str,
        owner_type: str,
        owner_label: str,
        material: str,
        thickness: str,
        layer_type: str = "",
    ) -> None:
        components = split_material_expression(material, thickness)
        relation_type = classify_material_expression(material, layer_type, owner_type)
        grouped: dict[str, dict[str, object]] = {}
        for component in components:
            component_material = str(component["material"]).strip()
            if not component_material:
                continue
            material_id = material_node(component_material)
            group = grouped.setdefault(
                material_id,
                {
                    "orders": [],
                    "thicknesses": [],
                },
            )
            group["orders"].append(str(component["component_order"]))
            component_thickness = str(component["component_thickness"]).strip()
            if component_thickness:
                group["thicknesses"].append(component_thickness)

        for material_id, group in grouped.items():
            properties: dict[str, str | float | bool] = {}
            if len(components) > 1:
                properties = {
                    "component_order": "; ".join(group["orders"]),
                    "component_count": str(len(components)),
                    "component_relation": relation_type,
                    "source_material_expression": material,
                }
                if thickness:
                    properties["source_thickness"] = thickness
                if group["thicknesses"]:
                    properties["component_thickness"] = "; ".join(group["thicknesses"])
            add_edge(owner_id, "MADE_OF", material_id, properties)

        if len(components) > 1:
            for component in components:
                material_stack_audit.append(
                    {
                        "paper_id": paper_id,
                        "owner_type": owner_type,
                        "owner_label": owner_label,
                        "source_material_expression": material,
                        "source_thickness": thickness,
                        "component_relation": relation_type,
                        "component_order": int(component["component_order"]),
                        "component_material": str(component["material"]),
                        "component_thickness": str(component["component_thickness"]),
                    }
                )

    transistor_ids: dict[str, str] = {}
    layer_ids: dict[tuple[str, str], str] = {}
    transistor_groups: dict[str, list[dict[str, str]]] = {}
    for row in tables["transistor"]:
        transistor_groups.setdefault(row.get("transistor_label", "").strip(), []).append(row)

    for transistor_label, rows in transistor_groups.items():
        if not transistor_label:
            continue
        transistor_id = make_id("Transistor", paper_id, transistor_label)
        transistor_ids[transistor_label] = transistor_id
        add_node(
            transistor_id,
            "Transistor",
            {
                "transistor_label": transistor_label,
                "tier_order": first_nonempty(rows, "tier_order"),
                "polarity": first_nonempty(rows, "polarity"),
                "device_structure": first_nonempty(rows, "device_structure"),
            },
            2,
        )
        add_edge(stack_node, "HAS_TRANSISTOR", transistor_id)
        for row in rows:
            layer_label = row.get("layer_label", "").strip()
            if not layer_label:
                continue
            layer_id = make_id("Layer", paper_id, transistor_label, layer_label)
            layer_ids[(transistor_label, layer_label)] = layer_id
            add_node(
                layer_id,
                "Transistor_Layer",
                {
                    "layer_label": layer_label,
                    "layer_type": row.get("layer_type", ""),
                    "material": row.get("layer_material", ""),
                    "thickness": row.get("layer_thickness", ""),
                },
                3,
            )
            add_edge(transistor_id, "HAS_LAYER", layer_id)
            material = row.get("layer_material", "").strip()
            if material:
                attach_material_expression(
                    layer_id,
                    "Transistor_Layer",
                    f"{transistor_label}::{layer_label}",
                    material,
                    row.get("layer_thickness", ""),
                    row.get("layer_type", ""),
                )

    ild_ids: dict[str, str] = {}
    for row in tables["interlayer_dielectric"]:
        ild_label = row.get("ild_label", "").strip()
        if not ild_label:
            continue
        ild_id = make_id("ILD", paper_id, ild_label)
        ild_ids[ild_label] = ild_id
        add_node(
            ild_id,
            "Interlayer_Dielectric",
            {"ild_label": ild_label, "thickness": row.get("thickness", "")},
            2,
        )
        add_edge(stack_node, "HAS_INTERLAYER_DIELECTRIC", ild_id)
        material = row.get("material", "").strip()
        if material:
            attach_material_expression(
                ild_id,
                "Interlayer_Dielectric",
                ild_label,
                material,
                row.get("thickness", ""),
            )

    circuit_ids: dict[str, str] = {}
    for row in tables["circuit"]:
        circuit_label = row.get("circuit_label", "").strip()
        if not circuit_label:
            continue
        circuit_id = make_id("Circuit", paper_id, circuit_label)
        circuit_ids[circuit_label] = circuit_id
        add_node(
            circuit_id,
            "Circuit",
            {"circuit_label": circuit_label, "circuit_type": row.get("circuit_type", "")},
            2,
        )
        add_edge(stack_node, "DEMONSTRATES_CIRCUIT", circuit_id)
        for label in split_labels(row.get("composed_of_transistor_labels", "")):
            if label not in transistor_ids:
                raise ValueError(
                    f"Circuit {circuit_label!r} references unknown transistor {label!r}"
                )
            add_edge(circuit_id, "COMPOSED_OF", transistor_ids[label])

    for index, row in enumerate(tables["transistor_performance"], start=1):
        label = row.get("transistor_label", "").strip()
        if label not in transistor_ids:
            raise ValueError(f"Transistor performance references unknown transistor {label!r}")
        perf_id = make_id("TPerf", paper_id, label, str(index))
        add_node(
            perf_id,
            "Transistor_Performance",
            {
                field: row.get(field, "")
                for field in ("metric", "value", "unit", "qualifier", "condition")
            },
            3,
        )
        add_edge(transistor_ids[label], "HAS_PERFORMANCE", perf_id)

    for index, row in enumerate(tables["circuit_performance"], start=1):
        label = row.get("circuit_label", "").strip()
        if label not in circuit_ids:
            raise ValueError(f"Circuit performance references unknown circuit {label!r}")
        perf_id = make_id("CPerf", paper_id, label, str(index))
        add_node(
            perf_id,
            "Circuit_Performance",
            {
                field: row.get(field, "")
                for field in ("metric", "value", "unit", "qualifier", "condition")
            },
            3,
        )
        add_edge(circuit_ids[label], "HAS_PERFORMANCE", perf_id)

    for index, row in enumerate(tables["transistor_process"], start=1):
        transistor_label = row.get("transistor_label", "").strip()
        layer_label = row.get("layer_label", "").strip()
        target = layer_ids.get((transistor_label, layer_label))
        if not target:
            raise ValueError(
                f"Process references unknown layer {(transistor_label, layer_label)!r}"
            )
        step_id = make_id(
            "ProcessStep",
            paper_id,
            transistor_label,
            layer_label,
            row.get("process_step_order", ""),
            str(index),
        )
        add_node(
            step_id,
            "Process_Step",
            {
                "process_step_order": row.get("process_step_order", ""),
                "temperature": row.get("process_temperature", ""),
                "time": row.get("process_time", ""),
                "ambient": row.get("process_ambient", ""),
            },
            4,
        )
        add_edge(step_id, "PRODUCES_OR_MODIFIES", target)
        method = row.get("method", "").strip()
        if method:
            add_edge(step_id, "USES_METHOD", method_node(method))
        process_sources.append(
            {
                "process_step_id": step_id,
                "target_type": "Transistor_Layer",
                "target_label": f"{transistor_label}::{layer_label}",
                "source_method": method,
                "canonical_method": canonicalizer.method(method).canonical if method else "",
                "process_raw_text": row.get("process_raw_text", ""),
            }
        )

    for index, row in enumerate(tables["interlayer_dielectric_process"], start=1):
        ild_label = row.get("ild_label", "").strip()
        target = ild_ids.get(ild_label)
        if not target:
            raise ValueError(f"ILD process references unknown ILD {ild_label!r}")
        step_id = make_id(
            "ProcessStep",
            paper_id,
            ild_label,
            row.get("process_step_order", ""),
            str(index),
        )
        add_node(
            step_id,
            "Process_Step",
            {
                "process_step_order": row.get("process_step_order", ""),
                "temperature": row.get("process_temperature", ""),
                "time": row.get("process_time", ""),
                "ambient": row.get("process_ambient", ""),
            },
            4,
        )
        add_edge(step_id, "PRODUCES_OR_MODIFIES", target)
        method = row.get("method", "").strip()
        if method:
            add_edge(step_id, "USES_METHOD", method_node(method))
        process_sources.append(
            {
                "process_step_id": step_id,
                "target_type": "Interlayer_Dielectric",
                "target_label": ild_label,
                "source_method": method,
                "canonical_method": canonicalizer.method(method).canonical if method else "",
                "process_raw_text": row.get("process_raw_text", ""),
            }
        )

    if any(
        edge["source_id"] == stack_node and edge["relation"] == "HAS_PROCESS_STEP" for edge in edges
    ):
        raise AssertionError("Stack-to-process edges are forbidden by the final KG schema")

    node_rows = list(nodes.values())
    term_alias_rows = [
        {
            "term_type": term_type,
            "source_term": source,
            "canonical_term": canonical,
            "rule": rule,
            "occurrences": count,
        }
        for (term_type, source, canonical, rule), count in sorted(term_alias_counts.items())
    ]
    summary = {
        "paper_id": paper_id,
        "node_count": len(node_rows),
        "edge_count": len(edges),
        "node_types": dict(sorted(Counter(row["node_type"] for row in node_rows).items())),
        "edge_types": dict(sorted(Counter(row["relation"] for row in edges).items())),
        "vocabulary": {
            "material_source_terms": len(
                {row["source_term"] for row in term_alias_rows if row["term_type"] == "material"}
            ),
            "material_canonical_nodes": len(material_ids),
            "method_source_terms": len(
                {row["source_term"] for row in term_alias_rows if row["term_type"] == "method"}
            ),
            "method_canonical_nodes": len(method_ids),
            "changed_term_occurrences": sum(
                int(row["occurrences"])
                for row in term_alias_rows
                if row["source_term"] != row["canonical_term"]
            ),
            "element_nodes": len(element_ids),
            "material_element_edges": sum(edge["relation"] == "CONTAINS_ELEMENT" for edge in edges),
            "resolved_material_nodes": len(material_ids) - len(unresolved_materials),
            "unresolved_material_nodes": sorted(unresolved_materials, key=str.casefold),
        },
        "validation": {
            "unknown_edge_endpoints": 0,
            "unknown_circuit_transistor_references": 0,
            "unknown_process_targets": 0,
            "stack_to_process_edges": 0,
        },
        "material_stack_components": material_stack_audit,
    }
    return node_rows, edges, process_sources, term_alias_rows, summary
