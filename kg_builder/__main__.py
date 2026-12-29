"""Build the model-facing M3D graph, retaining paper provenance separately."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from . import events, records

SCHEMA = Path(__file__).resolve().parents[1] / "graph" / "schema_model_core.json"
TABLES = (
    "metadata",
    "paper_stack",
    "transistor",
    "transistor_process",
    "circuit",
    "transistor_performance",
    "circuit_performance",
    "interlayer_dielectric",
    "interlayer_dielectric_process",
)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fields.split(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in writer.fieldnames})


def papers(root):
    folders = (
        [root]
        if (root / "metadata.csv").exists()
        else sorted(p.parent for p in root.glob("*/metadata.csv"))
    )
    if not folders:
        raise ValueError("Expected metadata.csv or a directory of paper folders")
    seen = set()
    for folder in folders:
        grouped = defaultdict(lambda: {k: [] for k in TABLES})
        for name in TABLES:
            for row in read(folder / (name + ".csv")):
                pid = row["paper_id"].strip()
                if not pid or ";" in pid or None in row or None in row.values():
                    raise ValueError(f"Malformed {name} record in {folder}")
                grouped[pid][name].append(
                    {k: "" if v == "FIGURE_NEEDED" else v for k, v in row.items()}
                )
        for pid, tables in grouped.items():
            if pid in seen or len(tables["metadata"]) != 1:
                raise ValueError(f"Missing or duplicated metadata for {pid}")
            seen.add(pid)
            yield pid, tables


def dumps(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def assemble(root):
    nodes, edges, origins = {}, {}, defaultdict(set)
    for pid, tables in papers(root):
        nr, er, steps, _, _ = records.build_graph(tables)
        by_id = {r["node_id"]: r for r in nr}
        (paper,) = [r for r in nr if r["node_type"] == "Paper"]
        graph = events.GraphBuilder()
        graph.add_node(
            paper["node_id"], "Paper", paper["display_label"], paper["properties"], [pid]
        )
        for row in er:
            row.setdefault("properties", {})
        events.add_process_events(
            graph,
            by_id,
            er,
            {key: {pid} for key in by_id},
            {r["process_step_id"]: r for r in steps},
            {pid: paper["node_id"]},
        )
        en, ee = graph.rows()
        for n in [r for r in nr if r["node_type"] != "Process_Step"] + [
            r for r in en if r["node_type"] == "Process_Event"
        ]:
            key, kind = n["node_id"], n["node_type"]
            if key in nodes:
                field = {
                    "Material": "material",
                    "Process_Method": "method_name",
                    "Element": "symbol",
                }.get(kind)
                prev = nodes[key]
                if (
                    not field
                    or kind != prev["node_type"]
                    or prev["properties"][field].casefold() != n["properties"][field].casefold()
                ):
                    raise ValueError(f"Node collision {key} in {pid}")
            n["display_label"] = n["display_label"].replace("\n", " | ")
            nodes.setdefault(key, n)
            origins[key].add(pid)
        for edge in [
            e for e in er if e["relation"] not in ("PRODUCES_OR_MODIFIES", "USES_METHOD")
        ] + [e for e in ee if e["relation"] in ("APPLIES_TO", "USES_METHOD")]:
            key = tuple(edge[k] for k in ("source_id", "relation", "target_id"))
            if key in edges:
                if edges[key]["properties"] == edge["properties"]:
                    continue
                raise ValueError(f"Repeated relationship in {pid}: {key}")
            props = edge["properties"]
            if key[1] == "MADE_OF" and "component_order" in props:
                props.update(
                    component_orders=[int(v) for v in props["component_order"].split(";")],
                    material_representation="ordered_stack_component",
                )
                if "component_thickness" in props:
                    props["component_thicknesses"] = [
                        v.strip() for v in props["component_thickness"].split(";")
                    ]
            edges[key] = dict(
                edge, relationship_id="REL:" + hashlib.sha256(dumps(key).encode()).hexdigest()[:16]
            )
    return [nodes[i] for i in sorted(nodes)], [edges[i] for i in sorted(edges)], origins


def curated(root):
    """Read reviewed full records; strip audit-only fields during export."""

    def rows(name):
        return [dict(r, properties=json.loads(r["properties_json"])) for r in read(root / name)]

    origins = {}
    for r in read(root / "provenance" / "node_origins.csv"):
        k = r["node_id"]
        if k in origins:
            raise ValueError("Repeated origin: " + k)
        origins[k] = {i.strip() for i in r["paper_ids"].split(";") if i.strip()}
    return rows("nodes.csv"), rows("relationships.csv"), origins


def export(dest, nodes, edges, origins, expected=None):
    schema = json.loads(SCHEMA.read_bytes())
    types = {n["node_id"]: n["node_type"] for n in nodes}
    papers = [n for n, t in types.items() if t == "Paper"]
    ids = [pid for n in papers for pid in origins[n]]
    if (
        not ids
        or len(set(ids)) != len(papers)
        or any(len(origins[n]) != 1 for n in papers)
        or len(types) != len(nodes)
        or types.keys() != origins.keys()
    ):
        raise ValueError("Invalid nodes or paper provenance")
    if expected is not None and len(papers) != expected:
        raise ValueError(f"Expected {expected} papers; found {len(papers)}")
    known = set(ids)
    for n in nodes:
        key = n["node_id"]
        if not origins[key] or not origins[key] <= known:
            raise ValueError("Unknown source for " + key)
        allowed = schema["node_property_schema"][types[key]]
        n["properties_json"] = dumps(
            {
                k: v
                for k, v in n["properties"].items()
                if k in allowed and v not in (None, "", [], {})
            }
        )
    if len({r["relationship_id"] for r in edges}) != len(edges):
        raise ValueError("Non-unique relationship IDs")
    for e in edges:
        a, b, r = e["source_id"], e["target_id"], e["relation"]
        if [types[a], types[b]] not in schema["relation_signatures"][r] or origins[a].isdisjoint(
            origins[b]
        ):
            raise ValueError(f"Invalid link {a} {r} {b}")
        allowed = schema["relationship_property_schema"][r]
        e["properties_json"] = dumps({k: v for k, v in e["properties"].items() if k in allowed})
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "graph"
        (stage / "provenance").mkdir(parents=True)
        write(stage / "nodes.csv", "node_id node_type display_label properties_json", nodes)
        write(
            stage / "relationships.csv",
            "relationship_id source_id relation target_id properties_json",
            edges,
        )
        write(
            stage / schema["provenance_sidecar"],
            "node_id node_type paper_ids",
            (
                {"node_id": n, "node_type": types[n], "paper_ids": "; ".join(sorted(origins[n]))}
                for n in types
            ),
        )
        (stage / SCHEMA.name).write_bytes(SCHEMA.read_bytes())
        stage.rename(dest)
    print(f"{len(papers)} papers, {len(nodes)} nodes, {len(edges)} relationships")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--curated",
        action="store_true",
        help="Read enriched nodes, relationships and provenance instead of extraction tables",
    )
    cli.add_argument("--expect-papers", type=int)
    args = cli.parse_args()
    export(args.output, *(curated if args.curated else assemble)(args.input), args.expect_papers)
