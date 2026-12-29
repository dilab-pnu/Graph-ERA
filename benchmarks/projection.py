"""Lossless M3D -> author graph format. No evaluation inputs are read here."""

import hashlib
import json
from collections import Counter

from graph_era.graph import require


def project(db):
    meta = json.loads(db.execute("SELECT payload FROM manifest").fetchone()[0])
    schema = meta["schema"]
    groups = {x["type"]: x["fields"] for x in schema if x.get("kind") == "node"}
    links = [x for x in schema if "relation" in x]
    paths = {t: set() for t in groups}
    definition = [
        "The examples illustrate tool syntax only. Use this graph schema for the current question.",
        (
            "Node IDs are decimal strings. All types have label, type, sources, ref, record "
            "(label and all available properties), and links (edge data by relation and neighbor ID). "
            "Optional unreported fields are absent. Use exact case."
        ),
        "Properties by node type:",
    ]
    for t, fields in groups.items():
        definition.append(t + ": " + (", ".join(fields) or "label"))
    definition.append("Neighbor keys: use REL from left to right and rev_REL from right to left.")
    for desc in links:
        (first,) = desc["start"]
        (last,) = desc["end"]
        rel = desc["relation"]
        require(desc["directed"], "Only directed M3D links are supported")
        paths[first].add(rel)
        paths[last].add("rev_" + rel)
        definition.append(f"{first} --{rel}--> {last}")

    graph = {t + "_nodes": {} for t in groups}
    by_ref = {}
    for i, raw in db.execute("SELECT rowid,payload FROM facts WHERE kind='node' ORDER BY rowid"):
        row = json.loads(raw)
        (t,) = row["types"]
        record = dict(type=t, label=row["label"], **row["props"])
        features = dict(record, record=record, ref=row["ref"], sources=row["sources"], links={})
        node = {"features": features, "neighbors": {k: [] for k in sorted(paths[t])}}
        graph[t + "_nodes"][str(i)] = node
        by_ref[row["ref"]] = (str(i), node)

    seen = Counter()
    for (raw,) in db.execute("SELECT payload FROM facts WHERE kind='edge' ORDER BY rowid"):
        e = json.loads(raw)
        require(e["directed"], "Unexpected undirected edge")
        seen[e["relation"]] += 1
        for a, b, prefix in [("src", "dst", ""), ("dst", "src", "rev_")]:
            _, node = by_ref[e[a]]
            target, _ = by_ref[e[b]]
            name = prefix + e["relation"]
            node["neighbors"][name].append(target)
            attrs = node["features"]["links"].setdefault(name, {})
            attrs.setdefault(target, []).append({k: e[k] for k in ("ref", "props", "sources")})

    # Compare each directed adjacency, including parallel edges, against the live SQLite arcs.
    left = Counter(
        (key, rel, dst, edge["ref"])
        for key, node in by_ref.values()
        for rel, table in node["features"]["links"].items()
        for dst, edges in table.items()
        for edge in edges
    )
    for src, rel, side, dst, edge in db.execute("SELECT src,rel,side,dst,edge FROM arcs"):
        key = (by_ref[src][0], ("rev_" if side == "in" else "") + rel, by_ref[dst][0], edge)
        require(left.pop(key, 0) == 1, "Unexpected or duplicate projected adjacency")
    require(not left, "Missing projected adjacency")
    payload = json.dumps(graph, ensure_ascii=False, separators=(",", ":")).encode()
    info = {
        "nodes": len(by_ref),
        "edges": sum(seen.values()),
        "types": len(groups),
        "relations": len(seen),
        "snapshot": meta["version"],
        "projection": hashlib.sha256(payload).hexdigest(),
    }
    return payload, "\n".join(definition), info
