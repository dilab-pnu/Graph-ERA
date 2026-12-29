"""Only storage conventions live here; readers cannot see questions or perform inference."""

import csv
import json
from pathlib import Path
from .graph import require


def csv_graph(root):
    def rows(name):
        with (root / name).open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)

    origins = {}
    origin_file = "provenance/node_origins.csv"
    if (root / origin_file).is_file():
        for row in rows(origin_file):
            origins[row["node_id"]] = {
                value.strip() for value in row["paper_ids"].split(";") if value.strip()
            }
    for row in rows("nodes.csv"):
        i = row["node_id"]
        yield dict(
            kind="node",
            id=i,
            type=row["node_type"],
            label=row["display_label"],
            props=json.loads(row["properties_json"]),
            sources=sorted(origins.get(i, ())),
        )
    for row in rows("relationships.csv"):
        a, b = row["source_id"], row["target_id"]
        yield {
            "kind": "edge",
            "id": row["relationship_id"],
            "from": a,
            "to": b,
            "relation": row["relation"],
            "props": json.loads(row["properties_json"]),
            "sources": sorted(origins.get(a, set()) & origins.get(b, set())),
        }


def adjacency_db(path, mapping):
    """Typed adjacency storage. Declare each logical relation once, not its inverse copy."""
    import sqlite3

    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for i, t, orig, label, attrs in db.execute(
            "SELECT i,kind,original,label,attrs FROM nodes ORDER BY i"
        ):
            yield dict(
                kind="node",
                id=str(i),
                type=t,
                label=label,
                props=json.loads(attrs),
                sources=[json.dumps([t, orig])],
            )
        for i, t, adj in db.execute(
            "SELECT i,kind,adj FROM nodes JOIN edges USING(i) ORDER BY i"
        ):
            for name, targets in json.loads(adj).items():
                spec = mapping[t][name]
                if spec is None:
                    continue
                for j, dst in enumerate(targets):
                    yield {
                        "kind": "edge",
                        "id": json.dumps([i, name, j]),
                        "from": str(i),
                        "to": str(dst),
                        "relation": spec["relation"],
                        "directed": spec.get("directed", True),
                    }
    finally:
        db.close()


def records(path, mapping=None):
    path = Path(path)
    if path.is_dir():
        yield from csv_graph(path)
    elif mapping is not None:
        yield from adjacency_db(path, mapping)
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        for plural, kind in (("nodes", "node"), ("edges", "edge")):
            for row in raw.get(plural, []):
                require("kind" not in row, "Use nodes and edges for kind")
                yield dict(row, kind=kind)
