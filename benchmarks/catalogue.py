"""GRBench MAG backend. No dependency on the question split or answers."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from graph_era.search import PIN, Encoder, nem

TYPES = ("paper", "author", "venue")
# Relation name, as stored in the source adjacency list -> target type.
LINKS = {
    "paper": {"reference": "paper", "cited_by": "paper", "author": "author", "venue": "venue"},
    "author": {"paper": "paper"},
    "venue": {"paper": "paper"},
}
VERSION = "grbench-mag-1"
CHUNK = 4096


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path = Path(path)
    with path.with_suffix(".part").open("w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    path.with_suffix(".part").replace(path)


def dump(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def source(path):
    import ijson

    # One stream per type keeps paper IDs contiguous regardless of object key order.
    with path.open("rb") as f:
        groups = [v for p, e, v in ijson.parse(f) if p == "" and e == "map_key"]
    check(sorted(groups) == sorted(t + "_nodes" for t in TYPES), groups)
    for kind in TYPES:
        with path.open("rb") as f:
            for original, node in ijson.kvitems(f, kind + "_nodes", use_float=True):
                yield kind, str(original), node["features"], node["neighbors"]


def build(db, rows):
    db.executescript("""
        CREATE TABLE nodes(i INTEGER PRIMARY KEY, kind TEXT, original TEXT, label TEXT,
                           attrs TEXT, neighbours TEXT, UNIQUE(kind,original));
        CREATE VIRTUAL TABLE lex USING fts5(label, content='');
    """)
    node_counts, links = Counter(), Counter()
    for i, (kind, original, attrs, adj) in enumerate(rows, 1):
        check(set(adj) <= set(LINKS[kind]), (kind, list(adj)))
        label = str(attrs.get("title" if kind == "paper" else "name") or "")
        for rel, targets in adj.items():
            check(isinstance(targets, list), (kind, original, rel))
            links[kind + "." + rel] += len(targets)
        node_counts[kind] += 1
        db.execute(
            "INSERT INTO nodes VALUES (?,?,?,?,?,?)",
            (i, kind, original, label, dump(attrs), dump(adj)),
        )
        db.execute("INSERT INTO lex(rowid,label) VALUES (?,?)", (i, label))
        if i % 100000 == 0:
            db.commit()
            print("GRAPH", i, dict(node_counts), flush=True)
    db.commit()
    check(set(node_counts) == set(TYPES), node_counts)
    # Resolve by (type, source ID), not by name. Do not discard missing edges.
    ids = {k: {} for k in TYPES}
    for i, k, raw in db.execute("SELECT i,kind,original FROM nodes"):
        ids[k][raw] = i
    check(max(ids["paper"].values()) == node_counts["paper"], "paper order")
    db.execute("CREATE TABLE edges(i INTEGER PRIMARY KEY, adj TEXT)")
    for i, k, adj in db.execute("SELECT i,kind,neighbours FROM nodes ORDER BY i"):
        mapped = {}
        for rel, targets in json.loads(adj).items():
            dst = ids[LINKS[k][rel]]
            mapped[rel] = [dst[str(t)] for t in targets]
        db.execute("INSERT INTO edges VALUES (?,?)", (i, dump(mapped)))
    db.commit()
    return {"nodes": dict(node_counts), "adjacency_entries": dict(links)}


def documents(db, channel, start, stop):
    rows = db.execute(
        "SELECT kind,label,attrs FROM nodes WHERE i>? AND i<=? ORDER BY i", (start, stop)
    )
    for kind, label, attrs in rows:
        if channel == "nodes":
            yield kind + ": " + label
        else:
            check(kind == "paper", "Not a paper")
            yield "; ".join(f"{k}: {v}" for k, v in json.loads(attrs).items() if v)


def encode(db, folder, name, count, encoder):
    import numpy as np

    path = folder / (name + ".npy")
    progress = folder / (name + ".json")
    done = json.loads(progress.read_text()) if progress.exists() else []
    matrix = np.lib.format.open_memmap(
        path, mode="r+" if path.exists() else "w+", dtype="float32", shape=(count, nem.WIDTH)
    )
    check(matrix.shape == (count, nem.WIDTH) and matrix.dtype == np.float32, "bad cache")
    for part, lo in enumerate(range(0, count, CHUNK)):
        hi = min(count, lo + CHUNK)
        if part < len(done):
            check(hashlib.sha256(matrix[lo:hi]).hexdigest() == done[part], "bad checkpoint")
            continue
        texts = list(documents(db, name, lo, hi))
        order = sorted(range(len(texts)), key=lambda n: len(texts[n]))
        vectors = encoder.encode([texts[j] for j in order])
        nem.validate_vectors(vectors, hi - lo, nem.WIDTH)
        matrix[lo:hi][order] = vectors
        matrix.flush()
        done.append(hashlib.sha256(matrix[lo:hi]).hexdigest())
        save(progress, done)
        print("EMBED", name, hi, "/", count, flush=True)
    return sha(path)


def prepare(graph, folder, encoder, domain):
    identity = {
        "corpus": sha(graph),
        "encoder": encoder.identity,
        "code": sha(__file__),
        "format": VERSION,
        "domain": domain,
    }
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "source.json"
    if lock.exists():
        check(
            json.loads(lock.read_bytes()) == identity,
            "Changed corpus or encoder: use a new directory",
        )
    else:
        check(not any(folder.iterdir()), "Index directory must be empty")
        save(lock, identity)
    database = folder / "graph.db"
    if not database.exists():
        partial = folder / "build.db"
        partial.unlink(missing_ok=True)
        with closing(sqlite3.connect(partial)) as db:
            db.execute("pragma cache_size=-524288")
            spec = build(db, source(graph))
        save(folder / "database.json", {"hash": sha(partial), "statistics": spec})
        partial.replace(database)
    info = json.loads((folder / "database.json").read_bytes())
    spec = info["statistics"]
    counts = {"nodes": sum(spec["nodes"].values()), "papers": spec["nodes"]["paper"]}
    hashes = {"graph.db": sha(database)}
    check(hashes["graph.db"] == info["hash"], "Changed catalogue")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for name, n in counts.items():
            hashes[name + ".npy"] = encode(db, folder, name, n, encoder)
    save(
        folder / "ready.json",
        {"identity": identity, "hashes": hashes, "counts": counts, "graph": spec},
    )


def validate(folder, encoder, source_file=None):
    spec = json.loads((folder / "ready.json").read_bytes())
    identity = spec["identity"]
    check(
        identity["format"] == VERSION
        and identity["code"] == sha(__file__)
        and identity["encoder"] == encoder.identity
        and encoder.identity["preprocessing"] == PIN,
        "Index builder or encoder mismatch",
    )
    if source_file:
        check(identity["corpus"] == sha(source_file), "Graph does not match index")
    for name in ("nodes.npy", "papers.npy", "graph.db"):
        check(sha(folder / name) == spec["hashes"][name], "Changed index: " + name)
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--domain", required=True)
    args = parser.parse_args()
    prepare(args.graph, args.index, Encoder(args.encoder), args.domain)
