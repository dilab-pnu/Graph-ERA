"""Read-only projection of the existing blind GRBench catalogue onto Graph-ERA's graph API."""

import json
import re
import sqlite3
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from graph_era.graph import Graph, file_hash, key, require
from graph_era.search import Search

from .catalogue import LINKS, TYPES

# The inverse view uses the exact adjacency from the release, never a text match.
REL = {
    ("paper", "author"): ("written_by", False),
    ("author", "paper"): ("written_by", True),
    ("paper", "venue"): ("published_in", False),
    ("venue", "paper"): ("published_in", True),
    ("paper", "reference"): ("cites", False),
    ("paper", "cited_by"): ("cites", True),
}


class Records:
    def __init__(self, database):
        self.uri = Path(database).resolve().as_uri() + "?mode=ro&immutable=1"
        self.local = threading.local()
        self.lookup = lru_cache(maxsize=1024)(self._lookup)
        self.size = self.db.execute("SELECT count(*) FROM nodes").fetchone()[0]

    @property
    def db(self):
        if not hasattr(self.local, "db"):
            self.local.db = sqlite3.connect(self.uri, uri=True)
        return self.local.db

    def __getitem__(self, i):
        return self.lookup(i)

    def _lookup(self, i):
        row = self.db.execute(
            "SELECT kind,original,label,attrs,adj FROM nodes JOIN edges USING(i) WHERE i=?", (i,)
        ).fetchone()
        if row is None:
            raise KeyError(i)
        kind, original, label, attrs, adj = row
        return {
            "type": kind,
            "original": original,
            "label": label,
            "features": json.loads(attrs),
            "adjacent": json.loads(adj),
        }

    def lexical(self, text, k):
        words = list(dict.fromkeys(re.findall(r"\w+", text.casefold())))
        if not words:
            return []
        expression = " OR ".join('"' + w + '"' for w in words)
        return [
            i
            for (i,) in self.db.execute(
                "SELECT rowid FROM lex WHERE lex MATCH ? ORDER BY rank,rowid LIMIT ?",
                (expression, k),
            )
        ]


def facts(node):
    attrs = {
        k: ", ".join(map(str, v)) if isinstance(v, list) else str(v)
        for k, v in node["features"].items()
        if v is not None and v != ""
    }
    degrees = {rel + "_count": str(len(v)) for rel, v in node["adjacent"].items()}
    return dict(node_type=node["type"], **attrs, **degrees)


FORWARD = {r: name for (t, name), (r, rev) in REL.items() if not rev}
REVERSE = {r: name for (t, name), (r, rev) in REL.items() if rev}


def labels(raw):
    index = {}
    for i, label in raw.db.execute("SELECT i,label FROM nodes"):
        k = label.casefold()
        prev = index.get(k)
        if prev is None:
            index[k] = i
        elif isinstance(prev, int):
            index[k] = [prev, i]
        else:
            prev.append(i)
    return index


class Projection(Graph):
    def __init__(self, raw, names, config):
        self.raw, self.names = raw, names
        self.db = self.raw.db
        self.path = self.raw.uri
        # Map the existing dense row keys to refs; expose all edges to cost validation.
        self.db.execute("""
            CREATE TEMP VIEW IF NOT EXISTS facts AS
            SELECT i AS rowid, 'n:'||i AS ref, 'node' AS kind FROM nodes
            UNION ALL
            SELECT NULL, 'e:'||e.i||':'||CASE a.key WHEN 'reference' THEN 'cites'
               WHEN 'author' THEN 'written_by' WHEN 'venue' THEN 'published_in' END
               ||':'||b.value||':'||b.key, 'edge'
            FROM edges e JOIN nodes n USING(i), json_each(e.adj) a, json_each(a.value) b
            WHERE n.kind='paper' AND a.key IN ('reference','author','venue')
        """)
        counts = config["graph"]
        schema, fields = [], {}
        for t in TYPES:
            fields[t] = {k + "_count": {"kind": "number", "unit": "1"} for k in LINKS[t]}
            if t == "paper":
                fields[t]["year"] = {"kind": "number", "unit": "1"}
            schema.append(
                {
                    "kind": "node",
                    "type": t,
                    "count": counts["nodes"][t],
                    "fields": sorted(
                        set(fields[t])
                        | {"mag_id"}
                        | set(
                            self.raw[
                                self.db.execute(
                                    "SELECT i FROM nodes WHERE kind=? LIMIT 1", (t,)
                                ).fetchone()[0]
                            ]["features"]
                        )
                    ),
                }
            )
        for rel, name in FORWARD.items():
            count = counts["adjacency_entries"].get("paper." + name, 0)
            target = LINKS["paper"][name]
            require(
                count == counts["adjacency_entries"].get(target + "." + REVERSE[rel], 0),
                "Inverse counts",
            )
            schema.extend(
                [
                    {"kind": "edge", "type": rel, "fields": [], "count": count},
                    {
                        "relation": rel,
                        "start": ["paper"],
                        "end": [target],
                        "directed": True,
                        "count": count,
                    },
                ]
            )
        self.dictionary = {
            "fields": fields,
            "definitions": {
                r: "paper -> " + LINKS["paper"][k] + " (" + k + " / inverse: " + REVERSE[r] + ")"
                for r, k in FORWARD.items()
            },
        }
        self.meta = {
            "scope": "GRBench "
            + config["identity"]["domain"]
            + " MAG snapshot. Counts refer to released adjacency lists.",
            "dictionary": self.dictionary,
            "schema": schema,
            "content": config["hashes"]["graph.db"],
        }
        self.version = self.meta["version"] = key([self.meta, file_hash(__file__)])

    def number(self, ref):
        require(
            re.fullmatch("n:[1-9][0-9]*", ref) and int(ref[2:]) <= self.raw.size, "Unknown node"
        )
        return int(ref[2:])

    def __getitem__(self, ref):
        if ref.startswith("n:"):
            obj = self.raw[self.number(ref)]
            return {
                "ref": ref,
                "id": ref[2:],
                "kind": "node",
                "types": [obj["type"]],
                "label": obj["label"],
                "props": dict(facts(obj), mag_id=obj["original"]),
                "sources": [obj["type"] + ":" + obj["original"]],
            }
        prefix, a, rel, b, pos = ref.split(":")
        require(prefix == "e" and rel in FORWARD and pos.isdecimal(), "Unknown edge")
        i, j = self.number("n:" + a), self.number("n:" + b)
        node = self.raw[i]
        dest = node["adjacent"].get(FORWARD[rel], [])
        require(
            node["type"] == "paper" and int(pos) < len(dest) and dest[int(pos)] == j,
            "Edge absent from source",
        )
        return {
            "ref": ref,
            "id": ref[2:],
            "kind": "edge",
            "label": rel,
            "types": [rel],
            "src": "n:" + a,
            "dst": "n:" + b,
            "relation": rel,
            "directed": True,
            "props": {},
            "sources": ["arc:" + ref[2:]],
        }

    def menu(self, ref):
        obj = self.raw[self.number(ref)]
        return sorted(
            [
                {"relation": r, "side": "in" if inv else "out", "edges": len(ids)}
                for name, ids in obj["adjacent"].items()
                if ids
                for r, inv in [REL[obj["type"], name]]
            ],
            key=lambda x: (x["relation"], x["side"]),
        )

    def steps(self, ref, relation, side):
        i = self.number(ref)
        obj = self.raw[i]
        for name, ids in obj["adjacent"].items():
            r, rev = REL[obj["type"], name]
            if (relation, side) != (r, "in" if rev else "out"):
                continue
            occurrences = Counter()
            for pos, j in enumerate(ids):
                if rev:
                    matches = [
                        n for n, x in enumerate(self.raw[j]["adjacent"][FORWARD[r]]) if x == i
                    ]
                    if occurrences[j] >= len(matches):
                        raise RuntimeError("Inconsistent reverse adjacency")
                    eid = f"e:{j}:{r}:{i}:{matches[occurrences[j]]}"
                    occurrences[j] += 1
                else:
                    eid = f"e:{i}:{r}:{j}:{pos}"
                yield f"n:{j}", eid

    def find(self, kind="node", tag="", label="", match="exact"):
        require(match in ("exact", "contains"), "Unknown label match")
        require(kind in ("node", "edge"), "Unknown kind")
        if kind == "edge":
            target = label.casefold()
            relations = {
                r
                for r in FORWARD
                if (not tag or tag == r)
                and (not label or (target == r if match == "exact" else target in r))
            }
            if not relations:
                return []
            return sorted(
                r
                for (r,) in self.db.execute("SELECT ref FROM facts WHERE kind='edge'")
                if r.split(":")[2] in relations
            )
        if label and match == "contains":
            target = label.casefold()
            return sorted(
                f"n:{i}"
                for i, name in self.db.execute(
                    "SELECT i,label FROM nodes WHERE ?='' OR kind=?", (tag, tag)
                )
                if target in name.casefold()
            )
        if label:
            ids = self.names.get(label.casefold(), [])
            if isinstance(ids, int):
                ids = [ids]
            return sorted(f"n:{i}" for i in ids if not tag or self.raw[i]["type"] == tag)
        return sorted(
            f"n:{i}"
            for (i,) in self.db.execute("SELECT i FROM nodes WHERE ?='' OR kind=?", (tag, tag))
        )

    def by_source(self, source):
        kind, _, original = source.partition(":")
        if kind == "arc":
            try:
                return [self["e:" + original]["ref"]]
            except (KeyError, ValueError):
                return []
        return [
            f"n:{i}"
            for (i,) in self.db.execute(
                "SELECT i FROM nodes WHERE kind=? AND original=?", (kind, original)
            )
        ]

    def lexical(self, query, depth):
        return [f"n:{i}" for i in self.raw.lexical(query, depth)]


class Retrieval(Search):
    """Use MAG row keys for typed labels and the contiguous paper feature view."""

    def __init__(self, graph, folder, spec, encoder):
        self.graph_version = graph.version
        self.enc = encoder
        self.tables = []
        for name, group in (("label", "nodes"), ("record", "papers")):
            matrix = np.load(folder / (group + ".npy"), mmap_mode="r", allow_pickle=False)
            require(len(matrix) == spec["counts"][group], "Row count mismatch")
            self.tables.append((name, np.arange(1, len(matrix) + 1), matrix))
        self.digest = key([spec, graph.version, "mag-rrf"])
