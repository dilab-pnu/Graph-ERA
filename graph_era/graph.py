"""A read-only snapshot. All operations, including counts, see the same authorized subgraph."""

import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


def dump(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, allow_nan=False)


def key(v):
    return hashlib.sha256(dump(v).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strings(x):
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    require(
        isinstance(x, list) and all(isinstance(t, str) for t in x), "Expected strings"
    )
    return x


def doc_text(row):
    return " ".join([*row["types"], row["label"], dump(row["props"])])


def build(path, records, *, dictionary=None, scope="provided snapshot", permit=None):
    """Stream nodes then edges into a NEW database. Private records never enter its indexes."""
    path = Path(path)
    path.touch(exist_ok=False)
    db = sqlite3.connect(path)
    types = Counter()
    fields = defaultdict(set)
    patterns = Counter()
    try:
        db.executescript(
            """
        CREATE TABLE facts(ref TEXT UNIQUE, kind TEXT, label TEXT, folded TEXT, payload TEXT);
        CREATE TABLE tags(tag TEXT, ref TEXT);
        CREATE TABLE origins(origin TEXT, ref TEXT);
        CREATE TABLE arcs(src TEXT, rel TEXT, side TEXT, dst TEXT, edge TEXT);
        CREATE TABLE manifest(payload TEXT);
        CREATE VIRTUAL TABLE lex USING fts5(body,content='');
        """
        )
        digest = hashlib.sha256()
        for raw in records:
            if permit is not None and not permit(raw):
                continue
            kind = raw["kind"]
            require(kind in ("node", "edge"), "Unknown record kind")
            ident = raw["id"]
            require(isinstance(ident, str) and ident, "IDs must be nonempty strings")
            ref = kind[0] + ":" + ident
            tags = sorted(set(strings(raw.get("types", raw.get("type")))))
            obj = dict(
                kind=kind,
                id=ident,
                ref=ref,
                types=tags,
                label=raw.get("label", ident),
                props=raw.get("props", {}),
                sources=strings(raw.get("sources")),
            )
            require(
                isinstance(obj["props"], dict) and isinstance(obj["label"], str),
                "Bad properties or label",
            )
            if kind == "edge":
                a, b = "n:" + raw["from"], "n:" + raw["to"]
                ends = [
                    db.execute("SELECT payload FROM facts WHERE ref=?", (r,)).fetchone()
                    for r in (a, b)
                ]
                if not all(ends) and permit is not None:
                    continue
                require(all(ends), "Dangling edge or nodes not loaded first")
                rel = raw["relation"]
                directed = raw.get("directed", True)
                require(
                    type(directed) is bool and isinstance(rel, str) and rel,
                    "Invalid direction or relation",
                )
                obj.update(src=a, dst=b, relation=rel, directed=directed)
                obj["label"] = raw.get("label", rel)
                if not tags:
                    obj["types"] = tags = [rel]
                arcs = [(a, rel, "out" if directed else "both", b, ref)]
                if a != b or directed:
                    arcs.append((b, rel, "in" if directed else "both", a, ref))
                db.executemany("INSERT INTO arcs VALUES(?,?,?,?,?)", arcs)
                start, end = [tuple(json.loads(t[0])["types"]) for t in ends]
                patterns[(start, rel, end, directed)] += 1
            packed = dump(obj)
            digest.update((packed + "\n").encode())
            cur = db.execute(
                "INSERT INTO facts VALUES(?,?,?,?,?)",
                (ref, kind, obj["label"], obj["label"].casefold(), packed),
            )
            db.execute(
                "INSERT INTO lex(rowid,body) VALUES(?,?)",
                (cur.lastrowid, doc_text(obj)),
            )
            db.executemany("INSERT INTO tags VALUES(?,?)", [(t, ref) for t in tags])
            db.executemany(
                "INSERT INTO origins VALUES(?,?)",
                [(t, ref) for t in sorted(set(obj["sources"]))],
            )
            for tag in tags or [""]:
                types[kind, tag] += 1
                fields[kind, tag].update(obj["props"])
        require(any(k == "node" for k, t in types), "No readable nodes")
        db.executescript(
            """
        CREATE INDEX outgoing ON arcs(src,rel,side,dst,edge);
        CREATE INDEX typed ON tags(tag,ref);
        CREATE INDEX provenance ON origins(origin,ref);
        CREATE INDEX named ON facts(folded);
        CREATE INDEX kinds ON facts(kind);
        """
        )
        schema = [
            dict(kind=k, type=t, fields=sorted(fields[k, t]), count=n)
            for (k, t), n in sorted(types.items())
        ]
        schema.extend(
            dict(start=a, relation=r, end=b, directed=d, count=n)
            for (a, r, b, d), n in sorted(patterns.items())
        )
        meta = dict(
            format=1,
            scope=scope,
            dictionary=dictionary or {},
            schema=schema,
            content=digest.hexdigest(),
        )
        meta["version"] = key(meta)
        db.execute("INSERT INTO manifest VALUES(?)", (dump(meta),))
        db.commit()
        return meta["version"]
    finally:
        db.close()


class Graph:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        row = self.db.execute("SELECT payload FROM manifest").fetchone()
        require(row, "Unfinished snapshot")
        self.meta = json.loads(row[0])
        self.version = self.meta["version"]
        self.dictionary = self.meta["dictionary"]

    def close(self):
        self.db.close()

    def __getitem__(self, ref):
        row = self.db.execute(
            "SELECT payload FROM facts WHERE ref=?", (ref,)
        ).fetchone()
        if not row:
            raise ValueError("Unknown reference")
        return json.loads(row[0])

    def find(self, kind="node", tag="", label="", match="exact"):
        if match not in ("exact", "contains"):
            raise ValueError("Unknown label match")
        require(kind in ("node", "edge"), "Unknown kind")
        sql = "SELECT ref FROM facts WHERE kind=?"
        args = [kind]
        if tag:
            sql += " AND ref IN (SELECT ref FROM tags WHERE tag=?)"
            args.append(tag)
        if label:
            sql += " AND folded=?" if match == "exact" else " AND instr(folded,?)>0"
            args.append(label.casefold())
        return [r for r, in self.db.execute(sql + " ORDER BY ref", args)]

    def menu(self, ref):
        return [
            dict(relation=r, side=s, edges=n)
            for r, s, n in self.db.execute(
                "SELECT rel,side,count(*) FROM arcs WHERE src=? GROUP BY rel,side",
                (ref,),
            )
        ]

    def steps(self, ref, relation, side):
        yield from self.db.execute(
            "SELECT dst,edge FROM arcs WHERE src=? AND rel=? AND side=? ORDER BY dst,edge",
            (ref, relation, side),
        )

    def lexical(self, query, depth):
        words = dict.fromkeys(re.findall(r"\w+", query.casefold()))
        if not words:
            return []
        expr = " OR ".join('"' + w + '"' for w in words)
        return [
            r
            for r, in self.db.execute(
                "SELECT ref FROM lex JOIN facts ON facts.rowid=lex.rowid WHERE lex MATCH ? ORDER BY rank,lex.rowid LIMIT ?",
                (expr, depth),
            )
        ]

    def descriptions(self, tag=""):
        return [
            s
            for s in self.meta["schema"]
            if not tag
            or tag == s.get("type")
            or tag == s.get("relation")
            or tag in s.get("start", [])
            or tag in s.get("end", [])
        ]

    def by_source(self, source):
        return [
            r
            for r, in self.db.execute(
                "SELECT ref FROM origins WHERE origin=? ORDER BY ref", (source,)
            )
        ]
