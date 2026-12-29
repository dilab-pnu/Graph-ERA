"""Versioned, disk-backed dual-view retrieval. No alternate encoder or lexical fallback."""

import json
from itertools import islice
import threading
from pathlib import Path
import numpy as np
from . import nemotron_embedding as nem
from .graph import key, file_hash, doc_text, require, dump

PIN = "787f23cffe620d81aca764f02a83b047827c8c861292a3cabc16724ed0c05536"
CHUNK = 1024


class Encoder:
    def __init__(self, checkpoint):
        require(file_hash(nem.__file__) == PIN, "Nemotron preprocessing mismatch")
        self.lock = threading.Lock()
        self.model = nem.TransformersNemotronEncoder(checkpoint, device="cuda")
        require(
            self.model.digest == nem.identity(nem.FILES), "Nemotron weights mismatch"
        )
        self.identity = dict(model=self.model.encoder_id, preprocessing=PIN)

    def encode(self, texts, query=False):
        with self.lock:
            vectors = (
                self.model.encode_queries if query else self.model.encode_documents
            )(texts)
        nem.validate_vectors(vectors, len(texts), nem.WIDTH)
        return vectors


def documents(g, channel):
    # Structural edges without attributes are retrievable through their endpoints and FTS.
    for i, payload in g.db.execute("SELECT rowid,payload FROM facts ORDER BY rowid"):
        r = json.loads(payload)
        if channel == "label":
            if r["kind"] == "node":
                yield i, " ".join([*r["types"], r["label"]])
        elif r["kind"] == "node" or r["props"]:
            yield i, doc_text(r)


def identity(g, enc):
    return dict(
        graph=g.version,
        encoder=enc.identity,
        representation="typed-label-record-v1",
        database=file_hash(g.path),
    )


def index(g, enc, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    info = identity(g, enc)
    for name in ("label", "record"):
        stream = documents(g, name)
        with (path / (name + ".ids")).open("xb") as ids, (path / (name + ".f32")).open(
            "xb"
        ) as vectors:
            while batch := list(islice(stream, CHUNK)):
                keys, texts = zip(*batch)
                values = enc.encode(list(texts))
                np.asarray(keys, dtype=np.int64).tofile(ids)
                values.astype(np.float32, copy=False).tofile(vectors)
    meta = dict(identity=info, files={p.name: file_hash(p) for p in path.iterdir()})
    (path / "ready.json").write_text(dump(meta), encoding="utf8")


class Search:
    def __init__(self, g, enc, path):
        path = Path(path)
        meta = json.loads((path / "ready.json").read_bytes())
        require(
            identity(g, enc) == meta["identity"],
            "Wrong graph, encoder, or representation",
        )
        self.digest = key(meta)
        self.enc = enc
        self.tables = []
        self.graph_version = g.version
        for name in ("label", "record"):
            ids, mat = [path / (name + ext) for ext in (".ids", ".f32")]
            for p in (ids, mat):
                require(file_hash(p) == meta["files"][p.name], "Corrupt dense table")
            keys = np.memmap(ids, mode="r", dtype=np.int64)
            require(
                mat.stat().st_size == len(keys) * nem.WIDTH * 4, "Invalid dense width"
            )
            table = np.memmap(
                mat, mode="r", dtype=np.float32, shape=(len(keys), nem.WIDTH)
            )
            for start in range(0, len(keys), CHUNK):
                block = table[start : start + CHUNK]
                nem.validate_vectors(block, len(block), nem.WIDTH)
            self.tables.append((name, keys, table))

    def __call__(self, g, query, depth=256):
        require(self.graph_version == g.version, "Search scope changed")
        require(bool(query.strip()), "Empty query")
        v = self.enc.encode([query], query=True)[0]
        channels = {
            "exact": g.find(label=query) + g.find("edge", label=query),
            "lexical": g.lexical(query, depth),
        }
        for name, ids, mat in self.tables:
            sim = mat @ v
            k = min(depth, len(sim))
            cut = np.partition(sim, len(sim) - k)[len(sim) - k]
            top = np.flatnonzero(sim > cut)
            top = np.r_[top, np.flatnonzero(sim == cut)[: k - len(top)]]
            channels[name] = [
                g.db.execute(
                    "SELECT ref FROM facts WHERE rowid=?", (int(ids[j]),)
                ).fetchone()[0]
                for j in sorted(top, key=lambda j: (-sim[j], j))
            ]
        ranks = {}
        for name, items in channels.items():
            for i, r in enumerate(items[:depth], 1):
                ranks.setdefault(r, {})[name] = i
        order = sorted(
            ranks,
            key=lambda r: (
                "exact" not in ranks[r],
                -sum(1 / (60 + i) for i in ranks[r].values()),
                r,
            ),
        )
        return {r: ranks[r] for r in order}
