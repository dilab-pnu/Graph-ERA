"""Offline checks; synthetic vectors here never enter a research run."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from benchmarks import catalogue, grbench, mag, rag, wire
from benchmarks.pages import manifest
from benchmarks.projection import project
from benchmarks.run import bank
from graph_era.graph import Graph, build
from graph_era.importers import csv_graph
from graph_era.runtime import save
from graph_era.search import PIN, nem

ROOT = Path(__file__).resolve().parents[1]


class UnitVectors:
    def __init__(self):
        self.identity = {"model": "fixture", "preprocessing": PIN}

    def encode(self, texts, query=False):
        out = np.zeros((len(texts), nem.WIDTH), dtype=np.float32)
        out[:, 0] = 1
        return out


class ResearchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_inputs_and_wire(self):
        path = self.root / "inputs.json"
        path.write_text('{"1":"a","1":"b"}')
        with self.assertRaises(ValueError):
            bank(path)
        path.write_text('{"1":{"question":"q","answer":"a"}}')
        with self.assertRaises(ValueError):
            bank(path)
        self.assertEqual(
            wire.parse("Action 2: Finish[4 nm]", "agent", ("Action", "2")), "Finish[4 nm]"
        )
        with self.assertRaises(ValueError):
            wire.parse("Action 1: Finish[4 nm]", "agent", ("Action", "2"))
        with self.assertRaises(ValueError):
            wire.parse("Judgment: [Yes] or [No]", "judge", None)

    @unittest.skipUnless(importlib.util.find_spec("rouge_score"), "install .[benchmarks]")
    def test_scoring(self):
        rows = {
            str(i): {"question": f"Query {i}", "answer": "Alpha", "level": "easy"} for i in range(3)
        }
        prompts = grbench.blind(rows)
        self.assertNotIn("Alpha", json.dumps(prompts))
        save(self.root / "manifest.json", {"questions": prompts, "dataset": "grbench"})
        for i, t in enumerate(("Alpha", "alpha")):
            save(
                self.root / f"{i}.result.json",
                {"qid": str(i), "status": "answered", "model_answer": t},
            )
        with self.assertRaises(ValueError):
            grbench.score(rows, self.root)
        total = grbench.score(rows, self.root, missing=True)
        self.assertAlmostEqual(total["EM"], 1 / 3)
        self.assertAlmostEqual(total["ROUGE_L_mean"], 2 / 3)
        rows["1"]["question"] = "Changed"
        with self.assertRaises(ValueError):
            grbench.score(rows, self.root, missing=True)

    @unittest.skipUnless(importlib.util.find_spec("ijson"), "install .[benchmarks]")
    def test_mag(self):
        def node(name, **adj):
            return {"features": {"name": name, "title": name}, "neighbors": adj}

        path = self.root / "graph.json"
        source = {
            "paper_nodes": {
                "1": node("Films", author=["1"], venue=["2"], reference=["2"]),
                "2": node("Films", cited_by=["1"]),
            },
            "author_nodes": {"1": node("A", paper=["1"])},
            "venue_nodes": {"2": node("Journal", paper=["1"])},
        }
        save(path, source)
        folder = self.root / "index"
        enc = UnitVectors()
        catalogue.prepare(path, folder, enc, "Test")
        catalogue.prepare(path, folder, enc, "Test")
        spec = catalogue.validate(folder, enc, path)
        raw = mag.Records(folder / "graph.db")
        g = mag.Projection(raw, mag.labels(raw), spec)
        try:
            self.assertEqual(g.find(label="FILMS"), ["n:1", "n:2"])
            self.assertEqual(g.find("node", "paper", "ilm", "contains"), ["n:1", "n:2"])
            for rel in ("written_by", "published_in", "cites"):
                ((target, edge),) = g.steps("n:1", rel, "out")
                self.assertEqual(list(g.steps(target, rel, "in")), [("n:1", edge)])
                self.assertEqual(g[edge]["dst"], target)
                self.assertIn(edge, g.find("edge", rel))
            search = mag.Retrieval(g, folder, spec, enc)
            hits = search(g, "Films")
            self.assertEqual(set(hits["n:1"]), {"label", "record", "lexical", "exact"})
            del search
        finally:
            raw.db.close()
            raw.lookup.cache_clear()
        with self.assertRaises(ValueError):
            catalogue.prepare(path, folder, enc, "Different")
        path.write_text("{}")
        with self.assertRaises(ValueError):
            catalogue.validate(folder, enc, path)

    @unittest.skipUnless(importlib.util.find_spec("pymatgen"), "install .[builder]")
    def test_extraction_to_graph_and_controls(self):
        from benchmarks.static import PropertyGraphStore, static_two_hop
        from kg_builder.__main__ import assemble, export

        folder = self.root / "graph"
        export(folder, *assemble(ROOT / "predictions/extraction_50/final_multi_agent"), expected=50)
        db = self.root / "study.sqlite"
        build(db, csv_graph(folder))
        with closing(Graph(db)) as g:
            self.assertEqual(len(manifest(g)), 50)
            raw, schema, info = project(g.db)
            self.assertEqual((info["nodes"], info["edges"]), (2680, 4314))
            self.assertIn("Process_Event --APPLIES_TO-->", schema)
            self.assertEqual(len(json.loads(raw)["Paper_nodes"]), 50)

        class Index:
            def encode_documents(self, texts):
                return np.ones((len(texts), 2), dtype=np.float32)

            encode_queries = encode_documents

        index = PropertyGraphStore(folder, Index())
        paths = static_two_hop(index, ["channel"], candidate_limit=2, seed_limit=1)
        self.assertEqual(len(paths["selected_seed_node_ids"]), 1)
        self.assertEqual(max(len(doc["relationship_ids"]) for doc in paths["documents"]), 2)

    def test_passage_boundaries(self):
        class Tokenizer:
            def encode(self, s, **kw):
                return list(s)

            def decode(self, ids, **kw):
                return "".join(ids)

        page = {
            "text": "abcde",
            "title": "ABC",
            "year": "2021",
            "doi": "X",
            "paper_id": "P",
            "pdf_page": 2,
        }
        chunks = rag.build_chunks([page], Tokenizer(), 3, 1)
        self.assertEqual([c["text"] for c in chunks], ["abc", "cde"])
        self.assertEqual(len({c["chunk_id"] for c in chunks}), 2)

    def test_vector_prompt_uses_the_ranked_passages(self):
        from types import SimpleNamespace

        class Tokens:
            def encode(self, text, **kw):
                return list(text)

            def decode(self, ids, **kw):
                return "".join(ids)

            def __call__(self, texts, **kw):
                return {"input_ids": [self.encode(t) for t in texts]}

        pages = [
            {
                "text": text,
                "title": "Title",
                "year": "2021",
                "doi": "X",
                "paper_id": "P",
                "pdf_page": i,
            }
            for i, text in enumerate(["Text A", "Text B"], 1)
        ]
        encoder = SimpleNamespace(
            tokenizer=Tokens(),
            encode_documents=lambda texts: np.eye(2, dtype=np.float32),
            encode_queries=lambda q: np.array([[0.0, 1.0]], dtype=np.float32),
        )
        tokenizer = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=text.split()))
        messages, trace = rag.prompt(rag.DenseText(encoder, pages), "Which?", tokenizer)
        self.assertEqual(trace["selected"][0]["pdf_page"], 2)
        self.assertLess(
            messages[1]["content"].index("Text B"), messages[1]["content"].index("Text A")
        )
        self.assertNotIn("search_text", messages[1]["content"])
