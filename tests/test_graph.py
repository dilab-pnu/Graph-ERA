"""Offline graph fixtures. No trained model, embedding substitution, or scored QA."""

from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from graph_era.evidence import Evidence
from graph_era.graph import Graph, build, file_hash
from graph_era.importers import records
from graph_era.path import shortest
from graph_era.values import quantity
from graph_era import nemotron_embedding as nem
from graph_era.search import PIN
from graph_era.runtime import command


def node(i, tag="site", label=None, **props):
    return dict(kind="node", id=i, label=label or i, type=tag, props=props)


def edge(i, a, b, rel="serves", directed=True, **props):
    return {
        "kind": "edge",
        "id": i,
        "from": a,
        "to": b,
        "relation": rel,
        "directed": directed,
        "props": props,
    }


def sample():
    return [
        node("a", label="Basin"),
        node("b", label="Basin"),
        node("x", "source", flow=700, unit="ml", at="T"),
        node("y", "source", flow="1.25", unit="l", at="T"),
        node("z", "source"),
        edge("f", "x", "a", valid="yes"),
        edge("g", "x", "a", valid="no"),
        edge("h", "y", "a"),
        edge("i", "x", "b"),
        edge("j", "x", "y", "paired", False),
        edge("l", "b", "b", "loop", False),
    ]


META = dict(
    fields={
        "source": {"flow": dict(kind="number", unit_field="unit", conditions=["at"])}
    },
    units={
        "l": dict(dimension="volume", scale=1),
        "ml": dict(dimension="volume", scale="0.001"),
    },
)


class Fixture(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.g = self.make("test", sample(), dictionary=META)
        self.ev = Evidence(self.g, None, page=1)

    def make(self, name, rows, **kw):
        p = self.root / name
        build(p, rows, **kw)
        g = Graph(p)
        self.addCleanup(g.close)
        return g

    def run_tool(self, tool, **args):
        return self.ev.execute(dict(tool=tool, **args))


class Operations(Fixture):
    def test_paging_identity_and_degree(self):
        view = self.run_tool("find", kind="node", type="site", label="BASIN")
        self.assertEqual((view["size"], len(view["records"])), (2, 1))
        self.assertEqual(self.run_tool("count", ref=view["ref"])["result"]["value"], 2)
        self.assertEqual(
            self.run_tool("next_page", set=view["ref"])["records"][0]["ref"],
            "n:b",
        )
        self.assertEqual(self.g.menu("n:a")[0]["edges"], 3)
        dest = self.run_tool(
            "walk", ref="n:a", relation="serves", side="in", **{"return": "nodes"}
        )
        links = self.run_tool(
            "walk", ref="n:a", relation="serves", side="in", **{"return": "edges"}
        )
        self.assertEqual((dest["size"], links["size"]), (2, 3))
        self.assertEqual(
            self.run_tool("group", ref=links["ref"], by="src", field="")["result"][
                "top"
            ],
            ["n:x"],
        )
        b = self.run_tool(
            "walk", ref="n:b", relation="serves", side="in", **{"return": "nodes"}
        )
        j = self.run_tool("join", left=dest["ref"], right=b["ref"], op="intersection")
        self.assertEqual(j["records"][0]["ref"], "n:x")
        count = self.run_tool("count", ref=j["ref"])
        self.assertEqual(count["result"]["value"], 1)
        self.run_tool("mark", refs=["e:f"], role="exclude")
        self.assertFalse(self.ev.active(count["ref"]))
        self.run_tool("mark", refs=["e:f"], role="restore")
        self.assertTrue(self.ev.active(count["ref"]))

    def test_filters_unknown_not_negative(self):
        for kind, tag, name in (
            ("node", "source", "flow"),
            ("edge", "serves", "valid"),
        ):
            view = self.run_tool("find", kind=kind, type=tag, label="")
            filtered = self.run_tool(
                "filter",
                ref=view["ref"],
                target="attribute",
                field=name,
                operator="gt" if kind == "node" else "eq",
                value="1" if kind == "node" else "yes",
                unit="l" if kind == "node" else "",
            )
            self.assertEqual(filtered["size"], 1)
            self.assertFalse(filtered["complete"])
            with self.assertRaises(ValueError):
                self.run_tool("count", ref=filtered["ref"])

    def test_sets_and_arithmetic(self):
        for h in ("n:x", "n:y"):
            self.ev.show(h)
        x = self.run_tool("quantity", ref="n:x", field="flow")
        a = dict(
            baseline=x["ref"],
            target="n:y",
            baseline_field="",
            target_field="flow",
            basis="matched",
        )
        self.assertEqual(
            float(self.run_tool("math", op="difference", **a)["result"]["value"]), 550
        )
        self.assertEqual(
            float(
                self.run_tool("convert", ref="n:x", field="flow", unit="l")["result"][
                    "value"
                ]
            ),
            0.7,
        )
        with self.assertRaises(ValueError):
            self.run_tool("convert", ref="n:x", field="flow", unit="s")
        with self.assertRaises(ValueError):
            self.run_tool("quantity", ref="n:y", field="at")
        s = self.ev.save({"tool": "fixture"}, [], refs=["n:x", "n:y"])
        self.assertEqual(
            self.run_tool("extreme", ref=s["ref"], op="max", field="flow")["records"][
                0
            ]["id"],
            "y",
        )
        with self.assertRaises(ValueError):
            self.run_tool("inspect", ref="n:a")

    def test_incomplete_search_not_total(self):
        s = self.ev.save({"tool": "fixture"}, [], refs=["n:x"], complete=False)
        with self.assertRaises(ValueError):
            self.run_tool("count", ref=s["ref"])
        self.assertNotIn("routes", self.ev.facts["n:x"])

    def test_directions_distance_and_deletion(self):
        pattern = [
            dict(relation="serves", side="in"),
            dict(relation="serves", side="out"),
        ]
        a = shortest(self.g, "n:a", "n:b", pattern)
        self.assertEqual((a["steps"], a["value"]), (2, 1))
        self.assertEqual(a["path"], ["n:a", "e:f", "n:x", "e:i", "n:b"])
        self.assertFalse(shortest(self.g, "n:a", "n:b", pattern[:1])["reachable"])
        other = self.make("deleted", [r for r in sample() if r["id"] != "i"])
        self.assertFalse(shortest(other, "n:a", "n:b", pattern)["reachable"])
        self.assertEqual(len(list(self.g.steps("n:b", "loop", "both"))), 1)
        for a, b in [("x", "y"), ("y", "x")]:
            self.assertEqual(
                list(self.g.steps("n:" + a, "paired", "both")), [("n:" + b, "e:j")]
            )

    def test_visibility(self):
        g = self.make("filtered", sample(), permit=lambda row: row["id"] != "x")
        self.assertEqual(g.find("node", "source"), ["n:y", "n:z"])
        self.assertEqual(g.menu("n:a")[0]["edges"], 1)
        self.assertNotIn("e:f", g.find("edge"))
        self.assertFalse(g.lexical("700", 10))
        self.assertNotEqual(g.version, self.g.version)

    def test_unconnected_and_dynamic_types(self):
        g = self.make(
            "other",
            [
                dict(kind="node", id="u", types=["P", "Q"]),
                node("p", "R"),
                edge("e", "u", "p", "?!"),
            ],
        )
        self.assertEqual(g.find("node", "Q"), g.find("node", "P"))
        self.assertEqual(g.menu("n:p")[0]["relation"], "?!")
        self.assertEqual(g.menu("n:u")[0]["side"], "out")
        with self.assertRaises(ValueError):
            self.make("dangling", [node("t"), edge("e", "t", "u")])

    def test_typed_adjacency(self):
        import sqlite3

        source = self.root / "adj.sqlite"
        with closing(sqlite3.connect(source)) as db:
            db.executescript(
                """
              CREATE TABLE nodes(i,kind,original,label,attrs);
              CREATE TABLE edges(i,adj);
              INSERT INTO nodes VALUES(1,'A','0','x','{}'),(2,'B','0','x','{}');
              INSERT INTO edges VALUES(1,'{"b":[2]}'),(2,'{"a":[1]}');
            """
            )
        g = self.make(
            "mapped", records(source, {"A": {"b": {"relation": "p"}}, "B": {"a": None}})
        )
        self.assertEqual(len(g.find("edge")), 1)
        self.assertNotEqual(g["n:1"]["sources"], g["n:2"]["sources"])
        self.assertEqual(g.menu("n:2")[0]["side"], "in")

    def test_profile(self):
        self.assertEqual(file_hash(nem.__file__), PIN)
        profile = command("weights", 41000)
        self.assertNotIn("--enforce-eager", profile)
        self.assertEqual(
            json.loads(profile[profile.index("--compilation-config") + 1])[
                "cudagraph_capture_sizes"
            ],
            list(range(1, 7)),
        )
