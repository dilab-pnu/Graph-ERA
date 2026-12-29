from pathlib import Path
from graph_era.evidence import Evidence
from graph_era.path import shortest
from graph_era.values import arithmetic, quantity
from graph_era.importers import records
from test_graph import Fixture, node, edge, sample, META


class Transfer(Fixture):
    def test_cost_is_not_hops(self):
        rows = [
            node("s"),
            node("m"),
            node("t"),
            edge("a", "s", "m", cost=1),
            edge("b", "m", "t", cost=2),
            edge("c", "s", "t", cost=6),
        ]
        declaration = {"fields": {"serves": {"cost": {"kind": "number", "unit": "u"}}}}
        g = self.make("weighted", rows, dictionary=declaration)
        args = ["n:s", "n:t", [dict(side="out", relation="serves")]]
        self.assertEqual(shortest(g, *args)["steps"], 1)
        route = shortest(g, *args, "cost", "u")
        self.assertEqual((route["steps"], route["value"]), (2, "3"))
        rows[3]["props"]["cost"] = -1
        invalid = self.make("negative", rows, dictionary=declaration)
        with self.assertRaises(ValueError):
            shortest(invalid, *args, "cost", "u")

    def test_rename_reorder_reverse(self):
        rows = sample()
        ns = [
            node("K" + o["id"], "unknown")
            for o in reversed(rows)
            if o["kind"] == "node"
        ]
        es = [
            edge("L" + o["id"], "K" + o["to"], "K" + o["from"], "r7")
            for o in reversed(rows)
            if o.get("relation") == "serves"
        ]
        other = self.make("inverse", ns + es)

        def common(g, prefix, rel, side):
            a, b = [
                {n for n, e in g.steps(prefix + name, rel, side)} for name in ("a", "b")
            ]
            return len(a & b)

        self.assertEqual(
            common(other, "n:K", "r7", "out"), common(self.g, "n:", "serves", "in")
        )
        self.assertEqual(common(other, "n:K", "r7", "in"), 0)
        self.assertEqual(common(other, "n:K", "r7", "out"), 1)

    def test_path_reports_repetitions_and_distinct_steps(self):
        self.ev.show("n:a")
        self.ev.show("n:b")
        r = self.run_tool(
            "shortest",
            start="n:a",
            goal="n:b",
            pattern=[
                dict(relation="serves", side="in"),
                dict(relation="serves", side="out"),
            ],
        )
        self.assertEqual(r["result"]["steps"], 2)
        self.assertEqual(r["result"]["value"], 1)
        self.run_tool("mark", refs=["e:i"], role="exclude")
        self.assertFalse(self.ev.active(r["ref"]))

    def test_margin_and_units(self):
        self.ev.question = "Is it over 0.5 l?"
        self.ev.show("n:x")
        margin = dict(ref="n:x", field="flow", unit="l")
        result = self.run_tool("margin", criterion="0.5", **margin)["result"]
        self.assertEqual(float(result["value"]), 200)
        self.assertEqual(result["criterion"]["source"], "request")
        with self.assertRaises(ValueError):
            self.run_tool("margin", criterion="5", **margin)
        with self.assertRaises(ValueError):
            self.run_tool("complement", ref="n:x", field="flow")

    def test_matching_and_shared_source(self):
        rows = [
            node("u", "source", flow=3, unit="l", at="U"),
            node("v", "source", flow=4, unit="l", at="V"),
        ]
        for f in rows:
            f["sources"] = ["S"]
        graph = self.make("contexts", rows, dictionary=META)
        self.assertEqual(graph.by_source("S"), ["n:u", "n:v"])
        self.assertFalse(graph.menu("n:u"))
        a, b = [quantity(graph, graph["n:" + r], "flow") for r in ("u", "v")]
        with self.assertRaises(ValueError):
            arithmetic(graph, "difference", a, b, basis="matched")
        self.assertEqual(arithmetic(graph, "difference", a, b)["value"], "1")

    def test_shared_source_with_padding(self):
        folder = self.root / "csv"
        (folder / "provenance").mkdir(parents=True)
        (folder / "nodes.csv").write_text(
            "node_id,node_type,display_label,properties_json\na,X,A,{}\nb,Y,B,{}\n"
        )
        (folder / "relationships.csv").write_text(
            "relationship_id,source_id,relation,target_id,properties_json\nr,a,contains,b,{}\n"
        )
        (folder / "provenance/node_origins.csv").write_text(
            "node_id,paper_ids\na,source 1; source 2 ; ;source 2;\nb,source 2\n"
        )
        g = self.make("shared", records(folder))
        self.assertEqual(g["n:a"]["sources"], ["source 1", "source 2"])
        self.assertEqual(g["e:r"]["sources"], ["source 2"])
        self.assertEqual(set(g.by_source("source 2")), {"n:a", "n:b", "e:r"})

    def test_released_graph(self):
        folder = Path(__file__).resolve().parents[1] / "graph"
        from graph_era.profiles.m3d import dictionary
        g = self.make("release", records(folder), dictionary=dictionary())
        self.assertEqual(g.version, "42d9551ed6c9a6cea1ba6e628f84389e561554bc40d05cebdee979cf9d5d294b")
        self.assertFalse(g.db.execute("SELECT 1 FROM origins WHERE origin != trim(origin)").fetchone())
        self.assertFalse(g.db.execute(
            "SELECT ref FROM facts WHERE kind='edge' EXCEPT SELECT ref FROM origins LIMIT 1"
        ).fetchone())
        self.assertEqual((len(g.find()), len(g.find("edge"))), (14956, 24556))
        example = next(
            r for r in g.lexical("inverter", 100) if r.startswith("n:") and g.menu(r)
        )
        for menu in g.menu(example):
            rel, side = menu["relation"], menu["side"]
            pairs = list(g.steps(example, rel, side))
            self.assertEqual(len(pairs), menu["edges"])
            rev = "in" if side == "out" else "out"
            for dst, e in pairs:
                self.assertIn((example, e), g.steps(dst, rel, rev))

    def test_inconsistent_typed_metadata(self):
        graph = self.make(
            "bounds",
            [node("x", "sample", reading=5, q="<")],
            dictionary={
                "fields": {
                    "sample": {"reading": {"kind": "number", "qualifier_field": "q"}}
                }
            },
        )
        with self.assertRaises(ValueError):
            quantity(graph, graph["n:x"], "reading")

    def test_ties_and_selection(self):
        g = self.make(
            "ties",
            [node(i, "source", flow=5, unit="ml", at="X") for i in ["b", "a"]],
            dictionary=META,
        )
        ev = Evidence(g, None, page=1)
        p = ev.execute(dict(tool="find", kind="node", type="source", label=""))
        s = ev.execute(dict(tool="extreme", ref=p["ref"], op="max", field="flow"))
        self.assertEqual(s["size"], 2)
        self.assertEqual(s["records"][0]["ref"], "n:a")
