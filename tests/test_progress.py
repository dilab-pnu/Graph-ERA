"""Controller and graph invariants. No LLM or encoder substitutes in production."""

from jsonschema import Draft202012Validator, ValidationError
from test_agent import Hits, Script, finish, plan, direct
from test_graph import Fixture
from graph_era.agent import GraphERA, replay
from graph_era.dialogue import decision
from graph_era.journal import read
from graph_era.synthesis import EvidencePacket
from graph_era.notebook import Notebook
from graph_era.values import quantity, margin
from graph_era.profiles.m3d import dictionary
from types import SimpleNamespace


class Progress(Fixture):
    def test_distinct_empty_lookups_are_not_a_cycle(self):
        book = Notebook(self.ev)
        def attempt(label):
            a = dict(tool="find", label=label, kind="node", type="")
            from graph_era.agent import observe
            return book.update(a, book.observe(a, observe))
        self.assertEqual([attempt(x) for x in ("one", "two", "three")], ["continue"] * 3)
        self.assertEqual(attempt("one"), "reassess")
        self.assertEqual(attempt("two"), "reassess")
        self.assertEqual(attempt("one"), "reassess")
        self.assertEqual(attempt("one"), "synthesize")
        self.assertEqual(attempt("Basin"), "continue")
        self.assertEqual(attempt("one"), "reassess")

    def run_agent(self, script):
        hits = Hits()
        hits.refs = ["n:x"]
        log = self.root / "run.jsonl"
        model = Script(script)
        agent = GraphERA("What is the flow?", self.g, hits, model, log, page=1,
                      output_instruction="Requested values only.")
        answer = agent.run()
        self.assertEqual(answer, replay(log, self.g, hits))
        self.assertEqual(model.calls[0], ("plan", dict(question=agent.q)))
        return answer, model.calls, list(read(log))

    def test_cycle_can_submit_evidence(self):
        def inspect(first=None):
            return plan("inspect", first, ref="n:x")
        answer, calls, log = self.run_agent([
            inspect(["read"]), inspect(), inspect(), inspect(),
            direct("n:x","props.flow")
        ])
        self.assertEqual([c[0] for c in calls][-2:], ["reassess", "finish"])
        self.assertEqual(answer["answer"], "700")
        self.assertIn("n:x", answer["sources"])
        self.assertEqual(answer["status"], "answered")
        self.assertEqual(sum(e == "stalled" for e, _ in log), 3)

    def test_reassess_can_open_a_new_branch(self):
        action = plan("inspect", ref="n:x")
        answer, calls, _ = self.run_agent([
            plan("inspect", ["read"], ref="n:x"), action,
            plan("walk", ref="n:x", relation="paired", side="both", **{"return":"nodes"}),
            finish(["n:y"]), direct("n:y","props.flow")
        ])
        self.assertEqual(calls[3][0], "reassess")
        self.assertEqual(calls[4][0], "investigate")
        self.assertEqual(calls[4][1]["facts"]["n:x"]["properties"]["flow"], 700)
        self.assertEqual(answer["answer"], "1.25")

    def test_schema_disallows_fake_relations_and_directions(self):
        validator = Draft202012Validator(decision(self.g))
        for rel, side in [("unknown","out"),("paired","out"),("serves","both")]:
            with self.assertRaises(ValidationError):
                validator.validate(plan("walk", ref="n:a", relation=rel, side=side,
                                        **{"return":"nodes"}))

    def test_degree_distinct_and_parallel(self):
        self.ev.show("n:a")
        for mode, expected in (("edges", 3), ("nodes", 2)):
            out = self.run_tool("degree", ref="n:a", relation="serves", side="in", count=mode)
            self.assertEqual(out["result"]["value"], expected)
            self.assertEqual(out["inputs"], ["n:a"])
        with self.assertRaises(ValueError):
            self.run_tool("degree", ref="n:a", relation="serves", side="out", count="edges")

    def test_inspected_set_not_confused_with_preview(self):
        self.ev.show("n:a")
        self.assertEqual(self.run_tool("lookup", kind="node", id="n:a")["ref"], "n:a")
        result = self.run_tool("walk", ref="n:a", relation="serves", side="in",
                               **{"return":"nodes"})
        ref = result["ref"]
        writer = EvidencePacket(self.ev, "test", {"N1": {}})
        writer.update(finish([ref])["bindings"])
        packet = writer.packet()["evidence"]
        self.assertEqual(len(packet[ref]["observed_members"]), 1)
        self.assertEqual(packet[ref]["size"], 2)
        self.run_tool("next_page", set=ref)
        packet = writer.packet()["evidence"]
        self.assertEqual(set(packet[ref]["observed_members"]), {"n:x", "n:y"})
        self.assertIn("n:y", packet)
        self.assertIn("e:h", packet)

    def test_data_declarations_not_implicit_scalar_casts(self):
        g = SimpleNamespace(dictionary=dictionary())
        def read_value(v):
            return quantity(g, dict(ref="n:test", types=["Process_Event"],
                                    props={"temperature": v}), "temperature")
        temp = read_value(["1,200 \u00b0C"])
        self.assertEqual(temp["value"], "1200")
        self.assertEqual(margin(g, "At most 1,200 degrees Celsius?", temp,
                                "1,200", "degrees Celsius")["value"], "0")
        for v in [["1,20 \u00b0C"], ["20 \u00b0C", "30 \u00b0C"], ["~20 \u00b0C"],
                  ["20-30 \u00b0C"], ["10 \u00b1 2 \u00b0C"]]:
            with self.assertRaises(ValueError):
                read_value(v)
