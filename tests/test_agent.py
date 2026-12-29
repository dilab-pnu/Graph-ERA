"""Exercise decisions with recorded tool calls, never a replacement dense encoder."""

import json
from jsonschema import Draft202012Validator
from test_graph import Fixture, node, edge
from graph_era.agent import GraphERA, replay
from graph_era.graph import key
from graph_era.journal import read


class Hits:
    digest = "unit-test:given-observations"

    def __call__(self, g, q):
        return {r: {} for r in self.refs}


class Script:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.first = None
        self.calls = []

    def call(self, role, instruction, payload, response_schema, validate):
        self.calls.append((role, payload))
        if role == "plan":
            self.first = next(self.actions)
            if callable(self.first):
                return self.first(payload)
            response = dict(requirements=self.first.pop("requirements"))
        elif self.first:
            response, self.first = self.first, None
        else:
            response = next(self.actions)
        if callable(response):
            response = response(payload)
        if role == "finish" and "decision" in response_schema["properties"]:
            response.setdefault("resolution", "complete" if response["items"] else "abstain")
            response = dict(decision=response)
        Draft202012Validator(response_schema).validate(response)
        return validate(response)


def plan(tool, first=None, **options):
    item = dict(purpose="test", bindings=options.pop("bindings", []), action=dict(tool=tool, **options))
    if first:
        item["requirements"] = [dict(request=n, condition="") for n in first]
    return item


def finish(*refs, first=None):
    return plan(
        "finish",
        first,
        bindings=[
            dict(need="N" + str(i), subject="", refs=group, role="direct", state="supported", gap="")
            for i, group in enumerate(refs, 1)
        ],
    )


def direct(ref, field="label"):
    return dict(items=[dict(ref=ref, field=field)])


class Controller(Fixture):
    def exercise(self, refs, script, g=None, instruction="Requested values only."):
        self.hits = Hits()
        self.hits.refs = refs
        self.log = self.root / "journal"
        self.model = Script(script)
        agent = GraphERA("user request", g or self.g, self.hits, self.model, self.log,
                      output_instruction=instruction)
        out = agent.run()
        self.assertEqual(out, replay(self.log, g or self.g, self.hits))
        return out

    def test_prose_with_observed_member_and_witness(self):
        items = [dict(text="Flow: 1.25.", refs=["n:y"]),
                 dict(text="The record does not establish a trend.", refs=["S2"])]
        out = self.exercise(["n:a"], [
            plan("walk", ["flow", "trend"], ref="n:a", relation="serves", side="in",
                 **{"return":"nodes"}),
            finish(["S2"], []), dict(items=items)
        ], instruction=None)
        self.assertEqual(out["answer"], "Flow: 1.25.\n\nThe record does not establish a trend.")
        self.assertEqual(out["items"], items)
        self.assertIn("e:h", out["sources"])
        self.assertEqual([role for role, _ in self.model.calls].count("finish"), 1)

    def test_general_abstain(self):
        out = self.exercise(["n:a"], [finish(["n:a"], first=["missing"]),
                                       dict(items=[])], instruction=None)
        self.assertEqual(out["status"], "unresolved")

    def test_graph_reasoning(self):
        out = self.exercise(
            ["n:a", "n:b"],
            [
                plan(
                    "walk",
                    ["common count"],
                    ref="n:a",
                    relation="serves",
                    side="in",
                    **{"return": "nodes"}
                ),
                plan(
                    "walk",
                    ref="n:b",
                    relation="serves",
                    side="in",
                    **{"return": "nodes"}
                ),
                plan("join", op="intersection", left="S2", right="S3"),
                plan("count", ref="S4"),
                finish(["D5"]),
                direct("D5", "result.value"),
            ],
        )
        self.assertEqual(out["status"], "answered")
        self.assertEqual(set(out["sources"]), {"n:a", "n:b", "S2", "S3", "S4", "D5"})
        self.assertEqual(out["sources"]["D5"]["result"]["value"], 1)
        self.assertIn("routes", self.model.calls[1][1]["previous"]["records"][0])

    def test_direct_answer_no_walk(self):
        out = self.exercise(
            ["n:x"],
            [
                finish(["n:x"], first=["read"]),
                direct("n:x", "props.flow"),
            ],
        )
        self.assertEqual(out["status"], "answered")
        self.assertEqual([r for r,p in self.model.calls], ["plan","investigate","finish"])
        self.assertEqual(out["answer"], "700")
        with self.assertRaises(ValueError):
            replay(self.log, self.make("new", [node("x")]), self.hits)

    def test_independent_of_selection_and_counter_roles(self):
        out = self.exercise(["n:a","n:b","n:x"], [
            plan("mark", ["read"], role="counter", refs=["n:x"]),
            plan("recall", text="Basin", offset=0),
            finish(["n:a"]), direct("n:a")
        ])
        packet = self.model.calls[-1][1]
        self.assertNotIn("counter", packet)
        self.assertNotIn("coverage", packet)
        self.assertNotIn("selected", packet)
        self.assertEqual(set(packet["evidence"]), {"n:x","n:a","n:b","S1"})
        self.assertEqual(set(out["sources"]), {"n:a"})
        self.assertEqual(out["answer"], "Basin")
        self.assertNotIn("previous_draft", packet)
        self.assertNotIn("issues", packet)

    def test_selected_set_exposes_observed_values(self):
        out = self.exercise(["n:a"], [
            plan("walk", ["label"], ref="n:a", relation="serves", side="in",
                 **{"return":"nodes"}),
            finish(["S2"]), direct("n:y", "props.flow")
        ])
        self.assertEqual(out["answer"],"1.25")
        self.assertIn("e:h",out["sources"])

    def test_computed_item_and_source_order(self):
        items = [dict(ref="n:y",field="props.flow"),dict(ref="n:x",field="props.unit"),
                 dict(computed="hypothesis, not a measurement")]
        out = self.exercise(["n:x","n:y"], [
            finish(["n:y","n:x"],first=["compare"]),dict(items=items)])
        self.assertEqual(out["answer"],"1.25, ml, hypothesis, not a measurement")
        self.assertEqual(out["items"],items)

    def test_no_support(self):
        out = self.exercise(["n:a"], [finish([], first=["request"]), dict(items=[])])
        self.assertEqual(out["status"],"unresolved")
        self.assertEqual(len(self.model.calls),3)

    def test_abstain_with_evidence(self):
        out = self.exercise(["n:a"], [finish(["n:a"], first=["missing"]),dict(items=[])])
        self.assertEqual(out["status"], "unresolved")
        self.assertFalse(out["answer"])

    def test_no_final_after_invalid_selection(self):
        out = self.exercise(["n:x","n:a"], [
            finish(["n:x","n:a"],first=["request"]),direct("n:a","props.flow")])
        self.assertEqual(out["status"],"interrupted")
        self.assertFalse(out["answer"])

    def test_closed_loop(self):
        action = plan("inspect", ref="n:a")
        out = self.exercise(
            ["n:a"], [plan("inspect", ["read"], ref="n:a"), action, action, action, dict(items=[])]
        )
        self.assertEqual(out["status"], "unresolved")
        self.assertIn("stalled", [evt for evt, d in read(self.log)])

    def test_non_domain_schema_and_tamper(self):
        different = self.make(
            "different",
            [node("p", "Class"), node("q", "Topic"), edge("e", "p", "q", "teaches")],
        )
        out = self.exercise(
            ["n:p"],
            [
                plan(
                    "walk",
                    ["objective"],
                    ref="n:p",
                    side="out",
                    relation="teaches",
                    **{"return": "edges"}
                ),
                finish(["e:e"]),
                direct("e:e"),
            ],
            different,
        )
        self.assertEqual(out["status"], "answered")
        with self.log.open("a", encoding="utf8") as f:
            f.write(self.log.read_text(encoding="utf8").splitlines()[0] + "\n")
        with self.assertRaises(ValueError):
            replay(self.log, different, self.hits)

    def test_technical_stop(self):
        def fail(p):
            raise RuntimeError("transport")

        result = self.exercise(["n:a"], [fail])
        self.assertEqual(result["status"], "interrupted")
