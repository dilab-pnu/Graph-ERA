import test_agent
from test_agent import plan, finish, direct
from test_graph import Fixture, node
from graph_era.synthesis import EvidencePacket
from graph_era.notebook import Notebook
from graph_era.agent import observe


def bind(ref, role="direct", state="partial"):
    return dict(need="N1", subject="", refs=[ref], role=role, state=state, gap="check attribution")


class Memory(Fixture):
    exercise = test_agent.Controller.exercise

    def test_repeated_lookup_assembles_prior_bindings(self):
        step = plan("inspect", ref="n:a")
        out = self.exercise(["n:x", "n:a"], [
            plan("inspect", ["flow"], bindings=[bind("n:x")], ref="n:a"),
            step, step, step, dict(resolution="partial", items=[dict(text="700 ml", refs=["n:x"])])
        ], instruction=None)
        self.assertEqual(out["selected"], {"N1":["n:x"]})
        self.assertEqual(out["resolution"], "partial")
        self.assertEqual(self.model.calls[-1][0], "finish")
        self.assertNotIn("submit", [role for role, _ in self.model.calls])

    def test_counter_and_witness_survive_empty_finish(self):
        out = self.exercise(["n:a"], [
            plan("walk", ["compare"], ref="n:a", side="in", relation="serves", **{"return":"nodes"}),
            plan("inspect", ref="n:y", bindings=[bind("n:x"), bind("n:y","counter","conflicting")]),
            finish(), direct("n:x")
        ])
        packet = self.model.calls[-1][1]
        self.assertNotIn("counter", packet)
        self.assertIn("n:y", packet["evidence"])
        self.assertEqual(out["counter"], ["n:y"])
        self.assertIn("e:h", packet["evidence"])
        self.assertEqual(out["coverage"]["N1"]["state"], "conflicting")

    def test_atomic_change_and_retraction(self):
        w = EvidencePacket(self.ev,"q",{"N1":{}})
        self.ev.show("n:x")
        with self.assertRaises(ValueError):
            w.update([bind("n:x"),bind("n:unseen")])
        self.assertFalse(w.links)
        w.update([bind("n:x")])
        w.update([bind("n:x","remove","open")])
        self.assertFalse(w.links)
        w.update([bind("n:x")])
        self.ev.marks["n:x"]="exclude"
        self.assertFalse(w.packet()["evidence"])

    def test_refresh_and_pin_across_eviction(self):
        from graph_era.evidence import Evidence
        g=self.make("many",[node(str(i), value=i) for i in range(50)])
        ev=Evidence(g,None,page=1)
        book=Notebook(ev)
        for i in range(50):
            observe(ev,dict(tool="lookup",kind="node",id=str(i)))
        self.assertNotIn("n:0", book.view()["facts"])
        observe(ev,dict(tool="inspect",ref="n:1"))
        view=book.view(["n:0"])["facts"]
        self.assertIn("n:0", view)
        self.assertIn("n:1", view)

    def test_same_link_not_new_progress(self):
        b=Notebook(self.ev)
        b.note_links({("N1","n:a")})
        b.outcomes["same"]=2
        b.note_links(set())
        b.note_links({("N1","n:a")})
        self.assertEqual(b.outcomes["same"],2)

    def test_no_relevant_evidence_abstains(self):
        out=self.exercise(["n:x"],[finish(first=["missing"]),dict(items=[])],instruction=None)
        self.assertEqual(out["resolution"],"abstain")
        self.assertFalse(out["selected"])
