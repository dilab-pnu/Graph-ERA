from jsonschema import Draft202012Validator
from test_graph import Fixture
from test_agent import Hits, Script, plan, direct, finish
from graph_era.agent import GraphERA, observe, replay
from graph_era.notebook import Notebook
from graph_era.dialogue import decision
from graph_era.synthesis import independent, EvidencePacket

class Scope(Fixture):
    def test_recovery_after_blocked_request_with_replay(self):
        hits = Hits()
        hits.refs = ["n:x","n:y","n:z"]
        log = self.root/"recovery.jsonl"
        repeat = plan("inspect",ref="n:x")
        model = Script([
            plan("inspect",["flow"],ref="n:x"), repeat, repeat,
            plan("next_page",set="S1"), plan("next_page",set="S1"),
            finish(["n:y"]), direct("n:y","props.flow")
        ])
        result = GraphERA("flow",self.g,hits,model,log,page=1,
                       output_instruction="Requested values only.").run()
        self.assertEqual(replay(log,self.g,hits),result)
        self.assertEqual(result["answer"],"1.25")
        ctx = model.calls[4][1]
        self.assertTrue(ctx["previous"]["skipped"])
        self.assertEqual(ctx["sets"]["S1"]["remaining"],2)
        self.assertFalse(ctx["sets"]["S1"]["complete"])
        self.assertEqual(model.calls[5][1]["blocked"],[])
        self.assertEqual(model.calls[6][1]["sets"]["S1"]["remaining"],0)

    def test_cursor_and_links(self):
        ev = self.ev
        a = dict(tool="find",kind="node",type="site",label="ASi",match="contains")
        page = ev.execute(a)
        s = page["ref"]
        self.assertEqual(page["size"],2)
        self.assertEqual(ev.execute(dict(a,match="exact"))["size"],0)
        self.assertEqual(ev.execute(dict(a,label="%"))["size"],0)
        self.assertEqual(ev.scope_info(s)["remaining"],1)
        self.assertIn("error",observe(ev,dict(tool="inspect",ref=s)))
        self.assertIn("error",observe(ev,dict(tool="next_page",set="n:a")))
        w = EvidencePacket(ev,"q",{"N1":{}})
        w.update([dict(need="N1",role="context",refs=[page["records"][0]["ref"]],
                       gap="more",state="partial")])
        self.assertIn(s,w.coverage()["N1"]["sets"])
        packet = independent(w.packet())
        self.assertNotIn("coverage",packet)
        self.assertEqual(packet["evidence"][s]["page_scope"]["viewed"],1)
        ev.execute(a)
        self.assertEqual(ev.scope_info(s)["remaining"],1)
        ev.execute(dict(tool="next_page",set=s))
        self.assertIn("error",observe(ev,dict(tool="next_page",set=s)))
        self.assertEqual(ev.scope_info(s)["remaining"],0)

    def test_legacy_offset_not_in_grammar(self):
        v = Draft202012Validator(decision(self.g))
        self.assertFalse(v.is_valid(plan("inspect",ref="n:a",offset=8)))
        self.assertTrue(v.is_valid(plan("next_page",set="S1")))

    def test_unknown_filter_is_not_an_exclusion(self):
        all_sources = self.run_tool("find",kind="node",type="source",label="")
        filtered = self.run_tool("filter",ref=all_sources["ref"],field="at",
                                 target="attribute",operator="eq",value="T",unit="")
        info = self.ev.scope_info(filtered["ref"])
        self.assertEqual(info["missing"],1)
        self.assertFalse(info["complete"])
        self.assertEqual(Notebook(self.ev).view()["sets"][filtered["ref"]],info)
