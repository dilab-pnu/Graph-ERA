from test_graph import Fixture
from graph_era.agent import observe
from graph_era.notebook import Notebook
from graph_era.synthesis import EvidencePacket, independent
from graph_era.graph import dump


class StateTests(Fixture):
    def setUp(self):
        super().setUp()
        self.book = Notebook(self.ev)
        self.writer = EvidencePacket(self.ev, "compare", {"N1":{}, "N2":{}})

    def step(self, tool, **args):
        a = dict(tool=tool, **args)
        z = self.book.observe(a,observe)
        self.writer.note(z)
        self.book.update(a,z)
        return z

    def test_missing_survives_unrelated_progress(self):
        self.ev.show("n:z")
        first = self.step("quantity",ref="n:z",field="flow")
        self.assertEqual(first["status"],"missing")
        self.assertEqual(first["available_fields"],[])
        self.step("find",kind="node",type="site",label="")
        self.book.note_links({("N2","","n:a")})
        second = self.step("quantity",ref="n:z",field="flow")
        self.assertTrue(second["cached"])
        self.assertEqual(independent(self.writer.packet())["missing"],[dict(ref="n:z",field="flow")])

    def test_empty_not_missing_or_error(self):
        z = self.step("find",kind="node",type="site",label="unseen")
        self.assertEqual(z["status"],"empty")
        self.assertEqual(self.step("next_page",set=z["ref"])["status"],"invalid")
        self.ev.show("n:x")
        self.assertEqual(self.step("convert",ref="n:x",field="flow",unit="other")["status"],
                         "incompatible")

    def test_transient_error_not_memoized(self):
        from unittest.mock import patch
        with patch.object(self.ev,"execute",side_effect=OSError("connection lost")):
            self.assertEqual(self.step("schema",type="",offset=0)["status"],"error")
        self.assertEqual(self.step("schema",type="",offset=0)["status"],"observed")
        self.assertFalse(self.book.history[-1].get("cached",False))

    def test_cached_set_does_not_rewind_or_skip_pages(self):
        a = dict(kind="node",type="source",label="")
        s = self.step("find",**a)["ref"]
        self.assertEqual(self.step("next_page",set=s)["offset"],1)
        self.assertTrue(self.step("find",**a)["cached"])
        self.assertEqual(self.step("next_page",set=s)["offset"],2)
        self.assertEqual(self.step("next_page",set=s)["status"],"invalid")

    def test_aggregate_missing_on_unseen_page(self):
        s = self.step("find",kind="node",type="source",label="")["ref"]
        for _ in range(2):
            self.assertEqual(self.step("extreme",ref=s,field="flow",op="max")["status"],"missing")
        self.assertEqual(self.ev.scope_info(s)["viewed"],1)
        self.assertEqual(self.writer.packet()["missing"],[dict(ref="n:z",field="flow")])

    def test_subject_specific_roles_and_reader_boundary(self):
        for ref in ("n:a","n:b","n:x"):
            self.ev.show(ref)
        def binding(subject,role):
            return dict(need="N1",subject=subject,role=role,refs=["n:x"],
                        state="supported",gap="recommend candidate B")
        self.writer.update([binding("n:a","direct"),binding("n:b","indirect")])
        packet = independent(self.writer.packet())
        self.assertEqual([(b["subject"], b["role"]) for b in packet["bindings"]],
                         [("n:a","direct"),("n:b","indirect")])
        self.assertNotIn("recommend candidate",dump(packet))
        self.writer.update([binding("n:a","remove")])
        self.assertNotEqual(self.writer.coverage()["N1"]["state"],"supported")
        self.ev.marks["n:b"]="exclude"
        self.assertEqual(independent(self.writer.packet())["bindings"],[])
