from test_graph import Fixture
from test_memory import bind
from graph_era.synthesis import EvidencePacket, independent
from graph_era.terminal import terminal, calculate
from graph_era.graph import dump
from jsonschema import Draft202012Validator


class Independent(Fixture):
    def test_reader_uses_client_wire_schema(self):
        import io
        import json
        from unittest.mock import patch
        from test_stream import events
        from graph_era.model import LocalModel
        client = LocalModel("http://127.0.0.1:8000/v1", "test")
        answer = dict(resolution="complete", items=[dict(text="700 ml", refs=["n:x"])])
        calc = dict(calculate=[dict(left="1", right="700", op="*", refs=["n:x"])])
        for replies in [[dict(decision=answer)], [dict(decision=calc), answer]]:
            streams = [io.BytesIO(b"".join(events(json.dumps(row), 13))) for row in replies]
            with patch("urllib.request.OpenerDirector.open", side_effect=streams):
                self.assertEqual(terminal(client, self.writer.packet()), answer)

    def setUp(self):
        super().setUp()
        self.ev.show("n:x")
        self.ev.show("n:y")
        self.writer = EvidencePacket(self.ev, "Compare flows", {"N1": {"request": "compare"}})

    def test_roles_change_but_verdict_stays_private(self):
        self.writer.update([bind("n:x", "direct", "supported")])
        self.ev.marks["n:y"] = "counter"
        first = independent(self.writer.packet())
        self.writer.update([bind("n:x", "counter", "conflicting"), bind("n:y")])
        self.ev.marks["n:y"] = "keep"
        second = independent(self.writer.packet())
        self.assertEqual(first["evidence"],second["evidence"])
        self.assertEqual(second["bindings"][0]["role"],"counter")
        self.assertNotIn("conflicting",dump(second))
        self.assertNotIn("check attribution",dump(second))
        self.assertEqual(set(first), {"question", "requirements", "scope", "evidence","bindings","missing"})
        self.assertEqual(set(first["evidence"]), {"n:x", "n:y"})

    def test_remove_judgment_not_arithmetic(self):
        ratio = self.ev.save(dict(tool="math", op="ratio"), ["n:x", "n:y"],
                             result={"value": "1.78"})["ref"]
        margin = self.ev.save(dict(tool="margin"), [ratio], result={"value": "0.78"})["ref"]
        self.ev.save(dict(tool="math", op="convert"), [margin], result={"value": "78"})
        self.assertEqual(set(self.writer.packet()["evidence"]), {"n:x", "n:y", ratio})

    def test_one_optional_calculation_no_draft(self):
        data = independent(self.writer.packet())
        operation = dict(left="1250", right="700", op="-", refs=["n:y","n:x"])
        responses = iter([{"calculate":[operation]},
                          dict(resolution="complete", items=[dict(text="550 ml", refs=operation["refs"])])])
        class Model:
            def call(self, role, system, payload, spec, validate):
                self.last = payload
                reply = dict(decision=next(responses)) if "decision" in spec["properties"] else next(responses)
                Draft202012Validator(spec).validate(reply)
                return validate(reply)
        model = Model()
        self.assertEqual(terminal(model, data)["resolution"], "complete")
        self.assertEqual(model.last["arithmetic"][0]["value"], "550")
        self.assertEqual(set(model.last)-set(data), {"arithmetic"})
        for changes in [dict(refs=["n:missing"]), dict(right="0", op="/"), dict(left="NaN")]:
            with self.assertRaises(ValueError):
                calculate(data, [dict(operation, **changes)])
