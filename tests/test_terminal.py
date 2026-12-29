"""Exercise generic data bindings independently of any graph schema."""
import unittest
from graph_era.terminal import render, fields, terminal, prose


class Terminal(unittest.TestCase):
    def setUp(self):
        self.packet = {"evidence": {
            "n:b": dict(kind="node", label="Li0.5-X", props={"raw":"00.93","array":[1,2]}),
            "S1": dict(kind="set", size=0, complete=True),
            "D2": dict(kind="derived", result={"value":-2, "unit":"m"}),
        }}

    def test_preserve_values(self):
        answer = render(self.packet, [
            dict(ref="n:b",field="label"),dict(ref="S1",field="size"),
            dict(ref="D2",field="result.value"),dict(ref="n:b",field="props.raw")])
        self.assertEqual(answer,"Li0.5-X, 0, -2, 00.93")

    def test_invalid_or_unexposed_values(self):
        for item in (dict(ref="D2",field="size"),dict(ref="D3",field="result.value"),
                     dict(ref="n:b",field="props.array"),dict(computed="  "),
                     dict(ref="S1",field="complete"),dict(ref="S1",field="size",computed="1")):
            with self.subTest(item=item), self.assertRaises(ValueError):
                render(self.packet,[item])

    def test_general_keeps_arrays_and_attribution(self):
        from unittest.mock import Mock
        from jsonschema import Draft202012Validator
        model = Mock()
        model.call.return_value = dict(resolution="abstain", items=[])
        terminal(model, self.packet)
        role, instruction, payload, spec, validate = model.call.call_args.args
        self.assertEqual(role, "finish")
        self.assertEqual(payload["evidence"]["n:b"]["props"]["array"], [1, 2])
        text = "Li0.5-X has readings 1 and 2. The signed change is -2 m."
        items = [dict(text=text, refs=["n:b", "D2"])]
        reply = dict(decision=dict(items=items, resolution="complete"))
        Draft202012Validator(spec).validate(reply)
        self.assertEqual(prose(payload, validate(reply)["items"]), text)
        for bad in [dict(text="  ", refs=["D2"]), dict(text="Claim", refs=[]),
                    dict(text="Claim", refs=["n:b","n:hidden"]), dict(computed="claim")]:
            with self.subTest(item=bad), self.assertRaises(ValueError):
                validate(dict(decision=dict(items=[bad])))

    def test_instruction_at_boundary_only(self):
        from unittest.mock import Mock
        model = Mock()
        terminal(model,self.packet,"Requested values only.")
        role, instruction, payload, spec, validate = model.call.call_args.args
        self.assertEqual(role, "finish")
        self.assertTrue(instruction.endswith("Requested values only."))
        self.assertEqual(payload,self.packet)
        self.assertEqual(validate(dict(items=[])), [])
        self.assertNotIn("props.array", fields(payload["evidence"]["n:b"]))
