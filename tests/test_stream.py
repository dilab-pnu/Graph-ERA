"""End-to-end transport checks with synthetic SSE, not live-model evaluations."""

import io
import json
from unittest import TestCase
from unittest.mock import patch
from graph_era.generation import read_stream, RepeatedOutput
from graph_era.model import LocalModel, choice, schema


def events(body, step, field="content"):
    chunks = (body[i : i + step] for i in range(0, len(body), step))
    for chunk in chunks:
        message = dict(choices=[dict(delta={field: chunk}, finish_reason=None)])
        yield ("data: " + json.dumps(message) + "\n\n").encode()
    yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
    yield b"data: [DONE]\n\n"


class Stream(TestCase):
    def test_controller_and_prose_use_different_wire_contracts(self):
        model = LocalModel("http://127.0.0.1:8000/v1", "Qwen", high=True)
        wire = []

        def open_local(request, timeout):
            wire.append(json.loads(request.data))
            output = '{"id":"E1"}' if len(wire) == 1 else "Measured value. [E1]"
            return io.BytesIO(b"".join(events(output, 4)))

        with patch("urllib.request.OpenerDirector.open", side_effect=open_local):
            self.assertEqual(model.choose("select", "select", {}, ["E1"]), "E1")
            self.assertEqual(
                model.call("write", "write", {}, None, str), "Measured value. [E1]"
            )
        self.assertIn("response_format", wire[0])
        self.assertNotIn("response_format", wire[1])
        for msg in wire:
            self.assertTrue(msg["stream"])
            self.assertNotIn("max_tokens", msg)

    def test_exact_repeat_between_json_objects_and_long_periods(self):
        for length in (248, 256, 257, 360, 700):
            body = json.dumps(
                [dict(text=("a" * (length - 1) + "b"), refs=["E42"])] * 100
            )
            with self.assertRaises(RepeatedOutput):
                read_stream(events(body, 31), {})

    def test_reference_loop(self):
        with self.assertRaises(RepeatedOutput):
            read_stream(events(json.dumps(["E1904"] * 15000), 13), {})

    def test_similar_claim_loop_is_not_tokenization_dependent(self):
        text = "".join(
            f"Inference: The same conclusion follows from the selected evidence ({chr(97+i)}). [E87]\n"
            for i in range(22)
        )
        for step in (1, 19, len(text)):
            with self.assertRaisesRegex(RepeatedOutput, "stagnant_claims"):
                read_stream(events(text, step), {}, prose=True)

    def test_distinct_data_and_citations_survive(self):
        for text in (
            "".join(
                f"The interval includes the observed reading of {i} mV. [E7]\n"
                for i in range(3000)
            ),
            "".join(
                f"Reported independently in a different trial. [E{i}]\n"
                for i in range(3000)
            ),
        ):
            self.assertEqual(read_stream(events(text, 63), {}, prose=True), text)

    def test_stream_retry_does_not_adopt_a_partial_reply(self):
        model = LocalModel("http://127.0.0.1:8000/v1", "Qwen")
        bad = "This is the same item. [E7]\n" * 25
        good = "The real answer. [E8]"
        with patch(
            "urllib.request.OpenerDirector.open",
            side_effect=[
                io.BytesIO(b"".join(events(body, 11))) for body in (bad, good)
            ],
        ):
            self.assertEqual(model.call("write", "answer", {}, None, str), good)
        self.assertEqual([s["finish"] for s in model.trace], ["loop_guard", "stop"])
        self.assertNotIn("output", model.trace[0])

    def test_no_reasoning_recorded(self):
        record = {}
        stream = list(events("private", 3, field="reasoning"))[:-2] + list(
            events("valid", 1)
        )
        self.assertEqual(read_stream(stream, record, prose=True), "valid")
        self.assertEqual(record["reasoning_chars"], 7)
        self.assertNotIn("private", str(record))
