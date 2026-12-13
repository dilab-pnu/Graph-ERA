import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "extraction"), str(ROOT / "graphrag")]

import extract
from ask import controller_arguments, select_question
from budget_client import limited_client_class
from m3d_agentic_graph import PropertyGraphStore, UnifiedGraphEnvironment
from m3d_extractor.agents.interlayer_dielectric_validation_agent import InterlayerDielectricValidationAgent
from m3d_extractor.agents.transistor_agent import _is_aggregate_transistor_label


class ReleaseTests(unittest.TestCase):
    def test_frozen_inputs(self):
        manifest = json.loads((ROOT / "tests/source-hashes.json").read_text(encoding="utf-8"))
        for name, expected in manifest.items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected)

    def test_question_selection(self):
        lines = (ROOT / "questions/benchmark.jsonl").read_text(encoding="utf-8-sig").splitlines()
        self.assertEqual(len(lines), 40)
        self.assertEqual(len({json.loads(line)["question_id"] for line in lines}), 40)
        self.assertIn("question", select_question("L1-10", None))
        self.assertIn("shared-gate CMOS inverter", select_question("L3-10", None)["question"])
        self.assertEqual(select_question(None, "Which layer?")["question"], "Which layer?")
        with self.assertRaises(ValueError):
            select_question("absent", None)
        with self.assertRaises(ValueError):
            select_question(None, " ")

    def test_controller_limits(self):
        settings = json.loads((ROOT / "graphrag/settings.json").read_text(encoding="utf-8"))
        args = SimpleNamespace(model=Path("weights/generation"), embedding_model=Path("weights/embedding"),
                               served_model="local", url="http://127.0.0.1:8000/v1", output=Path("outputs/test"),
                               cache=Path(".cache"), trust_remote_code=False)
        flags = controller_arguments(args, {"question_id": "test"}, settings)

        def value(flag):
            return flags[flags.index(flag) + 1]

        self.assertEqual(value("--max-controller-steps"), "40")
        self.assertEqual(value("--candidate-display-limit"), "30")
        self.assertEqual(value("--max-seed-nodes"), "20")
        self.assertEqual(value("--seed-fusion"), "normalized_combsum")
        self.assertEqual(value("--seed-retrieval-backend"), "dense_embedding")
        self.assertEqual(Path(value("--kg-release")), ROOT / "graph")
        self.assertEqual(settings["total_llm_tokens_per_method_question"], 12000000)
        self.assertIn("--log-llm-calls", flags)

    def test_graph_search_and_traversal(self):
        graph = PropertyGraphStore(ROOT / "graph", seed_fusion="normalized_combsum", seed_retrieval_backend="bm25")
        self.assertEqual((len(graph.nodes), len(graph.relationships), len(graph.paper_meta)), (14956, 24556, 393))
        env = UnifiedGraphEnvironment(graph, "ring oscillator")
        page = env.search(["ring oscillator"])
        self.assertEqual(len(page["new_candidates"]), 30)
        env.select_nodes([page["new_candidates"][0]["node"]])
        options = env.relation_options()
        self.assertTrue(options)
        env.expand([options[0]["option"]])
        self.assertTrue(env.pending_paths)

    def test_extraction_command(self):
        with tempfile.TemporaryDirectory() as temp:
            inputs = Path(temp)
            (inputs / "paper_001.pdf").touch()
            args = ["extract.py", "--pdf-dir", temp, "--output", str(inputs / "out"), "--served-model", "local"]
            with patch.object(sys, "argv", args), patch.object(extract.subprocess, "run") as run:
                run.return_value.returncode = 0
                self.assertEqual(extract.main(), 0)
            command = run.call_args.args[0]
            self.assertEqual(Path(command[1]), ROOT / "extraction/run_extraction.py")
            self.assertTrue(Path(command[1]).is_file())
            self.assertEqual(command[command.index("--max-new-tokens") + 1], "16384")
            self.assertEqual(run.call_args.kwargs["env"]["M3D_VLLM_JSON_OBJECT"], "1")

    def test_extractor_device_labels(self):
        self.assertFalse(_is_aggregate_transistor_label("top nFET"))
        self.assertTrue(_is_aggregate_transistor_label("CMOS inverter"))

    def test_ild_decision_routes_candidate_records(self):
        films = [{"ild_label": "gate oxide", "material": "HfO2", "thickness": "50 nm"},
                 {"ild_label": "separator", "material": "SiO2", "thickness": "90 nm"}]

        class RecordedDecision:
            def generate_json(self, prompt):
                assert "HfO2" in prompt and "SiO2" in prompt
                return {"interlayer_dielectric": [{"candidate_index": "2"}],
                        "rejected_interlayer_dielectric": [{"candidate_row": films[0]}]}

        with tempfile.TemporaryDirectory() as temp:
            paper = Path(temp) / "paper_test"
            paper.mkdir()
            (paper / "cleaned_full.md").write_text("The SiO2 separator lies between tiers. HfO2 is the gate oxide.")
            agent = InterlayerDielectricValidationAgent(RecordedDecision())
            result = agent.run(paper, candidate_rows=films)
            self.assertEqual([r["material"] for r in result.interlayer_dielectric_rows], ["SiO2"])
            self.assertEqual([r["material"] for r in result.rejected_interlayer_dielectric_rows], ["HfO2"])

    def test_token_accounting(self):
        class Client:
            def __init__(self, log):
                self.log_path, self.call_count = log, 0

            def complete(self, system, user, *, max_tokens, json_mode):
                self.call_count += 1
                usage = {"prompt_tokens": 8, "completion_tokens": max_tokens, "total_tokens": 8 + max_tokens}
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"response": {"usage": usage}}) + "\n")
                return "test response"

        caps = {"input_tokens_per_call": 10, "output_tokens_per_call": 4, "total_llm_tokens_per_method_question": 20}
        limited = limited_client_class(Client, caps, tokenize=lambda *args: {"count": 8, "max_model_len": 64})
        with tempfile.TemporaryDirectory() as temp:
            client = limited(Path(temp) / "llm_calls.jsonl")
            self.assertEqual(client.complete("system", "question", max_tokens=9), "test response")
            self.assertEqual(client.used_tokens, 12)
            with self.assertRaisesRegex(RuntimeError, "budget_exhausted"):
                client.complete("system", "question")
            self.assertEqual(client.call_count, 1)


if __name__ == "__main__":
    unittest.main()
